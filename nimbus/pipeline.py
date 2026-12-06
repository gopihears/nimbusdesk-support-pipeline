"""Run the local core of the pipeline (stages 1-11, no cloud calls) and save or reload it.

Order matters: the trust gate runs right after parsing, so a quarantined or held document never
reaches cleaning, chunking, enrichment or the index. Outputs go to a run folder chosen by the
caller (the session workspace in the app); the data folder is never written to.
"""

from __future__ import annotations

import json
import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import config
from .cleaning import ABBREVIATIONS, fidelity_problems
from .discovery import CorpusReport, ManifestGroup, load_manifest
from .embedding import Embedder, default_embedder
from .hierarchy import MIN_CHILD_TOKENS, build_records
from .layout import PageLayout
from .metadata import extract_metadata
from .models import ChildRecord, ParentRecord, ParsedDocument, SourceMetadata, TrustAssessment, Verdict
from .parsing import PyPdfParser
from .trust_gate import assess

Progress = Callable[[str, float], None]
CRLF, LF = "\r\n", "\n"


@dataclass
class CoreRun:
    run_id: str
    root: str
    embedder: str
    groups: dict[str, ManifestGroup]
    parsed: dict[str, ParsedDocument] = field(default_factory=dict)
    assessments: list[TrustAssessment] = field(default_factory=list)
    metadata: dict[str, SourceMetadata] = field(default_factory=dict)
    parents: list[ParentRecord] = field(default_factory=list)
    children: list[ChildRecord] = field(default_factory=list)
    fidelity_issues: dict[str, list[str]] = field(default_factory=dict)   # chunk_id -> problems
    cleaning_applied: Counter = field(default_factory=Counter)
    timings: dict[str, float] = field(default_factory=dict)
    overrides: dict[str, dict] = field(default_factory=dict)              # source_path -> reviewer decision
    parser_notes: dict[str, str] = field(default_factory=dict)            # source_path -> why pypdf was kept
    _layouts: dict[str, PageLayout] = field(default_factory=dict, repr=False)

    def layout(self, source_path: str) -> PageLayout:
        """Page geometry for a parsed document (rebuilt on demand; not saved)."""
        if source_path not in self._layouts:
            self._layouts[source_path] = PageLayout.build(self.parsed[source_path].pages)
        return self._layouts[source_path]

    @property
    def accepted(self) -> list[TrustAssessment]:
        return [a for a in self.assessments if a.verdict == Verdict.ACCEPTED]

    @property
    def held(self) -> list[TrustAssessment]:
        return [a for a in self.assessments if a.verdict != Verdict.ACCEPTED]

    def quarantine_records(self) -> list[dict]:
        out = []
        for a in self.held:
            out.append({
                "source_path": a.source_path,
                "source_file": a.source_path.rsplit("/", 1)[-1],
                "document_type": a.document_type,
                "sha256": a.sha256,
                "approval_status": a.approval_status,
                "verdict": a.verdict.value,
                "reason": a.reasons[0] if a.reasons else "",
                "reasons": a.reasons,
                "detected_evidence": [s.model_dump() for s in a.signals if s.effect != "supports_accept"],
                **({"reviewer_override": self.overrides[a.source_path]} if a.source_path in self.overrides else {}),
            })
        return out

    def summary(self) -> dict:
        by_type = Counter(c.metadata.document_type for c in self.children)
        return {
            "run_id": self.run_id,
            "embedder": self.embedder,
            "documents": len(self.assessments),
            "accepted": len(self.accepted),
            "quarantined": sum(a.verdict == Verdict.QUARANTINED for a in self.assessments),
            "needs_review": sum(a.verdict == Verdict.NEEDS_REVIEW for a in self.assessments),
            "parents": len(self.parents),
            "children": len(self.children),
            "children_by_type": dict(sorted(by_type.items())),
            "max_child_tokens": max((c.token_count for c in self.children), default=0),
            "fidelity_issues": sum(len(v) for v in self.fidelity_issues.values()),
            "reviewer_overrides": len(self.overrides),
            "parser_by_document": dict(Counter(self.parsed[a.source_path].parser for a in self.accepted)),
            "enrichment_modes": dict(Counter(c.enrichment.mode for c in self.children)),
            "timings_seconds": {k: round(v, 2) for k, v in self.timings.items()},
        }


def merge_metadata(labels: SourceMetadata, extracted: SourceMetadata | None) -> SourceMetadata:
    """Printed labels stay authoritative. LlamaExtract only fills a field the labels left empty, and
    every disagreement is written into review_notes so a reviewer sees it."""
    if extracted is None:
        return labels
    merged = labels.model_copy(deep=True)
    for name in SourceMetadata.model_fields:
        if name == "review_notes":
            continue
        mine, theirs = getattr(labels, name), getattr(extracted, name)
        if mine is None and theirs is not None:
            setattr(merged, name, theirs)
            merged.review_notes.append(f"{name} filled from LlamaExtract ({theirs}); no printed label was found.")
        elif mine is not None and theirs is not None and str(mine) != str(theirs):
            merged.review_notes.append(f"{name}: label says {mine}, LlamaExtract says {theirs}; label kept.")
    return merged


def run_core(root: Path | str, report: CorpusReport, embedder: Embedder | None = None,
             progress: Progress | None = None, overrides: dict[str, dict] | None = None,
             cloud_pages: dict[str, list[str]] | None = None,
             cloud_metadata: dict[str, SourceMetadata] | None = None) -> CoreRun:
    """Parse, gate, extract metadata, build parents and children for every accepted PDF.

    overrides: reviewer decisions {source_path: {"verdict", "note", "at"}} applied after the gate.
    The gate's own signals are kept, so the record shows both what was detected and who overrode it.
    cloud_pages: LlamaParse page texts for documents whose group chose LlamaParse. The gate always
    runs on the local pypdf text first; cloud text replaces it only for accepted documents with the
    same page count (otherwise pypdf is kept and the reason is recorded).
    cloud_metadata: LlamaExtract results, merged under the printed labels (see merge_metadata).
    """
    root = Path(root)
    embedder = embedder or default_embedder()
    groups = {g.group_id: g for g in load_manifest(root).groups}
    run = CoreRun(run_id=time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6], root=str(root),
                  embedder=embedder.name, groups=groups, overrides=dict(overrides or {}))
    parser = PyPdfParser()
    total = max(1, len(report.pdfs))
    layouts: dict[str, PageLayout] = {}

    started = time.perf_counter()
    for i, pdf in enumerate(report.pdfs):
        if progress:
            progress(f"Parsing and checking {pdf.source_path}", 0.4 * i / total)
        doc = parser.parse(root, pdf)
        layout = PageLayout.build(doc.pages)
        run.parsed[pdf.source_path] = doc
        layouts[pdf.source_path] = layout
        assessment = assess(doc, layout)
        decision = run.overrides.get(pdf.source_path)
        if decision and decision["verdict"] != assessment.verdict.value:
            assessment.reasons.insert(0, f"Reviewer override from {assessment.verdict.value} to "
                                         f"{decision['verdict']}: {decision['note']}")
            assessment.verdict = Verdict(decision["verdict"])
        run.assessments.append(assessment)
    run._layouts = layouts
    run.timings["parse_and_trust"] = time.perf_counter() - started

    started = time.perf_counter()
    accepted = run.accepted
    for i, a in enumerate(accepted):
        if progress:
            progress(f"Building parents and children for {a.source_path}", 0.4 + 0.6 * i / max(1, len(accepted)))
        doc = run.parsed[a.source_path]
        cloud = (cloud_pages or {}).get(a.source_path)
        if cloud is not None:
            if len(cloud) == len(doc.pages):
                doc = doc.model_copy(update={"pages": [p.replace(CRLF, LF) for p in cloud],
                                             "parser": "llamaparse"})
                run.parsed[a.source_path] = doc
                layouts[a.source_path] = PageLayout.build(doc.pages)
            else:
                run.parser_notes[a.source_path] = (f"LlamaParse returned {len(cloud)} pages for a "
                                                   f"{len(doc.pages)}-page PDF; pypdf text kept.")
        layout = layouts[a.source_path]
        meta = merge_metadata(extract_metadata(doc.text, doc.document_type),
                              (cloud_metadata or {}).get(a.source_path))
        run.metadata[a.source_path] = meta
        parents, children = build_records(doc, groups[doc.group_id], meta, embedder, layout)
        for child in children:
            body = layout.strip_headers(child.start, child.end)
            search = child.search_text
            if child.table_header and search.startswith(child.table_header + "\n"):
                search = search[len(child.table_header) + 1:]   # the repeated header is added, not lost
            problems = fidelity_problems(body, search)
            if problems:
                run.fidelity_issues[child.chunk_id] = problems
        run.parents.extend(parents)
        run.children.extend(children)
    run.timings["records"] = time.perf_counter() - started
    if progress:
        progress("Done", 1.0)
    return run


def apply_enrichment(run: CoreRun, children: list[ChildRecord]) -> None:
    """Swap in children whose enrichment an LLM produced (same ids, text and offsets)."""
    by_id = {c.chunk_id: c for c in children}
    assert set(by_id) <= {c.chunk_id for c in run.children}, "enrichment returned unknown chunk ids"
    run.children = [by_id.get(c.chunk_id, c) for c in run.children]


# --------------------------------------------------------------------------- save / reload
def processing_manifest(run: CoreRun) -> dict:
    """Rules only: no per-file outcomes, no keys, no absolute paths."""
    return {
        "project": "NimbusDesk Support Knowledge Pipeline",
        "input_root": ".",
        "discovery": "PDF files directly inside the folders named by manifest.json",
        "groups": [{"group_id": g.group_id, "folder": g.folder, "document_type": g.document_type,
                    "parsing": g.parsing, "chunking": g.chunking} for g in run.groups.values()],
        "trust_gate": "Status label, self-declared non-authority, draft version, instruction patterns "
                      "(quoted context lowered), look-alike labels; runs before any cloud call",
        "cleaning": {"search_text_only": True, "abbreviations": ABBREVIATIONS,
                     "protected": "negations, amounts, percentages, versions, IDs, codes, command flags"},
        "child_chunking": {"method": "semantic", "max_tokens": 128, "min_tokens": MIN_CHILD_TOKENS,
                           "overlap_tokens": 0, "guards": ["heading joins next", "table block atomic",
                                                           "table header repeated on split parts",
                                                           "exclusion joins its rule"]},
        "embedding": {"model": config.EMBEDDING_MODEL, "dimension": config.EMBEDDING_DIM},
        "index": {"name": config.PINECONE_INDEX_NAME, "metric": config.PINECONE_METRIC,
                  "cloud": config.PINECONE_CLOUD, "region": config.PINECONE_REGION,
                  "namespace": "per session (nimbus-<id>)"},
    }


def _dump(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def save_run(run: CoreRun, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    _dump(out_dir / "parents.json", [p.model_dump(mode="json") for p in run.parents])
    _dump(out_dir / "children.json", [c.model_dump(mode="json") for c in run.children])
    _dump(out_dir / "quarantine.json", run.quarantine_records())
    _dump(out_dir / "trust_report.json", [a.model_dump(mode="json") for a in run.assessments])
    _dump(out_dir / "processing_manifest.json", processing_manifest(run))
    _dump(out_dir / "run_summary.json", run.summary())
    if run.overrides:   # audit trail of human decisions (plan 3.12)
        (out_dir / "decisions.jsonl").write_text(
            "".join(json.dumps({"source_path": k, **v}, ensure_ascii=False) + "\n" for k, v in run.overrides.items()),
            encoding="utf-8")
    return out_dir


def load_records(out_dir: Path) -> tuple[list[ParentRecord], list[ChildRecord]]:
    """Reload saved records from disk (proves the hand-off to indexing uses the files)."""
    parents = [ParentRecord.model_validate(x) for x in json.loads((out_dir / "parents.json").read_text("utf-8"))]
    children = [ChildRecord.model_validate(x) for x in json.loads((out_dir / "children.json").read_text("utf-8"))]
    return parents, children
