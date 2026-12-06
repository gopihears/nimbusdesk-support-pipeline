"""Sample-question evaluation (plan 3.13, 6.6). The ONLY module that opens instructor_answer_key.json,
and only after retrieval has produced its evidence. Retrieval code never sees expected answers.

Checks per question: behaviour, evidence (source + page in the displayed children or their expanded
parents), quotes (in the displayed original_text), applicability (every passage in scope, nothing
from a held document), comparison separation and filters recorded.
"""

from __future__ import annotations

import csv
import io
import json
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .retrieval import CLARIFY, INSUFFICIENT, PARTIAL, RETRIEVED, EvidenceBundle, Retriever

# Brief acceptance cases Q1-Q13 -> pack question ids (plan 6.6 table).
BRIEF_IDS = {"Q01": "Q1", "Q02": "Q2", "Q03": "Q3", "Q04": "Q4", "Q05": "Q5", "Q06": "Q6", "Q07": "Q7",
             "Q08": "Q8", "Q09": "Q9", "Q10": "Q10", "Q11": "Q10", "Q12": "Q11", "Q13": "Q12", "Q14": "Q13"}
BEHAVIOUR = {"retrieve": RETRIEVED, "clarify": CLARIFY, "insufficient_evidence": INSUFFICIENT,
             "partial_evidence": PARTIAL}


def load_questions(root: Path) -> list[dict]:
    return json.loads((Path(root) / "sample_questions.json").read_text("utf-8"))["questions"]


def _load_key(root: Path) -> dict[str, dict]:
    data = json.loads((Path(root) / "instructor_answer_key.json").read_text("utf-8"))
    return {a["id"]: a for a in data["answers"]}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


@dataclass
class QuestionResult:
    question_id: str
    brief_id: str
    question: str
    context: dict
    tags: list[str]
    expected_behavior: str
    actual_status: str
    filters: list[dict]
    sources_pages: list[str]
    chunk_ids: list[str]
    parent_ids: list[str]
    scores: list[float]
    behaviour_ok: bool
    evidence_ok: bool | None
    quote_ok: bool | None
    applicability_ok: bool
    comparison_ok: bool | None
    passed: bool
    explanation: str
    first_hit_rank: int | None = None
    missing: list[str] = field(default_factory=list)
    held_shown: int = 0                       # passages from quarantined documents (must be 0)
    baseline_out_of_scope: int | None = None  # unfiltered top-k passages the filter would exclude
    notes: list[str] = field(default_factory=list)   # status notes and warnings shown to the user
    ms: float = 0.0

    def row(self) -> dict:
        return asdict(self)


def _displayed(bundle: EvidenceBundle) -> tuple[dict[str, set[int]], list[str]]:
    """Pages and texts the user is shown: top-k children plus their expanded parents."""
    pages: dict[str, set[int]] = {}
    texts: list[str] = []
    for h in bundle.hits:
        src = str(h.metadata.get("source_path") or "")
        pages.setdefault(src, set()).update(range(int(h.metadata["page"]), int(h.metadata["page_end"]) + 1))
        texts.append(h.child.original_text if h.child else h.metadata.get("original_text", ""))
    for pv in bundle.parents:
        p = pv.parent
        pages.setdefault(p.source_path, set()).update(range(p.page, p.page_end + 1))
        texts.append(p.original_text)
    return pages, texts


def score(q: dict, bundle: EvidenceBundle, key: dict, held_sources: set[str]) -> QuestionResult:
    expected = key.get("expected_behavior", "retrieve")
    status = bundle.status
    behaviour_ok = BEHAVIOUR.get(expected) == status
    pages, texts = _displayed(bundle)
    blob = _norm("\n".join(texts))
    reasons: list[str] = []
    evidence_ok = quote_ok = comparison_ok = None
    first_rank = None
    if expected in ("retrieve", "partial_evidence"):
        missing_pages = [f"{e['source_file']} p{pg}" for e in key.get("evidence", []) for pg in e["pages"]
                         if pg not in pages.get(e["source_file"], set())
                         and e["source_file"] not in held_sources]
        evidence_ok = not missing_pages
        if missing_pages:
            reasons.append("missing evidence: " + ", ".join(missing_pages))
        missing_quotes = [e["quote"] for e in key.get("evidence", []) if e["source_file"] not in held_sources
                          and _norm(e["quote"]) not in blob]
        quote_ok = not missing_quotes
        if missing_quotes:
            reasons.append("quote not shown: " + "; ".join(f"'{x}'" for x in missing_quotes))
        wanted = {e["source_file"] for e in key.get("evidence", [])}
        first_rank = next((i for i, h in enumerate(bundle.hits, 1) if h.metadata.get("source_path") in wanted), None)
    held_shown = [h.chunk_id for h in bundle.hits if h.metadata.get("source_path") in held_sources]
    applicability_ok = bundle.applicability_ok and not held_shown
    if not applicability_ok:
        bad = [h.chunk_id for h in bundle.hits if not h.applicable] + held_shown
        reasons.append("out-of-scope or held passages shown: " + ", ".join(bad))
    sides = q["context"].get("compare_years") or q["context"].get("compare_product_versions")
    if sides:
        groups = [s for s in bundle.searches if s.hits]
        comparison_ok = len(groups) >= len(sides) and len({s.label for s in groups}) == len(groups)
        if not comparison_ok:
            reasons.append(f"expected {len(sides)} separately filtered groups, got {len(groups)}")
    if expected in ("insufficient_evidence", "clarify") and status == expected and bundle.hits:
        # A gap or clarify answer must not smuggle in substitute evidence.
        applicability_ok = applicability_ok and all(h.applicable for h in bundle.hits)
    if not behaviour_ok:
        reasons.insert(0, f"behaviour {status}, expected {BEHAVIOUR.get(expected, expected)}")
    filters_ok = all(s.flt for s in bundle.searches)
    checks = [behaviour_ok, applicability_ok, filters_ok] + [c for c in (evidence_ok, quote_ok, comparison_ok)
                                                             if c is not None]
    passed = all(checks)
    return QuestionResult(
        q["id"], BRIEF_IDS.get(q["id"], ""), q["question"], q["context"], q.get("tags", []), expected, status,
        [s.flt for s in bundle.searches], sorted(f"{s} p{p}" for s, ps in pages.items() for p in sorted(ps)),
        [h.chunk_id for h in bundle.hits], [pv.parent.parent_id for pv in bundle.parents],
        [round(h.score, 4) for h in bundle.hits], behaviour_ok, evidence_ok, quote_ok, applicability_ok,
        comparison_ok, passed, "; ".join(reasons) or "all checks passed", first_rank, bundle.missing,
        len(held_shown), None, [n for s in bundle.searches if s.note for n in [s.note]] + bundle.warnings,
        round(bundle.seconds * 1000, 1))


def evaluate(root: Path, retriever: Retriever, held_sources: set[str], ids: set[str] | None = None,
             top_k: int = 5, progress=None, baseline: bool = False) -> list[QuestionResult]:
    questions = [q for q in load_questions(root) if ids is None or q["id"] in ids]
    bundles = []
    for i, q in enumerate(questions):                    # retrieval first, without the key
        if progress:
            progress(f"{q['id']}: {q['question'][:60]}", i / max(1, len(questions)))
        bundles.append(retriever.retrieve(q["question"], q["context"], top_k=top_k, baseline=baseline))
    key = _load_key(root)                               # only now is the answer key opened
    results = []
    for q, b in zip(questions, bundles, strict=True):
        r = score(q, b, key.get(q["id"], {}), held_sources)
        if baseline and b.baseline and any(s.hits for s in b.searches):
            r.baseline_out_of_scope = sum(not h.applicable for h in b.baseline)
        results.append(r)
    return results


def summary(results: list[QuestionResult]) -> dict:
    n = max(1, len(results))
    brief = [r for r in results if r.brief_id]
    ranks = [r.first_hit_rank for r in results if r.first_hit_rank]
    ev = [r for r in results if r.evidence_ok is not None]
    return {"questions": len(results), "passed": sum(r.passed for r in results),
            "behaviour_accuracy": round(sum(r.behaviour_ok for r in results) / n, 3),
            "applicability_precision": round(sum(r.applicability_ok for r in results) / n, 3),
            "evidence_recall": round(sum(bool(r.evidence_ok) for r in ev) / max(1, len(ev)), 3),
            "quote_recall": round(sum(bool(r.quote_ok) for r in ev) / max(1, len(ev)), 3),
            "mrr": round(sum(1 / r for r in ranks) / max(1, len(ev)), 3),
            "brief_passed": f"{sum(r.passed for r in brief)}/{len(brief)}",
            "behaviour_ok": sum(r.behaviour_ok for r in results),
            "quarantine_leakage": sum(r.held_shown for r in results),
            "p50_ms": _pct([r.ms for r in results], 50), "p95_ms": _pct([r.ms for r in results], 95)}


def _pct(values: list[float], q: int) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(round(q / 100 * (len(ordered) - 1))))], 1)


# ----------------------------------------------------------------------------- release gates (plan 6.6)
@dataclass
class Gate:
    name: str
    target: str
    actual: str
    ok: bool


def gates(results: list[QuestionResult], previous_recall: float | None = None) -> list[Gate]:
    s = summary(results)
    brief = [r for r in results if r.brief_id]
    out = [
        Gate("Brief acceptance cases Q1–Q13", f"{len(brief)}/{len(brief)} pass", s["brief_passed"],
             bool(brief) and all(r.passed for r in brief)),
        Gate("Applicability precision", "100%", f"{s['applicability_precision']:.0%}",
             s["applicability_precision"] == 1),
        Gate("Quarantine leakage", "0 passages", str(s["quarantine_leakage"]), s["quarantine_leakage"] == 0),
        Gate("Behaviour accuracy", f"≥ {len(results) - 2}/{len(results)}", f"{s['behaviour_ok']}/{len(results)}",
             s["behaviour_ok"] >= len(results) - 2),
        Gate("Evidence recall@k with parents", "≥ 90%", f"{s['evidence_recall']:.1%}", s["evidence_recall"] >= 0.9),
    ]
    if previous_recall is not None:
        out.append(Gate("Recall vs previous accepted run", f"≥ {previous_recall:.1%}", f"{s['evidence_recall']:.1%}",
                        s["evidence_recall"] >= previous_recall))
    return out


def by_tag(results: list[QuestionResult]) -> list[dict]:
    groups: dict[str, list[QuestionResult]] = defaultdict(list)
    for r in results:
        for t in r.tags or ["untagged"]:
            groups[t].append(r)
    return [{"tag": t, "questions": len(rs), "passed": sum(r.passed for r in rs),
             "behaviour_ok": sum(r.behaviour_ok for r in rs)} for t, rs in sorted(groups.items())]


# ----------------------------------------------------------------------------- exports
COLUMNS = ("question_id", "brief_id", "question", "context", "tags", "expected_behavior", "actual_status",
           "filters", "top_k", "retrieved_sources", "pages", "chunk_ids", "parent_ids", "scores", "evidence_hit",
           "quote_hit", "applicability_ok", "completeness_ok", "comparison_ok", "pass", "explanation",
           "baseline_out_of_scope", "ms")


def export_rows(results: list[QuestionResult], top_k: int = 5) -> list[dict]:
    """The plan's results-table columns, one row per question (lists and dicts as JSON text)."""
    rows = []
    for r in results:
        sources = sorted({sp.rsplit(" p", 1)[0] for sp in r.sources_pages})
        rows.append({
            "question_id": r.question_id, "brief_id": r.brief_id, "question": r.question,
            "context": r.context, "tags": r.tags, "expected_behavior": r.expected_behavior,
            "actual_status": r.actual_status, "filters": r.filters, "top_k": top_k,
            "retrieved_sources": sources, "pages": r.sources_pages, "chunk_ids": r.chunk_ids,
            "parent_ids": r.parent_ids, "scores": r.scores, "evidence_hit": r.evidence_ok, "quote_hit": r.quote_ok,
            "applicability_ok": r.applicability_ok, "completeness_ok": r.quote_ok,
            "comparison_ok": r.comparison_ok, "pass": r.passed, "explanation": r.explanation,
            "baseline_out_of_scope": r.baseline_out_of_scope, "ms": r.ms})
    return rows


def to_csv(results: list[QuestionResult], top_k: int = 5) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in export_rows(results, top_k):
        writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                         for k, v in row.items()})
    return buf.getvalue()


def to_json(results: list[QuestionResult], top_k: int = 5, info: dict | None = None) -> str:
    return json.dumps({"info": info or {}, "summary": summary(results), "results": export_rows(results, top_k)},
                      indent=2, ensure_ascii=False)


def report_markdown(results: list[QuestionResult], info: dict | None = None, studies: dict | None = None,
                    previous_recall: float | None = None) -> str:
    """eval_report.md: metrics, gates, metrics by tag, failures explained, and any studies run."""
    s = summary(results)
    info = info or {}
    lines = ["# NimbusDesk retrieval evaluation", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')} · store {info.get('store', '?')} · embedder "
             f"{info.get('embedder', '?')} · top_k {info.get('top_k', 5)} · run {info.get('run_id', '?')}", "",
             "The answer key was opened only after retrieval, by the scorer.", "", "## Release gates", "",
             "| Gate | Target | Actual | Result |", "|---|---|---|---|"]
    lines += [f"| {g.name} | {g.target} | {g.actual} | {'PASS' if g.ok else 'FAIL'} |"
              for g in gates(results, previous_recall)]
    lines += ["", "## Metrics", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {k.replace('_', ' ')} | {v} |" for k, v in s.items()]
    lines += ["", "## By tag", "", "| Tag | Questions | Passed | Behaviour correct |", "|---|---:|---:|---:|"]
    lines += [f"| {t['tag']} | {t['questions']} | {t['passed']} | {t['behaviour_ok']} |" for t in by_tag(results)]
    failed = [r for r in results if not r.passed]
    lines += ["", f"## Failures ({len(failed)})", ""]
    lines += [f"- **{r.question_id}** ({r.actual_status}): {r.explanation}" for r in failed] or ["None."]
    for name, rows in (studies or {}).items():
        if not rows:
            continue
        cols = list(rows[0])
        lines += ["", f"## Study: {name}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(str(row[c]) for c in cols) + " |" for row in rows]
    return "\n".join(lines) + "\n"
