"""Run Report content (plan 7.2, 11, 12), shared by the Run Report screen, the offline baseline script and
the submission notebook: the rubric audit, the definition-of-done checklist computed from what this session
actually ran, the saved-file key scan, and run_report.md. A cloud step that did not run is labelled
"not run", never shown as done."""

from __future__ import annotations

import json
import time
from pathlib import Path

from nimbus.evaluation import gates, summary
from nimbus.pipeline import processing_manifest
from nimbus.quality import run_quality_checks

from .redaction import provider_keys_in

PROVEN, PARTLY, NOT_RUN = "proven this session", "partly shown", "not run"
MARK = {PROVEN: "✓", PARTLY: "◐", NOT_RUN: "○"}
FILES = ("parents.json", "children.json", "quarantine.json", "trust_report.json", "processing_manifest.json",
         "run_summary.json", "decisions.jsonl", "retrieval_results.csv", "retrieval_results.json", "eval_report.md",
         "run_report.md", "knowledge_base.json", "results_table_Q1_Q13.md", "sample_questions.json")


def _state(ok: bool, partly: bool = False) -> str:
    return PROVEN if ok else (PARTLY if partly else NOT_RUN)


def rubric(ctx) -> list[dict]:
    run = ctx.core_run
    s = run.summary()
    quality = run_quality_checks(run)
    cross_page = sum(p.page_end > p.page for p in run.parents)
    missing_labels = sum(1 for m in run.metadata.values() for f in ("effective_year", "region", "plan")
                         if getattr(m, f) is None)
    ev = ctx.evaluation
    gate_ok = bool(ev) and all(g.ok for g in gates(ev["results"], ev.get("previous_recall")))
    llamaparse = len(ctx.llamaparse_pages)
    rep = ctx.index_report
    reconciled = bool(rep and rep.reconciled)
    return [
        {"Area": "Parser comparison & source fidelity", "Points": "15", "Proving screen": "Parser Lab",
         "Evidence": f"parsers {s['parser_by_document']}; LlamaParse documents {llamaparse}; "
                     f"fidelity issues {s['fidelity_issues']}",
         "Status": _state(llamaparse > 0 and s["fidelity_issues"] == 0, s["fidelity_issues"] == 0)},
        {"Area": "Safe cleaning & quarantine", "Points": "15", "Proving screen": "Cleaning Lab, Trust Gate",
         "Evidence": f"{s['accepted']} accepted, {s['quarantined']} quarantined, {s['needs_review']} need review; "
                     f"cleaning rules applied {sum(run.cleaning_applied.values())}",
         "Status": _state(s["quarantined"] > 0 and s["needs_review"] == 0)},
        {"Area": "Parent-child boundaries & source addresses", "Points": "20", "Proving screen": "Hierarchy",
         "Evidence": f"{s['parents']} parents ({cross_page} span pages), {s['children']} children; "
                     f"quality checks {sum(q.ok for q in quality)}/{len(quality)} pass",
         "Status": _state(all(q.ok for q in quality) and cross_page > 0)},
        {"Area": "Metadata extraction & consistent schemas", "Points": "15–20", "Proving screen": "Metadata",
         "Evidence": f"labels for {len(run.metadata)} documents; {missing_labels} scope fields left empty with "
                     f"notes; LlamaExtract documents {len(ctx.llamaextract_metadata)}",
         "Status": _state(len(ctx.llamaextract_metadata) > 0, True)},
        {"Area": "Saved JSON, embeddings & Pinecone records", "Points": "15",
         "Proving screen": "Inspect & Save, Index Builder",
         "Evidence": (f"index {rep.store}: {rep.count}/{rep.expected} vectors, {rep.held_hits} from held documents"
                      if rep else "index not built"),
         "Status": _state(reconciled and rep.store == "pinecone", reconciled)},
        {"Area": "Filtered retrieval, parent context & evidence checks", "Points": "15–20",
         "Proving screen": "Evidence Console, Compare, Evaluation",
         "Evidence": (f"{summary(ev['results'])['passed']}/{len(ev['results'])} passed; gates "
                      f"{'met' if gate_ok else 'not met'}" if ev else "evaluation not run"),
         "Status": _state(gate_ok, bool(ev))},
    ]


def done_checklist(ctx) -> list[tuple[str, bool | None]]:
    """(label, True / False / None = not run)."""
    run, rep, ev = ctx.core_run, ctx.index_report, ctx.evaluation
    s = run.summary()
    out: list[tuple[str, bool | None]] = [
        (f"{s['accepted']} accepted, {s['quarantined']} quarantined (pack expects 27 / 3)",
         s["accepted"] == 27 and s["quarantined"] == 3),
        ("Vector count in the namespace equals the saved children", rep.count == rep.expected if rep else None),
        ("No vectors from quarantined documents", rep.held_hits == 0 if rep else None),
        ("Live Pinecone index built and reconciled", (rep.reconciled if rep and rep.store == "pinecone" else None)),
        ("LlamaParse comparison run", True if ctx.llamaparse_pages else None),
        ("LlamaExtract metadata run", True if ctx.llamaextract_metadata else None),
    ]
    if ev:
        res = ev["results"]
        sm = summary(res)
        by_id = {r.question_id: r for r in res}
        out += [
            (f"Brief acceptance cases {sm['brief_passed']}", all(r.passed for r in res if r.brief_id)),
            (f"Behaviour {sm['behaviour_ok']}/{sm['questions']} (≥ 48)", sm["behaviour_ok"] >= 48),
            (f"Evidence recall@k with parents {sm['evidence_recall']:.1%} (≥ 90%)", sm["evidence_recall"] >= 0.9),
            ("Applicability 100% and quarantine leakage 0",
             sm["applicability_precision"] == 1 and sm["quarantine_leakage"] == 0),
            ("Scope gaps reported, not substituted (E30, v2.0, 2027, EMEA Standard 2025)",
             all(by_id[q].behaviour_ok for q in ("Q10", "Q11", "Q48", "Q49") if q in by_id)),
            ("Scope-less P1 asks for region and plan", by_id["Q13"].behaviour_ok if "Q13" in by_id else None),
            ("Missing rate schedule reported as partial evidence", by_id["Q30"].behaviour_ok if "Q30" in by_id
             else None),
            ("Unfiltered vs filtered study recorded", True if ev["studies"].get("unfiltered") else None),
            ("top_k sweep recorded", True if ev["studies"].get("top_k") else None),
            ("Chunking-method study recorded", True if ev["studies"].get("chunking") else None),
            ("Live (Pinecone) parity checked", all(r["same ids"] for r in ev["studies"]["parity"])
             if ev["studies"].get("parity") else None),
        ]
    else:
        out.append(("50-question evaluation", None))
    return out


def scan_for_keys(ctx, folder: Path) -> list[str]:
    """Saved files containing one of this session's keys or a provider-format key (Pinecone, LlamaCloud,
    OpenRouter, OpenAI-style). Long document names and fingerprints are expected and are not flagged."""
    bad = []
    for path in sorted(folder.glob("*")):
        if path.is_file() and path.stat().st_size < 50_000_000:
            hits = provider_keys_in(path.read_text("utf-8", errors="ignore"), ctx.secret_values())
            if hits:
                bad.append(f"{path.name} ({hits[0]})")
    return bad


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def run_report_markdown(ctx, leaks: list[str] | None = None) -> str:
    """run_report.md: what this session proved, what it saved and what did not run."""
    run = ctx.core_run
    s = run.summary()
    ev = ctx.evaluation
    folder = Path(ctx.core_out_dir) if ctx.core_out_dir else None
    lines = ["# NimbusDesk run report", "",
             f"- Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
             f"- Run id: `{run.run_id}` · index namespace: `{ctx.query_namespace}`",
             f"- Documents: {s['documents']} ({s['accepted']} accepted, {s['quarantined']} quarantined, "
             f"{s['needs_review']} need review) · parents {s['parents']} · children {s['children']}"]
    if ctx.index_report:
        r = ctx.index_report
        lines.append(f"- Index: {r.store} · {r.count}/{r.expected} vectors · {r.held_hits} from held documents")
    if ev:
        info = ev["info"]
        lines.append(f"- Evaluation: {info['store']} · embedder {info['embedder']} · top_k {info['top_k']} · "
                     f"{info['at']}")
    lines += ["", "Legend: ✓ proven this session · ◐ partly shown (usually a cloud step that needs a key) · "
              "○ not run", "", "## Rubric audit", "", "| Area | Points | Where | Evidence | Status |",
              "|---|---|---|---|---|"]
    for row in rubric(ctx):
        lines.append(f"| {_cell(row['Area'])} | {row['Points']} | {_cell(row['Proving screen'])} | "
                     f"{_cell(row['Evidence'])} | {MARK[row['Status']]} {row['Status']} |")
    lines += ["", "## Definition of done", ""]
    for label, ok in done_checklist(ctx):
        lines.append(f"- {'✓' if ok else ('✕' if ok is False else '○ not run:')} {label}")
    if ev:
        lines += ["", "## Release gates", "", "| Gate | Actual | Target | Met |", "|---|---|---|---|"]
        for g in gates(ev["results"], ev.get("previous_recall")):
            lines.append(f"| {_cell(g.name)} | {_cell(g.actual)} | {_cell(g.target)} | {'✓' if g.ok else '✕'} |")
    lines += ["", "## Saved files", ""]
    if folder and folder.is_dir():
        for name in FILES:
            if (folder / name).is_file():
                lines.append(f"- `{name}` ({(folder / name).stat().st_size / 1024:,.0f} KB)")
        lines.append("")
        lines.append("Key scan: " + ("no session key or provider-format key in any saved file." if not leaks
                                     else "KEY FOUND in " + ", ".join(leaks)))
    else:
        lines.append("Nothing saved yet.")
    lines += ["", "## Processing manifest (rules only)", "", "```json",
              json.dumps(processing_manifest(run), indent=2, ensure_ascii=False), "```", ""]
    return "\n".join(lines)


def save_run_report(ctx) -> Path | None:
    """Scan the run folder for keys, then write run_report.md next to the other outputs."""
    if not ctx.core_out_dir or ctx.core_run is None:
        return None
    folder = Path(ctx.core_out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "run_report.md"
    path.unlink(missing_ok=True)   # scan the outputs, not a previous report
    path.write_text(run_report_markdown(ctx, scan_for_keys(ctx, folder)), encoding="utf-8")
    return path
