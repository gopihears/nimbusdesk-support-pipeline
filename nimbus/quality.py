"""L2 data-quality checks (plan §6.3). Run in tests and shown in the Inspect & Save screen.

Each check returns pass/fail with the first few offending IDs, so a failure points at a record.
"""

from __future__ import annotations

from collections import Counter

from .models import QualityCheck, Verdict
from .pipeline import CoreRun

MAX_LISTED = 10


def _check(name: str, failures: list[str], ok_detail: str, bad_detail: str) -> QualityCheck:
    return QualityCheck(name=name, ok=not failures, detail=ok_detail if not failures else
                        bad_detail.format(n=len(failures)), failures=failures[:MAX_LISTED])


def run_quality_checks(run: CoreRun, max_tokens: int = 128) -> list[QualityCheck]:
    parents = {p.parent_id: p for p in run.parents}
    page_counts = {path: len(doc.pages) for path, doc in run.parsed.items()}
    checks: list[QualityCheck] = []

    orphan = [c.chunk_id for c in run.children if c.parent_id not in parents]
    childless = [p.parent_id for p in run.parents if not p.child_ids]
    listed = {cid for p in run.parents for cid in p.child_ids}
    unlisted = [c.chunk_id for c in run.children if c.chunk_id not in listed]
    checks.append(_check("Parent links", orphan + childless + unlisted,
                         "Every child resolves to a saved parent and every parent has children.",
                         "{n} broken parent/child links."))

    bad_pages = []
    for p in run.parents:
        if not (1 <= p.page <= p.page_end <= page_counts.get(p.source_path, 0)):
            bad_pages.append(p.parent_id)
    for c in run.children:
        parent = parents.get(c.parent_id)
        if not (1 <= c.page <= c.page_end <= page_counts.get(c.source_path, 0)):
            bad_pages.append(c.chunk_id)
        elif parent and not any(s.page <= c.page and c.page_end <= s.page_end for s in parent.segments):
            bad_pages.append(c.chunk_id)
    checks.append(_check("Page ranges", bad_pages,
                         "page <= page_end, inside the PDF, and each child inside its parent's pages.",
                         "{n} records with impossible page ranges."))

    dup = [k for k, n in Counter([c.chunk_id for c in run.children] + [p.parent_id for p in run.parents]).items()
           if n > 1]
    checks.append(_check("Unique IDs", dup, "All parent and child IDs are unique.", "{n} duplicated IDs."))

    held_paths = {a.source_path for a in run.assessments if a.verdict != Verdict.ACCEPTED}
    held_sha = {a.sha256 for a in run.assessments if a.verdict != Verdict.ACCEPTED}
    leaked = [r.parent_id for r in run.parents if r.source_path in held_paths] + \
             [c.chunk_id for c in run.children if c.source_path in held_paths
              or run.parsed[c.source_path].sha256 in held_sha]
    checks.append(_check("No quarantined content", leaked,
                         f"No records from the {len(held_paths)} held source(s), by path or SHA-256.",
                         "{n} records came from a held source."))

    missing = [c.chunk_id for c in run.children
               if not c.original_text.strip() or not c.search_text.strip() or not c.metadata.document_type
               or (c.metadata.approval_status or "").casefold() != "approved"]
    checks.append(_check("Required fields", missing,
                         "Text, search text, document type and Approved status on every child.",
                         "{n} children missing required fields."))

    not_exact = [c.chunk_id for c in run.children
                 if run.parsed[c.source_path].text[c.start:c.end] != c.original_text]
    not_exact += [p.parent_id for p in run.parents
                  if any(run.parsed[p.source_path].text[s.start:s.end] not in p.original_text for s in p.segments)]
    checks.append(_check("Original text is exact", not_exact,
                         "Every original_text is an exact slice of the parsed PDF text.",
                         "{n} records whose original_text differs from the parsed text."))

    too_long = [f"{c.chunk_id} ({c.token_count})" for c in run.children if c.token_count > max_tokens]
    checks.append(_check("Token limit", too_long, f"Every child is at most {max_tokens} model tokens.",
                         "{n} children exceed the token limit."))

    fidelity = [f"{cid}: {'; '.join(p)}" for cid, p in run.fidelity_issues.items()]
    checks.append(_check("Protected tokens", fidelity,
                         "Negations, codes, amounts, versions and IDs are identical in search_text.",
                         "{n} children changed a protected token."))
    return checks
