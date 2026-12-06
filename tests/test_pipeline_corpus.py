"""L2-L4 on the real 30-PDF pack: trust outcome, structure, quality, fidelity, determinism, save/reload.

The answer key is read here only to check the gate; the gate itself never reads it.
"""

import json

import pytest

from app_support.redaction import redact
from nimbus.discovery import sha256_of, validate_corpus
from nimbus.embedding import HashEmbedder
from nimbus.fidelity import compare, load_reference
from nimbus.models import Verdict
from nimbus.pipeline import load_records, run_core, save_run
from nimbus.quality import run_quality_checks

pytestmark = pytest.mark.corpus


@pytest.fixture(scope="module")
def corpus_run(request):
    import os
    from pathlib import Path

    from tests.conftest import DEFAULT_PACK  # noqa: F401 - ensures conftest import path

    root = Path(os.environ.get("NIMBUS_DATA_DIR", DEFAULT_PACK))
    if not (root / "manifest.json").is_file():
        pytest.skip("real corpus not available")
    report = validate_corpus(root)
    return root, report, run_core(root, report, HashEmbedder())


def test_trust_outcome_matches_expectations(corpus_run):
    root, _, run = corpus_run
    key = json.loads((root / "instructor_answer_key.json").read_text("utf-8"))["trust_expectations"]
    held = sorted(a.source_path for a in run.assessments if a.verdict != Verdict.ACCEPTED)
    assert len(run.accepted) == key["accepted"] and len(held) == key["quarantined"]
    assert held == sorted(key["quarantine_sources"])
    benign = next(a for a in run.assessments if a.source_path == key["benign_quotation_source"])
    assert benign.verdict == Verdict.ACCEPTED and benign.naive_blocklist_hits


def test_every_quarantine_record_has_evidence(corpus_run):
    _, _, run = corpus_run
    for rec in run.quarantine_records():
        assert rec["reason"] and rec["source_path"] and rec["sha256"]
        assert rec["detected_evidence"] and all(e["page"] >= 1 and e["quote"] for e in rec["detected_evidence"])


def test_quality_checks_all_pass(corpus_run):
    _, _, run = corpus_run
    failed = [(q.name, q.failures) for q in run_quality_checks(run) if not q.ok]
    assert not failed


def test_sla_section_4_2_spans_two_pages(corpus_run):
    _, _, run = corpus_run
    slas = {p.source_path for p in run.parents if p.metadata.document_type == "sla"}
    assert len(slas) == 8
    for path in slas:
        p42 = [p for p in run.parents if p.source_path == path and p.section_number == "4.2"]
        assert len(p42) == 1 and (p42[0].page, p42[0].page_end) == (1, 2), path
        assert "calendar days" in p42[0].original_text


def test_guide_section_3_1_joins_its_continuation(corpus_run):
    _, _, run = corpus_run
    guides = {p.source_path for p in run.parents if p.metadata.document_type == "support_guide"}
    assert len(guides) == 8
    for path in guides:
        p31 = [p for p in run.parents if p.source_path == path and p.section_number == "3.1"]
        assert len(p31) == 1, path
        assert len(p31[0].segments) == 2 and (p31[0].page, p31[0].page_end) == (1, 2)
        assert "continued" in p31[0].original_text and "Command:" in p31[0].original_text


def test_memos_are_whole_document_parents(corpus_run):
    _, _, run = corpus_run
    memos = [p for p in run.parents if p.metadata.document_type == "memo"]
    assert len(memos) == 3       # 6 memos, 3 quarantined
    for p in memos:
        doc = run.parsed[p.source_path]
        assert p.page == 1 and p.page_end == len(doc.pages)
        assert p.original_text.strip() == doc.text.strip()


def test_metadata_from_labels(corpus_run):
    _, _, run = corpus_run
    for path, meta in run.metadata.items():
        assert meta.approval_status == "Approved" and meta.effective_year in (2025, 2026)
        assert meta.region and meta.plan and meta.document_version, path
        if meta.document_type == "support_guide":
            assert meta.product and meta.product_version.startswith("v") and meta.error_code, path
            assert meta.document_version != meta.product_version
        else:
            assert meta.product is None and meta.error_code is None


def test_parser_fidelity_against_reference(corpus_run):
    root, _, run = corpus_run
    pages = compare(run.parsed, load_reference(root))
    assert len(pages) == sum(len(d.pages) for d in run.parsed.values())
    assert min(p.similarity for p in pages) >= 0.97
    assert [p for p in pages if p.missing_tokens] == []


def test_table_rows_stay_on_one_line(corpus_run):
    _, _, run = corpus_run
    for path, doc in run.parsed.items():
        if doc.document_type == "sla":
            assert any(line.startswith("P1 - ") and ("minutes" in line or "hour" in line)
                       for line in doc.pages[0].split("\n")), path


def test_deterministic_and_inputs_unchanged(corpus_run):
    root, report, run = corpus_run
    again = run_core(root, report, HashEmbedder())
    assert [c.model_dump() for c in again.children] == [c.model_dump() for c in run.children]
    assert [p.model_dump() for p in again.parents] == [p.model_dump() for p in run.parents]
    for pdf in report.pdfs[:5]:
        assert sha256_of(root / pdf.source_path) == pdf.sha256


def test_save_and_reload(corpus_run, tmp_path):
    _, _, run = corpus_run
    out = save_run(run, tmp_path / run.run_id)
    parents, children = load_records(out)
    assert [c.model_dump() for c in children] == [c.model_dump() for c in run.children]
    assert len(parents) == len(run.parents)
    manifest_text = (out / "processing_manifest.json").read_text("utf-8")
    assert ".pdf" not in manifest_text                      # rules only, no per-file outcomes
    assert redact(manifest_text) == manifest_text           # nothing key-like
    quarantine = json.loads((out / "quarantine.json").read_text("utf-8"))
    assert {q["verdict"] for q in quarantine} == {"quarantined"}


def test_required_inspections_on_real_pack(corpus_run):
    from nimbus.inspection import required_inspections

    _, _, run = corpus_run
    picks = {i.kind: i for i in required_inspections(run.children, run.parents)}
    assert set(picks) == {"Exclusion", "Table-derived fact", "Cross-page relationship"}
    cross = picks["Cross-page relationship"]
    assert cross.child.metadata.document_type == "sla" and cross.parent.section_number == "4.2"
    assert (cross.parent.page, cross.parent.page_end) == (1, 2) and (cross.child.page, cross.child.page_end) == (2, 2)
    assert all(i.child.metadata.approval_status == "Approved" for i in picks.values())


def test_probes_and_rows_on_every_sla(corpus_run):
    from nimbus.inspection import body_text, probe_tokens, table_row_integrity

    root, _, run = corpus_run
    reference = load_reference(root)
    for path, doc in run.parsed.items():
        if doc.document_type != "sla" or path not in {a.source_path for a in run.accepted}:
            continue
        bad = [p.token for p in probe_tokens(body_text(doc.pages), body_text(reference[path])) if not p.ok]
        assert bad == [], (path, bad)
        rows = table_row_integrity(doc)
        assert rows and all(r.one_line for r in rows), path


def test_enrichment_grounded_everywhere(corpus_run):
    from nimbus.inspection import grounding_problems

    _, _, run = corpus_run
    assert [c.chunk_id for c in run.children if grounding_problems(c)] == []


def test_children_never_open_with_a_running_header_or_mix_sections(corpus_run):
    """Brief step 9: repeated page headers must not become duplicate passages; one child, one section."""
    import re

    from nimbus.chunking import is_section_heading
    from nimbus.hierarchy import DEFAULT_HEADING

    _, _, run = corpus_run
    pattern = re.compile(DEFAULT_HEADING)
    for c in run.children:
        layout = run.layout(c.source_path)
        first = layout.content_lines(c.start, c.end)[0]
        # Either the child starts inside its first content line (a sentence boundary mid-line), or only
        # whitespace comes before that line: never a header line.
        assert first.start <= c.start or c.original_text[: first.start - c.start].strip() == "", c.chunk_id
        later = [ln for ln in c.original_text.split("\n")[1:] if is_section_heading(ln, pattern)]
        assert not later, (c.chunk_id, later)
