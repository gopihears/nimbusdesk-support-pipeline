"""Unit tests for the analyses behind the Build screens (nimbus/inspection.py), on a synthetic pack."""

import pytest

from nimbus import inspection as ins
from nimbus.discovery import validate_corpus
from nimbus.embedding import HashEmbedder
from nimbus.fidelity import load_reference
from nimbus.models import Verdict
from nimbus.pipeline import run_core, save_run
from tests.helpers import build_mini_pack

SLA = "service_agreements/enterprise-sla-apac-2026.pdf"


@pytest.fixture(scope="module")
def mini(tmp_path_factory):
    root = build_mini_pack(tmp_path_factory.mktemp("pack"))
    return root, run_core(root, validate_corpus(root, {}), HashEmbedder())


def test_gate_on_mini_pack(mini):
    _, run = mini
    verdicts = {a.source_path: a.verdict for a in run.assessments}
    assert verdicts[SLA] == Verdict.ACCEPTED
    assert verdicts["internal_memos/pilot-draft-2026.pdf"] == Verdict.QUARANTINED


def test_profile_finds_headings_tables_and_continuation(mini):
    _, run = mini
    profile = ins.profile_document(run.parsed[SLA])
    assert [h[0] for h in profile.headings] == ["4.1", "4.2", "4.3"]
    assert profile.tables and profile.tables[0].header.startswith("Priority")
    assert any(row.startswith("P1 - ") for row in profile.tables[0].rows)
    assert any("4.2 runs from page 1 to page 2" in n for n in profile.continuations)
    assert profile.labels.region == "EMEA" and profile.labels.approval_status == "Approved"


def test_probes_and_row_integrity(mini):
    root, run = mini
    doc = run.parsed[SLA]
    ref = load_reference(root)[SLA]
    rows = {r.token: r for r in ins.probe_tokens(ins.body_text(doc.pages), ins.body_text(ref))}
    assert rows["NOT"].ok and rows["NOT"].reference >= 1
    assert rows["ORG-000184"].ok and rows["JOB-000907"].ok
    assert not rows["E30"].present                 # brief probe absent from this document: shown as absent
    checks = ins.table_row_integrity(doc)
    assert [c.row.split(" - ")[0] for c in checks] == ["P1", "P2", "P3"] and all(c.one_line for c in checks)


def test_column_marks_counts_separators():
    from nimbus.inspection import column_marks

    ref = "P1 - down | 60 minutes | 24/7\nP2 - slow | 4 hours | 24/7"
    assert column_marks("P1 - down 60 minutes 24/7\nP2 - slow 4 hours 24/7", ref) == (2, 0)


def test_probe_detects_a_lost_token():
    rows = {r.token: r for r in ins.probe_tokens("Credits are capped at 20%.", "Credits are NOT capped at 20%.")}
    assert not rows["NOT"].ok and rows["20%"].ok


def test_diff_html_escapes_and_marks():
    left, right = ins.diff_html("a <b> NOT here", "a <b> here")
    assert "&lt;b&gt;" in left and "<del>NOT" in left and "<del>" not in right


def test_cleaning_example_expands_but_spares_commands_and_quotes():
    ex = ins.cleaning_example('Respond in 4 hrs.\nRun: tool --wait 4hrs\nSay "back in 2 hrs" exactly. NOT ORG-000184')
    lines = ex.search.split("\n")
    assert lines[0] == "Respond in 4 hours."
    assert lines[1] == "Run: tool --wait 4hrs"
    assert '"back in 2 hrs"' in lines[2]
    assert ex.applied.get("hrs→hours") == 1 and not ex.problems
    assert ex.tokens_before == ex.tokens_after


def test_negation_children_keep_counts(mini):
    _, run = mini
    rows = ins.negation_children(run.children)
    assert rows and all(r["in search"] == r["in original"] for r in rows)


def test_semantic_beats_character_methods_on_table_passage(mini):
    _, run = mini
    parent = next(p for p in run.parents if p.source_path == SLA and p.section_number == "4.1")
    seg = parent.segments[0]
    results = {r.method: r for r in ins.compare_chunking(run.layout(SLA), seg.start, seg.end, HashEmbedder(),
                                                         size=120, overlap=20)}
    assert set(results) == {"Fixed length", "Overlapping", "Recursive", "Semantic"}
    sem = results["Semantic"]
    assert sem.used and sem.max_tokens <= 128
    assert sem.mid_line_cuts == 0 and sem.rows_without_header == 0
    assert results["Fixed length"].mid_line_cuts > 0      # fixed windows cut rows and sentences


def test_overlapping_needs_overlap_smaller_than_size():
    from nimbus.chunking import overlapping_spans

    with pytest.raises(ValueError):
        overlapping_spans("abc", size=10, overlap=10)


def test_parent_pieces_mark_pages_headers_and_children(mini):
    _, run = mini
    parent = next(p for p in run.parents if p.source_path == SLA and p.section_number == "4.2")
    assert (parent.page, parent.page_end) == (1, 2)
    pieces = ins.parent_pieces(parent, run.children, run.layout(SLA))
    tags = [t for _, t in pieces]
    assert "page:2" in tags and "header" in tags
    covered = {t for t in tags if t and ":" not in t and t != "header"}
    assert covered == set(parent.child_ids)
    # Running headers on page 2 are never attributed to a child.
    assert all(t == "header" for text, t in pieces if text.startswith("NIMBUSDESK"))


def test_metadata_provenance_points_to_printed_lines(mini):
    _, run = mini
    prov = {p.field: p for p in ins.metadata_provenance(run.parsed[SLA], run.metadata[SLA])}
    assert prov["region"].value == "EMEA" and prov["region"].page == 1 and "Region: EMEA" in prov["region"].line
    assert prov["document_version"].value == "2026.1"
    assert prov["product"].value is None and prov["product"].note


def test_grounding_flags_invented_numbers(mini):
    _, run = mini
    child = run.children[0]
    assert ins.grounding_problems(child) == []
    bad = child.model_copy(update={"enrichment": child.enrichment.model_copy(
        update={"summary": "Credits reach 50% for ORG-999999."})})
    problems = ins.grounding_problems(bad)
    assert any("50%" in p for p in problems) and any("ORG-999999" in p for p in problems)


def test_required_inspections_find_all_three(mini):
    _, run = mini
    picks = {i.kind: i for i in ins.required_inspections(run.children, run.parents)}
    assert set(picks) == {"Exclusion", "Table-derived fact", "Cross-page relationship"}
    assert "excluded" in picks["Exclusion"].child.original_text
    assert "P1 - " in picks["Table-derived fact"].child.original_text
    cross = picks["Cross-page relationship"]
    # Here 4.2 is short enough to be one child spanning both pages; the real-pack test checks the
    # preferred case (a page-2 child of a two-page parent keeping its own range).
    assert cross.parent.page < cross.parent.page_end
    assert cross.parent.page <= cross.child.page <= cross.child.page_end <= cross.parent.page_end
    assert str(cross.child.page) in cross.why


def test_abbreviation_dot_kept_at_sentence_end():
    from nimbus.cleaning import clean_for_search

    assert clean_for_search("Wait approx. 4 hrs. Then retry.").text == "Wait approximately 4 hours. Then retry."


def test_override_is_applied_and_audited(mini, tmp_path):
    root, _ = mini
    note = {"verdict": "accepted", "note": "Reviewed with the owner; approval email on file.", "at": "now"}
    run = run_core(root, validate_corpus(root, {}), HashEmbedder(),
                   overrides={"internal_memos/pilot-draft-2026.pdf": note})
    a = next(x for x in run.assessments if x.source_path == "internal_memos/pilot-draft-2026.pdf")
    assert a.verdict == Verdict.ACCEPTED and a.reasons[0].startswith("Reviewer override from quarantined")
    assert any(s.effect != "supports_accept" for s in a.signals)          # gate evidence stays on record
    out = save_run(run, tmp_path / "out")
    assert "pilot-draft-2026.pdf" in (out / "decisions.jsonl").read_text("utf-8")
    assert run.summary()["reviewer_overrides"] == 1


def test_no_child_starts_with_running_header(mini):
    _, run = mini
    for c in run.children:
        assert not c.original_text.startswith("NIMBUSDESK"), c.chunk_id
