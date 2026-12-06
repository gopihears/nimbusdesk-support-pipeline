"""L1: chunking methods and parent/child hierarchy on synthetic documents."""

import re

from nimbus.chunking import fixed_spans, is_section_heading, overlapping_spans, recursive_spans, semantic_chunks
from nimbus.embedding import HashEmbedder
from nimbus.hierarchy import build_records
from nimbus.layout import PageLayout
from nimbus.metadata import extract_metadata
from tests.helpers import doc, group, page

HEADING = re.compile(r"^\s*(?:#{1,6}\s+)?(\d+(?:\.\d+)+)\s+(.+)$")
EMB = HashEmbedder()

SLA_P1 = """1.1 Scope
This agreement applies to EMEA Enterprise subscriptions for service months in 2026. It describes the
availability target and the claim process for credits.
4.1 Availability and Response Targets
The monthly availability target is 99.95%. First-response targets are NOT resolution guarantees.
Priority First response target Coverage
P1 - service unavailable 30 minutes 24 hours / 7 days
P2 - degraded service 2 hours 24 hours / 7 days
P3 - general question 1 business day Business hours
Business hours are Monday-Friday, 09:00-17:00 Europe/London time, excluding bank holidays in the region.
4.2 Service-Credit Conditions
Credits are not automatic. A customer must have an active paid subscription and submit a claim with
evidence. The next page continues this section."""
SLA_P2 = """A claim must be submitted within 20 calendar days after the end of the affected month.
The claim must include organization ID, incident references and the outage period for each affected service.
Calendar days include weekends and public holidays, and the filing window starts after month end.
Support records the evidence received and the claim receipt time without changing the submission date.
If a required claim field is absent, support requests it and routes the deadline question to claims review.
The total credit is capped at 25% of the affected month's subscription fee.
Customers on a trial plan are NOT eligible for service credits under this agreement.
4.3 Eligible downtime
Confirmed platform outages count as eligible downtime for the affected subscribed service."""


def sla():
    return doc([page(1, SLA_P1, title="Enterprise Service Level Agreement"), page(2, SLA_P2)])


def build(d, unit="section", doc_type="sla"):
    meta = extract_metadata(d.text, doc_type)
    return build_records(d, group(unit, doc_type), meta, EMB)


# ------------------------------------------------------------------ chunk methods
def test_character_methods_cover_the_passage():
    text = SLA_P1
    for spans in (fixed_spans(text, 200), overlapping_spans(text, 200, 50), recursive_spans(text, 200, 50)):
        assert spans and spans[0][0] == 0 and spans[-1][1] == len(text)
        covered = set()
        for s, e in spans:
            covered.update(range(s, e))
        assert len(covered) == len(text)


def test_semantic_respects_token_limit_and_keeps_table_together():
    layout = PageLayout.build([SLA_P1])
    chunks = semantic_chunks(layout, 0, len(SLA_P1), EMB, HEADING, max_tokens=128)
    assert all(c.token_count <= 128 for c in chunks)
    table = [c for c in chunks if "P1 - service unavailable" in c.search_text]
    assert len(table) == 1 and "Priority First response target Coverage" in table[0].search_text
    assert "P3 - general question" in table[0].search_text
    assert not any(re.fullmatch(r"\d+(\.\d+)+ .*", c.search_text.strip()) for c in chunks)  # no heading alone


def test_split_table_repeats_its_header():
    rows = "\n".join(f"P{i} - priority row {i} with target {i} hours" for i in range(1, 30))
    text = "Priority First response target Coverage\n" + rows
    layout = PageLayout.build([text])
    chunks = semantic_chunks(layout, 0, len(text), EMB, HEADING, max_tokens=60, min_tokens=10)
    assert len(chunks) > 1
    assert all(c.search_text.startswith("Priority First response target Coverage") for c in chunks)
    assert all(c.token_count <= 60 for c in chunks)


def test_exclusion_joins_its_rule():
    layout = PageLayout.build([SLA_P2])
    chunks = semantic_chunks(layout, 0, len(SLA_P2), EMB, HEADING, max_tokens=128, min_tokens=5)
    joined = [c for c in chunks if "NOT eligible" in c.search_text]
    assert joined and "capped at 25%" in joined[0].search_text


def test_heading_guard_rejects_wrapped_sentences():
    assert is_section_heading("2026.2 remains the governing source.", HEADING) is None
    assert is_section_heading("4.2 Service-Credit Conditions", HEADING) == ("4.2", "Service-Credit Conditions")


# ------------------------------------------------------------------ hierarchy
def test_section_parent_spans_pages_and_children_use_their_own_pages():
    parents, children = build(sla())
    p42 = next(p for p in parents if p.section_number == "4.2")
    assert (p42.page, p42.page_end) == (1, 2)
    assert "20 calendar days" in p42.original_text and "Credits are not automatic" in p42.original_text
    kids = [c for c in children if c.parent_id == p42.parent_id]
    assert {(c.page, c.page_end) for c in kids} <= {(1, 1), (2, 2), (1, 2)}
    assert any(c.page == 2 for c in kids) and any(c.page == 1 for c in kids)
    assert "NIMBUSDESK" not in p42.search_text


def test_children_are_exact_slices_and_inside_parent():
    d = sla()
    parents, children = build(d)
    by_id = {p.parent_id: p for p in parents}
    for c in children:
        assert d.text[c.start:c.end] == c.original_text
        p = by_id[c.parent_id]
        assert p.page <= c.page <= c.page_end <= p.page_end


def test_ids_are_stable_across_runs():
    a = build(sla())
    b = build(sla())
    assert [c.chunk_id for c in a[1]] == [c.chunk_id for c in b[1]]
    assert [c.model_dump() for c in a[1]] == [c.model_dump() for c in b[1]]


def test_continued_section_is_merged_with_lead_in():
    p1 = ("3.1 Error E03 - Expired Authorization\nError E03 indicates an expired authorization token. Ask an admin "
          "to reauthorize.\n3.2 First checks before a change\nConfirm whether the failure is reproducible.")
    p2 = ("This page continues section 3.1 for SyncBridge v2.1, code E03.\n3.1 Ordered diagnostic procedure - "
          "continued\nStep 1. Confirm the exact E03 code.\nStep 2. Ask the admin to reauthorize.\n"
          "3.3 Validation criteria\nThe next job completes.")
    d = doc([page(1, p1, doc_type="support_guide"), page(2, p2, doc_type="support_guide")],
            path="support_guides/g.pdf", doc_type="support_guide")
    parents, _ = build(d, doc_type="support_guide")
    p31 = [p for p in parents if p.section_number == "3.1"]
    assert len(p31) == 1 and len(p31[0].segments) == 2
    assert (p31[0].page, p31[0].page_end) == (1, 2)
    assert "This page continues section 3.1" in p31[0].original_text
    p32 = next(p for p in parents if p.section_number == "3.2")
    assert "continues section 3.1" not in p32.original_text and p32.page_end == 1


def test_memo_is_one_whole_document_parent():
    body1 = "1.1 Purpose\n" + "Routing guidance sentence number one is here. " * 40
    body2 = "2.1 Escalation\n" + "Escalation guidance sentence number two is here. " * 40
    d = doc([page(1, body1, doc_type="memo"), page(2, body2, doc_type="memo")],
            path="internal_memos/m.pdf", doc_type="memo", group_id="internal_memos")
    parents, children = build(d, unit="document", doc_type="memo")
    assert len(parents) == 1 and (parents[0].page, parents[0].page_end) == (1, 2)
    assert body1.split("\n")[1][:40] in parents[0].original_text and "Escalation guidance" in parents[0].original_text
    assert {c.section for c in children} == {"1.1 Purpose", "2.1 Escalation"}
    assert all(c.token_count <= 128 for c in children)
