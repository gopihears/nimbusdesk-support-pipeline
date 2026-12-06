"""L1: cleaning (with a property-based check), metadata labels and page layout."""

import re

from hypothesis import given, settings
from hypothesis import strategies as st

from nimbus.cleaning import clean_for_search, fidelity_problems, protected_tokens
from nimbus.layout import PageLayout, normalise_line, repeated_header_lines
from nimbus.metadata import extract_metadata
from tests.helpers import page


# ------------------------------------------------------------------ cleaning
def test_abbreviation_expanded_in_prose_only():
    text = 'Wait 4 hrs after verification.\nDo NOT run "syncbridge --token E03 4 hrs"\n`retry 2 hrs`'
    out = clean_for_search(text).text
    assert "Wait 4 hours" in out
    assert '"syncbridge --token E03 4 hrs"' in out
    assert "`retry 2 hrs`" in out


def test_command_lines_are_not_touched():
    line = "Command: syncbridge diagnose --error E03 --version v2.1 --timeout 2 hrs"
    assert clean_for_search(line).text == line


def test_protected_tokens_survive():
    text = "Do NOT pay $12.00. CAN'T exceed 99.95% for v2.1. Refs ORG-000184 JOB-000907, codes E03 and EX-204."
    out = clean_for_search(text).text
    for token in ("NOT", "$12.00", "CAN'T", "99.95%", "v2.1", "ORG-000184", "JOB-000907", "E03", "EX-204"):
        assert token in out
    assert fidelity_problems(text, out) == []


def test_fidelity_detects_a_change():
    assert fidelity_problems("Trial plans are NOT eligible.", "Trial plans are eligible.")


TOKENS = ["NOT", "$12.00", "99.95%", "v2.1", "ORG-000184", "E03", "never", "--flag"]
WORDS = ["wait", "hrs", "the", "claim", "mins", "credit", "approx", "is", "window"]


@settings(max_examples=150, deadline=None)
@given(st.lists(st.sampled_from(TOKENS + WORDS), min_size=1, max_size=40),
       st.sampled_from([" ", "  ", "\n", " \t "]))
def test_property_cleaning_keeps_protected_tokens_in_order(words, sep):
    text = sep.join(words)
    out = clean_for_search(text).text
    assert protected_tokens(out) == protected_tokens(text)


# ------------------------------------------------------------------ metadata
GUIDE_LABELS = ("Version 2.1 | Effective year 2026 | Region: Global | Plan: All plans\n"
                "Document type: support_guide | Status: Approved | Owner: Product Reliability Engineering\n"
                "Product: SyncBridge | Product version: v2.1\n3.1 Error E03 - Expired Authorization\n")


def test_document_and_product_versions_are_separate():
    meta = extract_metadata(GUIDE_LABELS, "support_guide")
    assert meta.document_version == "2.1" and meta.product_version == "v2.1"
    assert meta.product == "SyncBridge" and meta.error_code == "E03"
    assert meta.region == "Global" and meta.plan == "All plans"
    assert meta.review_notes == []


def test_missing_labels_stay_none_with_notes():
    meta = extract_metadata("Version 2026.1 | Effective year 2026\nDocument type: sla | Status: Approved", "sla")
    assert meta.region is None and meta.plan is None
    assert "Missing printed label: region" in meta.review_notes
    assert meta.product is None and not any("product" in n for n in meta.review_notes)


def test_global_is_never_filled_in():
    meta = extract_metadata("Version 1 | Effective year 2026\nDocument type: memo | Status: Approved", "memo")
    assert meta.region is None and meta.plan is None


def test_document_type_mismatch_is_noted_not_hidden():
    meta = extract_metadata("Document type: memo | Status: Approved", "sla")
    assert meta.document_type == "memo"
    assert any("differs from the manifest" in n for n in meta.review_notes)


# ------------------------------------------------------------------ layout
def test_header_detection_ignores_page_numbers():
    assert normalise_line("Fictional training corpus | No real customers 12") == \
        normalise_line("Fictional  training corpus | No real customers 3")
    pages = [page(1, "Body one."), page(2, "Body two.")]
    headers = repeated_header_lines(pages)
    assert any(h.startswith("Fictional training corpus") for h in headers)
    assert "Body one." not in headers


def test_page_range_ignores_header_lines():
    pages = [page(1, "1.1 Intro\nFirst page body."), page(2, "Second page body.")]
    layout = PageLayout.build(pages)
    text = layout.text
    start = text.index("First page body.")
    end = text.index("Second page body.")       # span ends at page 2's header lines
    assert layout.page_range(start, end) == (1, 1)
    assert layout.page_range(start, end + 5) == (1, 2)
    assert re.search("Second page body", layout.strip_headers(0, len(text)))
    assert "NIMBUSDESK" not in layout.strip_headers(0, len(text))
