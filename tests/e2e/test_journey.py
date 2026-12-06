"""End-to-end: the real app in headless Chromium.

Offline-safe tests run anywhere (no keys, no network). The full journey also needs the real 30-PDF pack
(`corpus` marker; set NIMBUS_DATA_DIR). Run with:  pytest -m e2e   (or  pytest -m "e2e and not corpus")."""

from __future__ import annotations

import re

import pytest
from playwright.sync_api import Page, expect

from tests.e2e.conftest import E2E_PASSPHRASE, go, settle

pytestmark = pytest.mark.e2e

FOLDER_LABEL = "Folder that holds manifest.json and the four document-type folders"
STAGE_TITLES = ["Session Setup", "Corpus Explorer", "Trust Gate", "Parser Lab", "Cleaning Lab", "Chunking Lab",
                "Hierarchy", "Metadata", "Enrichment", "Inspect & Save", "Index Builder", "Evidence Console",
                "Compare Editions", "Evaluation", "Run Monitor", "Run Report"]
# Test-only value in OpenRouter's format. The LLM base URL is set to a non-https address, so the key
# check fails locally and nothing is sent anywhere.
FAKE_LLM_KEY = "sk-or-v1-" + "e2e0" * 16


def _open(page: Page, url: str) -> None:
    page.goto(url)
    settle(page)


def _check_folder(page: Page, folder: str) -> None:
    box = page.get_by_role("textbox", name=FOLDER_LABEL)
    box.fill(folder)
    box.press("Enter")
    settle(page)
    page.get_by_role("button", name="Check folder").click()
    settle(page)


def test_shell_lists_every_stage(page: Page, app_url: str) -> None:
    _open(page, app_url)
    expect(page.get_by_text("1 · Data folder")).to_be_visible()
    nav = page.get_by_test_id("stSidebarNav")
    for title in STAGE_TITLES:
        expect(nav.get_by_role("link", name=title, exact=True)).to_be_visible()
    expect(page.get_by_role("button", name="Start building →")).to_be_disabled()


def test_locked_stages_explain_themselves(page: Page, app_url: str) -> None:
    _open(page, app_url)
    for title in ("Trust Gate", "Evidence Console", "Evaluation", "Run Report"):
        go(page, title)


def test_wrong_folder_is_rejected(page: Page, app_url: str, tmp_path) -> None:
    (tmp_path / "flattened.pdf").write_bytes(b"%PDF-1.4\n")
    _open(page, app_url)
    _check_folder(page, str(tmp_path))
    expect(page.get_by_text("The folder can't be used yet")).to_be_visible()
    expect(page.get_by_role("button", name="Start building →")).to_be_disabled()


def test_keys_are_masked_never_echoed_and_forgotten(page: Page, app_url: str) -> None:
    _open(page, app_url)
    for label in ("Pinecone", "LlamaCloud", "OpenRouter (LLM)"):
        expect(page.get_by_label(label, exact=True)).to_have_attribute("type", "password")
    base = page.get_by_label("LLM base URL (OpenAI-compatible)")
    base.fill("http://127.0.0.1:9/v1")
    base.press("Tab")
    settle(page)
    namespace_before = re.search(r"nimbus-[0-9a-f]{8}", page.content())

    page.get_by_label("OpenRouter (LLM)", exact=True).fill(FAKE_LLM_KEY)
    page.get_by_role("button", name="Save and check keys").click()
    settle(page)
    html = page.content()
    assert FAKE_LLM_KEY not in html, "the raw key reached the page"
    assert FAKE_LLM_KEY not in page.url
    for field in page.locator("input").all():
        assert FAKE_LLM_KEY not in (field.input_value() or "")
    row = page.get_by_role("main").locator("tr").filter(has_text="OpenRouter (LLM)")
    expect(row).not_to_contain_text("not set")                    # saved, shown masked
    expect(row).to_contain_text("✕")                              # and the local check failed

    page.get_by_role("button", name="Forget keys").click()
    settle(page)
    expect(page.get_by_role("main").locator("tr").filter(has_text="OpenRouter (LLM)")).to_contain_text("not set")
    namespace_after = re.search(r"nimbus-[0-9a-f]{8}", page.content())
    assert namespace_before and namespace_after and namespace_before.group(0) != namespace_after.group(0)


def test_passphrase_gate(page: Page, gated_url: str) -> None:
    _open(page, gated_url)
    expect(page.get_by_test_id("stSidebarNav")).to_have_count(0)
    phrase = page.get_by_label("Passphrase")
    phrase.fill("not the passphrase")
    page.get_by_role("button", name="Enter").click()
    settle(page)
    expect(page.get_by_text("That passphrase is not correct.")).to_be_visible()
    page.get_by_label("Passphrase").fill(E2E_PASSPHRASE)
    page.get_by_role("button", name="Enter").click()
    settle(page)
    expect(page.get_by_text("1 · Data folder")).to_be_visible()


@pytest.mark.corpus
def test_full_journey_on_the_pack(page: Page, app_url: str, pack_dir) -> None:
    """Session Setup → Trust Gate → Index Builder → Evidence Console → Evaluation → Run Monitor → Run Report,
    all in one browser session with no keys (in-memory index, offline)."""
    page.set_default_timeout(60_000)
    _open(page, app_url)
    _check_folder(page, str(pack_dir))
    expect(page.get_by_text("✓ 30 PDFs in 4 folders")).to_be_visible()

    go(page, "Trust Gate")
    page.get_by_role("button", name="Build core").click()
    settle(page, timeout=600_000)
    metrics = page.get_by_test_id("stMetric")
    expect(metrics.filter(has_text="Accepted")).to_contain_text("27")
    expect(metrics.filter(has_text="Quarantined")).to_contain_text("3")

    go(page, "Index Builder")
    page.get_by_role("button", name=re.compile(r"^Build the index \(In-memory")).click()
    settle(page, timeout=600_000)
    expect(page.get_by_text(re.compile(r"\d+ vectors"))).not_to_have_count(0)

    go(page, "Evidence Console")
    page.get_by_test_id("stSelectbox").filter(has_text="Start from a sample question").click()
    page.get_by_role("option", name=re.compile(r"^Q01 ·")).click()
    settle(page)
    expect(page.get_by_role("textbox", name="Question", exact=True)).not_to_have_value("")
    page.get_by_role("button", name="Retrieve").click()
    settle(page)
    expect(page.get_by_text("Parent context", exact=False).first).to_be_visible()

    go(page, "Evaluation")
    page.get_by_role("button", name="Run all 50 questions").click()
    settle(page, timeout=900_000)
    expect(page.get_by_text("✓ gate met")).to_have_count(5)
    expect(page.get_by_text("✕ gate not met")).to_have_count(0)

    go(page, "Run Monitor")
    expect(page.get_by_text("Result-status mix")).to_be_visible()

    go(page, "Run Report")
    expect(page.get_by_text("✓ no session key or provider-format key in any saved file")).to_be_visible()


def _pick(page: Page, label: str, option: str) -> None:
    page.get_by_test_id("stSelectbox").filter(has_text=label).first.click()
    page.get_by_role("option", name=option, exact=True).click()
    settle(page)


def test_query_ui_on_a_saved_knowledge_base(page: Page, kb_url: str) -> None:
    """Notebook 2: the UI starts on notebook 1's saved knowledge base; load it, ask with context, get evidence;
    ask without the context the answer depends on, get a clarification instead of a guess."""
    _open(page, kb_url)
    folder = page.get_by_role("textbox", name="Folder with knowledge_base.json, parents.json and children.json")
    expect(folder).not_to_have_value("")                                   # pre-filled from NIMBUS_KB_DIR
    expect(page.get_by_text("quarantined, never indexed")).to_be_visible()
    page.get_by_role("button", name="Load knowledge base").click()
    settle(page)
    expect(page.get_by_text(re.compile(r"Knowledge base \w+ loaded"))).to_be_visible()
    page.get_by_role("button", name="Ask a question → Evidence Console").click()
    settle(page)
    expect(page.get_by_role("heading", name="Evidence Console", exact=True)).to_be_visible()

    page.get_by_role("textbox", name="Question", exact=True).fill("What is the P1 first response target?")
    page.get_by_role("button", name="Retrieve").click()
    settle(page)
    expect(page.get_by_text("Clarification needed")).to_be_visible()      # no region/plan: ask, don't guess

    for label, option in (("Year", "2026"), ("Region", "EMEA"), ("Plan", "Enterprise")):
        _pick(page, label, option)
    page.get_by_role("button", name="Retrieve").click()
    settle(page)
    expect(page.get_by_text("Parent context", exact=False).first).to_be_visible()
    expect(page.get_by_text("enterprise-sla-apac-2026.pdf").first).to_be_visible()
    expect(page.get_by_text("pilot-draft-2026.pdf")).to_have_count(0)      # quarantined memo never shown
