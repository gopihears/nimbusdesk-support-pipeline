"""L7: every Build screen renders on a synthetic pack (CI) and on the real pack (corpus marker),
with the key interactions: reviewer override with a required note, the cleaning sample, the chunk
size slider and page switching."""

import json
import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from tests.helpers import build_mini_pack

SCREENS = ["corpus", "trust_gate", "parser_lab", "cleaning_lab", "chunking_lab", "hierarchy", "metadata",
           "enrichment", "inspect_save"]


def _screen(view: str, build: bool) -> None:
    import importlib

    import streamlit as st

    from app_support.session import get_context
    from nimbus.discovery import validate_corpus
    from nimbus.embedding import HashEmbedder
    from nimbus.pipeline import run_core

    ctx = get_context(st.session_state)
    if ctx.corpus is None:
        ctx.data_dir = st.session_state["_test_root"]
        ctx.corpus = validate_corpus(ctx.data_dir, {})
        if build:
            ctx.core_run = run_core(ctx.data_dir, ctx.corpus, HashEmbedder())
    importlib.import_module(f"views.{view}").render()


@pytest.fixture
def hash_embedder():
    import nimbus.embedding as emb
    from nimbus.embedding import HashEmbedder
    from views import core_build

    original = emb.default_embedder
    core_build.default_embedder = lambda: HashEmbedder()
    core_build._load_embedder.clear()
    yield
    core_build.default_embedder = original
    core_build._load_embedder.clear()


@pytest.fixture(scope="module")
def mini_root(tmp_path_factory):
    return build_mini_pack(tmp_path_factory.mktemp("pack"))


def _app(root, view, build=True) -> AppTest:
    at = AppTest.from_function(_screen, args=(view, build), default_timeout=120)
    at.session_state["_test_root"] = str(root)
    return at.run()


def _text(at) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [str(e.value) for kind in (at.error, at.warning, at.info, at.success) for e in kind]
    return "\n".join(parts)


@pytest.mark.parametrize("view", SCREENS)
def test_screen_renders_after_build(view, mini_root, hash_embedder):
    at = _app(mini_root, view)
    assert not at.exception, at.exception
    assert at.title[0].value


@pytest.mark.parametrize("view", [s for s in SCREENS if s != "corpus"])
def test_screen_offers_build_before_core(view, mini_root, hash_embedder):
    at = _app(mini_root, view, build=False)
    assert not at.exception
    buttons = [b.label for b in at.button]
    if view == "cleaning_lab":          # the cleaning sample works without a build
        assert "hours" in _text(at)
    assert "Build core" in buttons


def test_corpus_explorer_works_before_build_and_switches_pages(mini_root, hash_embedder):
    at = _app(mini_root, "corpus", build=False)
    assert not at.exception
    assert "not checked yet" in str(at.dataframe[0].value.values.tolist())
    at.radio(key="nd_corpus_page").set_value(2).run()
    assert not at.exception
    assert "4.2 runs from page 1 to page 2" in _text(at)


def test_trust_override_needs_a_note_and_applies_on_rebuild(mini_root, hash_embedder):
    at = _app(mini_root, "trust_gate")
    ctx = at.session_state["_nimbus_ctx"]
    held = "internal_memos/pilot-draft-2026.pdf"
    assert at.selectbox(key="nd_trust_pick").value == held       # first held document is preselected
    form_radio = next(r for r in at.radio if r.label == "Verdict")
    form_radio.set_value("accepted")
    next(t for t in at.text_area if t.label == "Note (required)").input("too short")
    next(b for b in at.button if b.label == "Save decision").click().run()
    assert any("required" in str(e.value) for e in at.error)
    assert held not in at.session_state["_nimbus_ctx"].trust_overrides
    next(t for t in at.text_area if t.label == "Note (required)").input("Owner confirmed approval on page 1.")
    next(b for b in at.button if b.label == "Save decision").click().run()
    assert not at.exception
    ctx = at.session_state["_nimbus_ctx"]
    assert ctx.trust_overrides[held]["verdict"] == "accepted"
    at.button(key="nd_build_trust").click().run()
    assert not at.exception
    run = at.session_state["_nimbus_ctx"].core_run
    assert next(a for a in run.assessments if a.source_path == held).verdict.value == "accepted"
    assert {m.label: m.value for m in at.metric}["Quarantined"] == "0"


def test_cleaning_sample_is_editable(mini_root, hash_embedder):
    at = _app(mini_root, "cleaning_lab")
    at.text_area(key="nd_clean_demo").input("Back in 2 hrs.\nRun: x --wait 2hrs").run()
    assert not at.exception
    text = _text(at)
    assert "<ins>hours.</ins>" in text and "<del>hrs.</del>" in text      # the change is marked in the diff
    assert "--wait 2hrs" in text and "hrs→hours ×1" in text              # the command line is untouched


def test_chunking_slider_and_four_tabs(mini_root, hash_embedder):
    at = _app(mini_root, "chunking_lab")
    assert len(at.tabs) == 4
    at.slider(key="nd_chunk_size").set_value(300).run()
    assert not at.exception
    methods = at.dataframe[0].value["Method"].tolist()
    assert methods == ["Fixed length", "Overlapping", "Recursive", "Semantic"]


def test_inspect_save_shows_three_inspections(mini_root, hash_embedder):
    at = _app(mini_root, "inspect_save")
    text = _text(at)
    for kind in ("Exclusion", "Table-derived fact", "Cross-page relationship"):
        assert kind in text
    assert "Not all three kinds" not in text


def _with_key(root, view, name, value):
    at = AppTest.from_function(_screen, args=(view, True), default_timeout=120)
    at.session_state["_test_root"] = str(root)
    at.run()
    at.session_state["_nimbus_ctx"].set_secret(name, value)
    return at.run()


def test_parser_lab_runs_llamaparse_with_a_fake_and_offers_the_choice(mini_root, hash_embedder, monkeypatch):
    from app_support import cloud
    from nimbus.adapters.llamacloud import FakeParser

    monkeypatch.setattr(cloud, "make_parser", lambda ctx: FakeParser())
    at = _with_key(mini_root, "parser_lab", "llama_cloud", "llx-test-key-0123456789abcdef")
    assert "Not run for this document yet." in _text(at)
    at.button(key="nd_lp_one").click().run()
    assert not at.exception, at.exception
    ctx = at.session_state["_nimbus_ctx"]
    assert "service_agreements/enterprise-sla-apac-2026.pdf" in ctx.llamaparse_pages
    assert "LlamaParse on 1 docs" in _text(at)
    at.radio(key="nd_parser_choice_service_agreements").set_value("llamaparse").run()
    assert ctx.parser_choice["service_agreements"] == "llamaparse"
    at.button(key="nd_build_parser").click().run()
    assert at.session_state["_nimbus_ctx"].core_run.parsed[
        "service_agreements/enterprise-sla-apac-2026.pdf"].parser == "llamaparse"
    assert "llx-test-key" not in _text(at)


def test_enrichment_screen_runs_llm_sample_with_a_fake(mini_root, hash_embedder, monkeypatch):
    from app_support import cloud
    from nimbus.adapters.base import Throttle
    from nimbus.adapters.llm import FakeCaller

    monkeypatch.setattr(cloud, "make_caller", lambda ctx: FakeCaller())
    monkeypatch.setattr(cloud, "make_throttle", lambda ctx: Throttle(min_interval=0, sleep=lambda s: None))
    at = _with_key(mini_root, "enrichment", "llm", "sk-or-v1-test-0123456789abcdef")
    at.button(key="nd_llm_sample").click().run()
    assert not at.exception, at.exception
    ctx = at.session_state["_nimbus_ctx"]
    assert ctx.llm_enrichment is not None and "enriched by the LLM" in _text(at)
    assert ctx.usage.summary()["llm"]["calls"] >= 1


def test_metadata_screen_runs_llamaextract_with_a_fake(mini_root, hash_embedder, monkeypatch):
    from app_support import cloud
    from nimbus.adapters.llamacloud import FakeExtractor

    monkeypatch.setattr(cloud, "make_extractor", lambda ctx: FakeExtractor())
    at = _with_key(mini_root, "metadata", "llama_cloud", "llx-test-key-0123456789abcdef")
    at.button(key="nd_lx_one").click().run()
    assert not at.exception, at.exception
    rows = at.dataframe[1].value
    assert "agree" in rows["Agreement"].tolist()


@pytest.mark.corpus
@pytest.mark.parametrize("view", SCREENS)
def test_screen_on_real_pack(view, hash_embedder):
    from tests.conftest import DEFAULT_PACK

    root = Path(os.environ.get("NIMBUS_DATA_DIR", DEFAULT_PACK))
    if not (root / "manifest.json").is_file():
        pytest.skip("real corpus not available")
    at = _app(root, view)
    assert not at.exception, at.exception
    if view == "inspect_save":
        assert "Not all three kinds" not in _text(at)
        assert "8 / 8 passed" in _text(at)


# ----------------------------------------------------------------------------- M4 screens
def _m4_screen(view: str, with_index: bool) -> None:
    import importlib

    import streamlit as st

    from app_support.cloud import build_index
    from app_support.session import get_context
    from nimbus.discovery import validate_corpus
    from nimbus.embedding import HashEmbedder
    from nimbus.pipeline import run_core, save_run

    ctx = get_context(st.session_state)
    if ctx.corpus is None:
        ctx.data_dir = st.session_state["_test_root"]
        ctx.corpus = validate_corpus(ctx.data_dir, {})
        ctx.core_run = run_core(ctx.data_dir, ctx.corpus, HashEmbedder())
        ctx.core_out_dir = save_run(ctx.core_run, ctx.workspace / "outputs" / ctx.core_run.run_id)
        if with_index:
            assert build_index(ctx, "memory", HashEmbedder()).ok
    importlib.import_module(f"views.{view}").render()


def _m4(root, view, with_index=True) -> AppTest:
    at = AppTest.from_function(_m4_screen, args=(view, with_index), default_timeout=120)
    at.session_state["_test_root"] = str(root)
    return at.run()


def test_index_builder_builds_in_memory_and_reconciles(mini_root, hash_embedder):
    at = _m4(mini_root, "index_builder", with_index=False)
    assert not at.exception, at.exception
    assert at.radio(key="nd_index_target").value == "memory"               # no Pinecone key: offline default
    at.button(key="nd_index_build").click().run()
    assert not at.exception, at.exception
    ctx = at.session_state["_nimbus_ctx"]
    assert ctx.index_report.reconciled and ctx.vector_store is not None
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Saved children"] == metrics["In namespace"] and metrics["From held documents"] == "0"
    assert "✓ counts reconcile" in _text(at)


def test_evidence_console_needs_an_index_first(mini_root, hash_embedder):
    at = _m4(mini_root, "evidence", with_index=False)
    assert not at.exception and "No index yet" in _text(at)


def test_evidence_console_retrieves_and_clarifies(mini_root, hash_embedder):
    at = _m4(mini_root, "evidence")
    assert not at.exception, at.exception
    at.button(key="nd_ev_go").click().run()
    assert "Type a question first." in _text(at)
    at.text_area(key="nd_ev_q").input("What is our P1 response time?")
    at.button(key="nd_ev_go").click().run()
    assert not at.exception, at.exception
    assert "Clarification needed" in _text(at)
    option = next(b for b in at.button if b.key and b.key.startswith("nd_ev_opt_"))
    option.click().run()
    assert not at.exception, at.exception
    bundle = at.session_state["nd_ev_bundle"]
    assert bundle.status == "retrieved" and bundle.applicability_ok and bundle.hits
    assert at.session_state["nd_ev_region"] == bundle.context["region"]     # the picker filled the context
    assert "Lineage:" in _text(at) and "approval_status" in "\n".join(c.value for c in at.code)


def test_compare_editions_needs_two_editions(mini_root, hash_embedder):
    at = _m4(mini_root, "compare")                 # the mini pack has one year only
    assert not at.exception, at.exception
    assert "Pick two different editions" in _text(at)


@pytest.mark.corpus
def test_compare_editions_on_real_pack(hash_embedder):
    from tests.conftest import DEFAULT_PACK

    root = Path(os.environ.get("NIMBUS_DATA_DIR", DEFAULT_PACK))
    if not (root / "manifest.json").is_file():
        pytest.skip("real corpus not available")
    at = _m4(root, "compare")
    at.button(key="nd_cmp_go").click().run()
    assert not at.exception, at.exception
    bundle = at.session_state["nd_cmp_bundle"]
    years = [s.scope["effective_year"] for s in bundle.searches]
    assert years == [2025, 2026] and all(s.hits for s in bundle.searches)
    for s in bundle.searches:                       # each side only shows its own edition
        assert {h.metadata["effective_year"] for h in s.hits} == {s.scope["effective_year"]}
    at.radio(key="nd_cmp_kind").set_value("versions").run()
    at.button(key="nd_cmp_go").click().run()
    bundle = at.session_state["nd_cmp_bundle"]
    assert [s.scope["product_version"] for s in bundle.searches] == ["v3.0", "v3.1"]
    assert all(h.applicable for h in bundle.hits)


# ----------------------------------------------------------------------------- M5 screens
def test_cited_answer_without_a_key_says_why_and_clarify_needs_no_model(mini_root, hash_embedder):
    at = _m4(mini_root, "evidence")
    at.text_area(key="nd_ev_q").input("What is our P1 response time?")
    at.button(key="nd_ev_go").click().run()
    at.button(key="nd_ev_answer_go").click().run()
    assert not at.exception, at.exception
    assert "no model call" in _text(at) and "Ask the customer" in _text(at)


def test_run_monitor_and_report_render_after_a_build(mini_root, hash_embedder):
    for view, expected in (("monitor", "Stage timeline"), ("report", "Rubric audit")):
        at = _m4(mini_root, view)
        assert not at.exception, at.exception
        text = _text(at)
        assert expected in [h.value for h in at.subheader], view
    assert "no session key or provider-format key" in text and "○ not run" in text      # evaluation not run yet


def test_evaluation_needs_an_index_first(mini_root, hash_embedder):
    at = _m4(mini_root, "evaluation", with_index=False)
    assert not at.exception and "No index yet" in _text(at)


@pytest.mark.corpus
def test_evaluation_screen_runs_all_50_and_meets_gates(hash_embedder):
    from tests.conftest import DEFAULT_PACK

    root = Path(os.environ.get("NIMBUS_DATA_DIR", DEFAULT_PACK))
    if not (root / "manifest.json").is_file():
        pytest.skip("real corpus not available")
    at = _m4(root, "evaluation")
    at.button(key="nd_eval_run").click().run()
    assert not at.exception, at.exception
    ctx = at.session_state["_nimbus_ctx"]
    assert len(ctx.evaluation["results"]) == 50 and ctx.eval_history[-1]["accepted"]
    out = Path(ctx.core_out_dir)
    assert {"retrieval_results.csv", "retrieval_results.json", "eval_report.md"} <= {p.name for p in out.iterdir()}
    assert "✓ gate met" in _text(at) and "✕ gate not met" not in _text(at)
    at.button(key="nd_study_unfiltered").click().run()
    assert not at.exception, at.exception
    assert ctx.evaluation["studies"]["unfiltered"][0]["out-of-scope passages with filters"] == 0
    assert "Study: unfiltered" in (out / "eval_report.md").read_text("utf-8")


def test_evidence_console_carries_document_type_and_policy_topic(tmp_path, hash_embedder):
    root = build_mini_pack(tmp_path / "pack")
    samples = [{"id": "S1", "question": "Which access rule applies to service accounts?",
                "context": {"policy_topic": "service_accounts"}},
               {"id": "S2", "question": "Is this guidance draft or approved?",
                "context": {"document_type": "memo"}}]
    (root / "sample_questions.json").write_text(json.dumps({"questions": samples}), encoding="utf-8")
    at = _m4(root, "evidence")
    assert not at.exception, at.exception
    at.selectbox(key="nd_ev_sample").set_value("S1 · " + samples[0]["question"]).run()
    assert at.text_input(key="nd_ev_policy_topic").value == "service_accounts"
    at.button(key="nd_ev_go").click().run()
    assert not at.exception, at.exception
    assert at.session_state["nd_ev_bundle"].context["policy_topic"] == "service_accounts"
    at.selectbox(key="nd_ev_sample").set_value("S2 · " + samples[1]["question"]).run()
    assert at.selectbox(key="nd_ev_document_type").value == "memo"
    assert at.text_input(key="nd_ev_policy_topic").value == ""           # the previous sample's topic is cleared
    at.button(key="nd_ev_go").click().run()
    context = at.session_state["nd_ev_bundle"].context
    assert context["document_type"] == "memo" and "policy_topic" not in context
