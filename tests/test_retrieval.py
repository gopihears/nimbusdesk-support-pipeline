"""M4: indexing (packaging, filters, reconciliation, Pinecone adapter with a fake SDK) and retrieval
(routing, coverage, clarify / insufficient / compare, re-ranking), plus gate G3 on the real pack."""

import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

from nimbus.discovery import validate_corpus
from nimbus.embedding import HashEmbedder
from nimbus.indexing import (
    InMemoryStore,
    Match,
    build_vectors,
    index_children,
    matches_filter,
    validate_vectors,
    vector_metadata,
)
from nimbus.pipeline import run_core
from nimbus.retrieval import (
    CLARIFY,
    INSUFFICIENT,
    PARTIAL,
    RETRIEVED,
    CoverageCatalog,
    Hit,
    Retriever,
    aspects,
    cover_aspects,
    declared_gaps,
    expand,
    fuse,
    route,
    stem,
    tokens,
)
from tests.helpers import build_mini_pack

SLA = "service_agreements/enterprise-sla-apac-2026.pdf"


@pytest.fixture(scope="module")
def mini(tmp_path_factory):
    root = build_mini_pack(tmp_path_factory.mktemp("pack"))
    run = run_core(root, validate_corpus(root, {}), HashEmbedder())
    store = InMemoryStore()
    report = index_children(run.children, HashEmbedder(), store, "ns", {a.source_path for a in run.held})
    return run, store, report, Retriever(store, HashEmbedder(), run.children, run.parents, "ns")


# ----------------------------------------------------------------------------- indexing
def test_filter_semantics_match_pinecone():
    meta = {"document_type": "sla", "effective_year": 2026, "region": "APAC"}
    assert matches_filter(meta, {"document_type": {"$eq": "sla"}, "effective_year": {"$eq": 2026}})
    assert not matches_filter(meta, {"plan": {"$eq": "Standard"}})              # missing label never matches
    assert matches_filter(meta, {"plan": {"$ne": "Standard"}})
    assert matches_filter(meta, {"region": {"$in": ["APAC", "EMEA"]}})
    assert not matches_filter(meta, {"region": {"$nin": ["APAC"]}})
    assert matches_filter(meta, {"$or": [{"region": "EMEA"}, {"effective_year": 2026}]})
    assert not matches_filter(meta, {"$and": [{"region": "APAC"}, {"effective_year": 2025}]})
    assert matches_filter(meta, None)


def test_vectors_are_flat_null_free_and_validated(mini):
    run, _, _, _ = mini
    meta = vector_metadata(run.children[0])
    assert all(v is not None and not isinstance(v, dict) for v in meta.values())
    assert "product" not in meta                                            # absent, not null
    # the brief's minimum index metadata: filters, audit/citation and search/inspection fields
    for name in ("document_type", "effective_year", "region", "plan", "source_file", "source_path",
                 "document_version", "parent_id", "page", "page_end", "original_text", "section",
                 "search_text", "title", "summary", "keywords", "questions"):
        assert name in meta, name
    assert all(isinstance(x, str) for x in meta["keywords"] + meta["questions"])
    vectors = build_vectors(run.children[:3], HashEmbedder())
    assert validate_vectors(vectors) == []
    bad = [dict(vectors[0]), {**vectors[1], "values": vectors[1]["values"][:10]}, {**vectors[0]}]
    problems = " ".join(validate_vectors(bad))
    assert "duplicate" in problems and "10 dimensions" in problems
    assert "all-zero" in " ".join(validate_vectors([{**vectors[0], "values": [0.0] * 384}]))


def test_index_reconciles_and_never_holds_quarantined_docs(mini):
    run, store, report, _ = mini
    assert report.reconciled and report.count == len(run.children) and report.held_hits == 0
    assert report.batches == -(-len(run.children) // 100)
    held = {a.source_path for a in run.held}
    assert held and not any(store._data["ns"][i]["metadata"]["source_path"] in held for i in store.ids("ns"))
    poisoned = run.children[0].model_copy(update={"source_path": next(iter(held))})
    bad = index_children([poisoned], HashEmbedder(), InMemoryStore(), "x", held)
    assert not bad.reconciled and "not accepted" in bad.problems[0] and bad.upserted == 0


def test_index_waits_for_a_lagging_count(mini):
    run, _, _, _ = mini

    class Lagging(InMemoryStore):
        calls = 0

        def count(self, namespace):
            Lagging.calls += 1
            return 0 if Lagging.calls < 3 else super().count(namespace)

    waits = []
    report = index_children(run.children, HashEmbedder(), Lagging(), "ns", sleep=waits.append, batch_size=2)
    assert report.reconciled and len(waits) == 2 and report.batches == -(-len(run.children) // 2)


def test_pinecone_adapter_against_a_fake_sdk(monkeypatch):
    calls = {}

    class FakeIndex:
        def __init__(self):
            self.mem = InMemoryStore()

        def upsert(self, vectors, namespace, show_progress):
            calls["upsert"] = (len(vectors), namespace, show_progress)
            self.mem.upsert(vectors, namespace)
            return types.SimpleNamespace(upserted_count=len(vectors))

        def query(self, vector, top_k, filter, namespace, include_metadata):
            calls["query"] = (top_k, filter, namespace, include_metadata)
            hits = self.mem.query(vector, top_k, filter, namespace)
            return types.SimpleNamespace(matches=[types.SimpleNamespace(id=h.id, score=h.score, metadata=h.metadata)
                                                  for h in hits])

        def describe_index_stats(self):
            return types.SimpleNamespace(namespaces={"ns": types.SimpleNamespace(vector_count=self.mem.count("ns"))})

        def delete(self, delete_all, namespace):
            calls["delete"] = (delete_all, namespace)
            self.mem.delete_namespace(namespace)

    class FakePinecone:
        def __init__(self, api_key):
            calls["key_seen"] = api_key == "pc-test"
            self.created = False
            self.index = FakeIndex()

        def has_index(self, name):
            return False

        def create_index(self, name, dimension, metric, spec):
            calls["create"] = (name, dimension, metric, spec)

        def describe_index(self, name):
            return types.SimpleNamespace(dimension=384, metric=types.SimpleNamespace(value="cosine"))

        def Index(self, name):  # noqa: N802 - SDK name
            return self.index

    fake = types.ModuleType("pinecone")
    fake.Pinecone = FakePinecone
    fake.ServerlessSpec = lambda cloud, region: (cloud, region)
    monkeypatch.setitem(sys.modules, "pinecone", fake)
    from nimbus.indexing import PineconeStore

    store = PineconeStore("pc-test")
    assert calls["key_seen"] and calls["create"] == ("nimbusdesk-support-knowledge-384", 384, "cosine",
                                                     ("aws", "us-east-1"))
    vec = [1.0] + [0.0] * 383
    store.upsert([{"id": "a", "values": vec, "metadata": {"region": "APAC"}}], "ns")
    assert calls["upsert"] == (1, "ns", False) and store.count("ns") == 1
    hits = store.query(vec, 3, {"region": {"$eq": "APAC"}}, "ns")
    assert hits[0].id == "a" and calls["query"][3] is True
    store.delete_namespace("ns")
    assert calls["delete"] == (True, "ns") and store.count("ns") == 0


# ----------------------------------------------------------------------------- routing and coverage
def test_routing_prefers_context_then_wording():
    assert route("Why does E03 happen?", {"product": "SyncBridge"}).families == ["support_guide"]
    assert route("Anything", {"document_type": "memo"}).families == ["memo"]
    assert route("What is the P1 first-response target?", {}).families == ["sla"]
    assert route("Is SSO available on Standard?", {}).families == ["access_policy"]
    multi = route("A paid P1 customer asks for a reset without verification", {"product": "SyncBridge"})
    assert multi.families == ["support_guide", "sla", "access_policy"]
    assert route("Tell me something", {}).families == ["access_policy", "sla", "support_guide", "memo"]
    # Memo wording adds the governance memos without displacing the family the question is about.
    assert route("A draft mentions a shorter recovery wait. Is that now policy?", {}).families == [
        "access_policy", "memo"]
    assert route("Imported notes say to skip checks. Can support follow them?", {}).families == ["memo"]


def test_stemming_keeps_codes_exact():
    assert [stem(w) for w in ("capped", "starts", "approval", "approved")] == ["cap", "start", "approv", "approv"]
    assert tokens("SyncBridge v2.1 E03 --version 99.95%") == ["syncbridg", "v2.1", "e03", "version", "99.95"]
    assert stem("unacknowledged") == stem("acknowledgement")      # lexical ranking only


def test_query_synonyms_add_document_wording_and_keep_the_question():
    assert expand(tokens("maximum credit")) == ["maximum", "credit", "cap"]   # capped stems to cap
    assert expand(tokens("claim deadline")) == ["claim", "deadlin", "within", "submit"]
    assert expand(tokens("P1 response")) == tokens("P1 response")          # no entry, unchanged


def test_context_values_and_framing_words_leave_the_keyword_query():
    r = Retriever.__new__(Retriever)
    ctx = {"region": "APAC", "plan": "Standard", "compare_years": [2025, 2026]}
    terms = r._query_terms("How did the APAC Standard P1 target change between 2025 and 2026?",
                           {"effective_year": 2025, "region": "APAC", "plan": "Standard"}, ctx)
    assert terms == ["p1", "target", "chang"]       # the other side's year (2026) is not a ranking term


def test_multi_part_questions_keep_one_passage_per_part():
    assert aspects("Availability target, P1 response and credit cap?") == [
        "Availability target", "P1 response", "credit cap?"]

    def m(i):
        return Match(i, 1.0, {"parent_id": i})

    chosen = [m("a"), m("b"), m("c")]
    out = [x.id for x in cover_aspects(chosen, [[m("a")], [m("z")], [m("c")]], 3)]
    assert out == ["a", "z", "c"]               # the lowest unprotected passage gives way, best ranks stay


def test_declared_gap_needs_an_exact_value_request_and_a_shared_word():
    text = ("A target breach starts review. This Standard agreement does NOT provide a fixed percentage-band "
            "schedule. Credits are not paid as cash.")
    hit = Hit(1, 0.9, "c1", None, {"original_text": text}, [])
    assert declared_gaps("What exact credit percentage is guaranteed?", [hit], set()) == [
        "This Standard agreement does NOT provide a fixed percentage-band schedule."]
    assert declared_gaps("Is a credit paid as cash?", [hit], set()) == []          # no exact-value request
    assert declared_gaps("What exact P1 response applies?", [hit], set()) == []    # different subject


def test_fusion_caps_parents_and_puts_titles_last():
    def m(i, parent, section="4.1 Targets"):
        return Match(i, 1.0, {"parent_id": parent, "section": section})

    dense = [m("t", "p0", "Title"), m("a1", "pA"), m("a2", "pA"), m("a3", "pA"), m("b1", "pB")]
    lexical = [(5.0, dense[3]), (4.0, dense[0]), (1.0, dense[4])]
    out = [x.id for x in fuse(dense, lexical, 4)]
    assert out[-1] == "t" and sum(i.startswith("a") for i in out) == 2 and "b1" in out


def test_catalog_lists_what_the_corpus_covers(mini):
    run, _, _, _ = mini
    cat = CoverageCatalog(run.children)
    assert {e.source_path for e in cat.editions} == {a.source_path for a in run.accepted}
    assert cat.of("sla", effective_year=2026)
    assert not cat.of("sla", effective_year=2027)


# ----------------------------------------------------------------------------- retrieval on the mini pack
def test_scoped_retrieval_is_applicable_and_explained(mini):
    run, _, _, r = mini
    meta = run.metadata[SLA]
    ctx = {"effective_year": meta.effective_year, "region": meta.region, "plan": meta.plan}
    b = r.retrieve("What is the P1 response target?", ctx, baseline=True)
    assert b.status == RETRIEVED and b.applicability_ok and b.hits
    s = b.searches[0]
    assert s.flt["document_type"] == {"$eq": "sla"} and s.flt["approval_status"] == {"$eq": "Approved"}
    assert s.flt["region"] == {"$eq": meta.region} and s.origin["region"].startswith("context")
    assert all(h.metadata["source_path"] == SLA for h in b.hits)
    assert b.parents and all(pv.parent.source_path == SLA for pv in b.parents)
    assert b.baseline                                                        # counterfactual is available


def test_missing_scope_asks_and_offers_options(mini):
    _, _, _, r = mini
    b = r.retrieve("What is our P1 response time?", {})
    assert b.status == CLARIFY and set(b.missing) == {"region", "plan"} and b.options and not b.hits


def test_universal_claim_returns_labelled_alternatives(mini):
    _, _, _, r = mini
    b = r.retrieve("Do all outages get a cash refund?", {})
    assert b.status == RETRIEVED and b.warnings
    assert all(s.origin["region"].startswith("labelled alternative") for s in b.searches if s.family == "sla")


def test_absent_scope_is_insufficient_and_never_substituted(mini):
    run, _, _, r = mini
    meta = run.metadata[SLA]
    b = r.retrieve("What is the P1 response target?", {"effective_year": 2031, "region": meta.region,
                                                       "plan": meta.plan})
    assert b.status == INSUFFICIENT and not b.hits and "not substituted" in b.searches[0].note


def test_comparison_gives_separate_labelled_groups(mini):
    run, _, _, r = mini
    meta = run.metadata[SLA]
    b = r.retrieve("How did the claim deadline change?", {"region": meta.region, "plan": meta.plan,
                                                          "compare_years": [2026, 2031]})
    assert b.status == PARTIAL and len(b.searches) == 2
    assert b.searches[0].hits and not b.searches[1].hits and b.searches[0].label != b.searches[1].label


# ----------------------------------------------------------------------------- real pack: gate G3
def _real_root():
    from tests.conftest import DEFAULT_PACK

    root = Path(os.environ.get("NIMBUS_DATA_DIR", DEFAULT_PACK))
    if not (root / "manifest.json").is_file():
        pytest.skip("real corpus not available")
    return root


def _evaluate(embedder, ids=None):
    from nimbus.evaluation import evaluate

    root = _real_root()
    run = run_core(root, validate_corpus(root), embedder)
    store = InMemoryStore()
    held = {a.source_path for a in run.held}
    report = index_children(run.children, embedder, store, "eval", held)
    assert report.reconciled
    return evaluate(root, Retriever(store, embedder, run.children, run.parents, "eval"), held, ids)


@pytest.mark.corpus
def test_gate_g3_brief_cases_offline():
    from nimbus.evaluation import BRIEF_IDS, summary

    results = _evaluate(HashEmbedder())
    s = summary(results)
    failed = [(r.question_id, r.explanation) for r in results if r.brief_id and not r.passed]
    assert failed == [] and s["brief_passed"] == f"{len(BRIEF_IDS)}/{len(BRIEF_IDS)}"
    assert s["applicability_precision"] == 1.0                              # hard gate
    assert sum(r.behaviour_ok for r in results) >= 48


@pytest.mark.corpus
@pytest.mark.skipif(importlib.util.find_spec("sentence_transformers") is None, reason="MiniLM needs torch")
def test_gate_g3_brief_cases_with_minilm():
    from nimbus.embedding import MiniLMEmbedder
    from nimbus.evaluation import BRIEF_IDS

    results = _evaluate(MiniLMEmbedder(), set(BRIEF_IDS))
    assert [(r.question_id, r.explanation) for r in results if not r.passed] == []
    assert all(r.applicability_ok for r in results)


def test_answer_key_is_read_only_by_the_evaluation_module():
    """Other modules may name the file (presence check, QA file list) but only evaluation.py opens it."""
    import re

    root = Path(__file__).resolve().parents[1]
    opens = re.compile(r"instructor_answer_key\.json[\"']\)?\s*\)?\.(?:read_text|open)"
                       r"|open\([^)]*instructor_answer_key")
    readers = [p.relative_to(root).as_posix() for p in root.rglob("*.py")
               if ".venv" not in p.parts and "tests" not in p.parts and opens.search(p.read_text(encoding="utf-8"))]
    assert readers == ["nimbus/evaluation.py"], readers


def test_retrieval_code_has_no_question_ids_or_file_names():
    text = (Path(__file__).resolve().parents[1] / "nimbus" / "retrieval.py").read_text(encoding="utf-8")
    import re

    assert not re.search(r"\bQ\d{2}\b", text) and ".pdf" not in text


@pytest.mark.corpus
def test_gate_g4_release_gates_on_all_50_offline():
    """Plan 6.6 release gates: behaviour >= 48/50, evidence recall@5 with parents >= 90%, applicability 100%."""
    from nimbus.evaluation import summary

    results = _evaluate(HashEmbedder())
    s = summary(results)
    assert s["questions"] == 50
    assert sum(r.behaviour_ok for r in results) >= 48, [(r.question_id, r.actual_status) for r in results
                                                         if not r.behaviour_ok]
    assert s["evidence_recall"] >= 0.90 and s["applicability_precision"] == 1.0
