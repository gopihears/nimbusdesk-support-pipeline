"""Cited answer (plan 6.7): grounded, cited, abstaining, and never fed a gap or clarify case."""

from __future__ import annotations

import pytest

from nimbus.answer import AnswerSentence, FakeAnswerCaller, answer, check, user_prompt
from nimbus.discovery import validate_corpus
from nimbus.embedding import HashEmbedder
from nimbus.indexing import InMemoryStore, index_children
from nimbus.pipeline import run_core
from nimbus.retrieval import PARTIAL, Retriever
from tests.helpers import build_mini_pack


@pytest.fixture(scope="module")
def retriever(tmp_path_factory):
    root = build_mini_pack(tmp_path_factory.mktemp("pack"))
    run = run_core(root, validate_corpus(root, {}), HashEmbedder())
    store = InMemoryStore()
    index_children(run.children, HashEmbedder(), store, "ns", {a.source_path for a in run.held})
    meta = run.metadata["service_agreements/enterprise-sla-apac-2026.pdf"]
    SCOPE.update(effective_year=meta.effective_year, region=meta.region, plan=meta.plan)
    return Retriever(store, HashEmbedder(), run.children, run.parents, "ns")


SCOPE: dict = {}


def test_answer_cites_only_retrieved_passages(retriever):
    bundle = retriever.retrieve("What is the P1 first-response target?", SCOPE)
    result = answer(bundle, FakeAnswerCaller())
    assert result.status == "answered" and result.shown and result.called_model
    ids = {h.chunk_id for h in bundle.hits}
    assert all(set(s.citations) <= ids for s in result.shown)


def test_unsupported_numbers_and_promises_are_blocked(retriever):
    bundle = retriever.retrieve("What is the P1 first-response target?", SCOPE)
    cid = bundle.hits[0].chunk_id
    scripted = {"sentences": [
        {"text": "The P1 target is 7 minutes.", "citations": [cid]},                  # number not in passage
        {"text": "A full cash refund is guaranteed.", "citations": [cid]},            # adds a promise
        {"text": "See the agreement.", "citations": ["made-up-id"]},                   # cites nothing retrieved
        {"text": "No citation here.", "citations": []}]}
    result = answer(bundle, FakeAnswerCaller(scripted))
    assert result.status == "blocked" and not result.shown and len(result.blocked) == 4
    reasons = " ".join(p for s in result.blocked for p in s.problems)
    assert "'7 minutes'" in reasons and "cash" in reasons
    assert "not retrieved" in reasons and "cites no passage" in reasons


def test_gaps_and_clarify_never_call_the_model(retriever):
    caller = FakeAnswerCaller()
    gap = answer(retriever.retrieve("What is the P1 target?", {**SCOPE, "effective_year": 2031}), caller)
    ask = answer(retriever.retrieve("What is our P1 response time?", {}), caller)
    assert gap.status == "abstained" and ask.status == "clarify" and caller.calls == 0
    assert "region" in ask.note or "plan" in ask.note


def test_partial_prompt_says_what_is_missing(retriever):
    bundle = retriever.retrieve("What is the P1 first-response target?", SCOPE)
    bundle.status = PARTIAL
    bundle.warnings = ["The approved source says the exact rate is not provided."]
    assert "not provided" in user_prompt(bundle, [])


def test_echoed_chunk_ids_and_scope_labels_are_not_unsupported_numbers():
    """Seen in the first live run: the model wrote the citation into the sentence and named the scope
    year, and the check read '3799', '05', '01' and '2025,' as numbers missing from the passage."""
    cid = "b3799a9773-s05-c01"
    texts = {cid: "Recovery audit records are retained for 90 days."}
    labels = {cid: "Access policy · APAC · Standard · 2025 access-policy-2025.pdf 2.3 Approval and Audit pages 2-2"}
    s = check(AnswerSentence(text=f"In 2025, recovery audit records are kept for 90 days [{cid}].", citations=[cid]),
              texts, labels)
    assert s.ok, s.problems
    assert cid not in s.text and s.text.endswith("90 days.")
    wrong = check(AnswerSentence(text=f"In 2026, records are kept for 180 days ({cid}).", citations=[cid]),
                  texts, labels)
    assert "'2026' is not in the cited passages" in wrong.problems           # a label only supports its own scope
    assert "'180' is not in the cited passages" in wrong.problems


def test_check_accepts_a_faithful_sentence():
    texts = {"c1": "P1 - service unavailable 60 minutes 24 hours / 7 days"}
    ok = check(AnswerSentence(text="P1 has a 60 minutes first-response target, 24 hours / 7 days.",
                              citations=["c1"]), texts)
    assert ok.ok, ok.problems
