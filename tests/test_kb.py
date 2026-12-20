"""Notebook 1 -> notebook 2 hand-off: a saved knowledge base loads into a fresh session and answers queries
without a rebuild; bad folders, wrong stores and missing keys are refused with a reason."""

import json

import pytest

from app_support.kb import KB_FILE, held_sources, kb_namespace, load_knowledge_base, read_kb, write_kb_manifest
from app_support.session import SessionContext
from nimbus.discovery import validate_corpus
from nimbus.embedding import HashEmbedder
from nimbus.indexing import InMemoryStore, index_children
from nimbus.pipeline import run_core, save_run
from tests.helpers import build_mini_pack


@pytest.fixture(scope="module")
def kb(tmp_path_factory):
    """What notebook 1 leaves behind, built from the synthetic mini pack."""
    root = build_mini_pack(tmp_path_factory.mktemp("pack"))
    emb = HashEmbedder()
    run = run_core(root, validate_corpus(root, {}), emb)
    out = save_run(run, tmp_path_factory.mktemp("kb"))
    held = {a.source_path for a in run.held}
    report = index_children(run.children, emb, InMemoryStore(), kb_namespace(run.run_id), held)
    write_kb_manifest(out, run_id=run.run_id, report=report, embedder_name=emb.name, held=held)
    return root, out, run


def test_manifest_describes_the_index_and_holds_no_keys(kb):
    _, out, run = kb
    info, problems = read_kb(out)
    assert problems == [] and info is not None
    assert info["namespace"] == kb_namespace(run.run_id) and info["dimension"] == 384
    assert info["children"] == len(run.children) and info["reconciled"]
    assert info["held_sources"] == sorted(a.source_path for a in run.held)
    assert not any("key" in k.lower() for k in info)


def test_load_in_memory_then_query(kb, tmp_path):
    root, out, run = kb
    ctx = SessionContext(data_dir=str(root), runs_root=tmp_path)
    result = load_knowledge_base(ctx, out, HashEmbedder(), use_pinecone=False)
    assert result.ok, result.message
    assert ctx.core_run is None and ctx.vector_store is not None          # nothing rebuilt from PDFs
    assert ctx.index_report.reconciled and ctx.index_report.held_hits == 0
    assert ctx.query_namespace == ctx.namespace                          # in-memory: this session's namespace
    assert held_sources(ctx) == {a.source_path for a in run.held}

    from app_support.cloud import retriever

    bundle = retriever(ctx, HashEmbedder()).retrieve(
        "What is the P1 response target?", {"effective_year": 2026, "region": "EMEA", "plan": "Enterprise"})
    assert bundle.status == "retrieved", bundle.status
    assert bundle.hits and all(h.applicable for h in bundle.hits)
    assert not any(h.metadata["source_path"] in held_sources(ctx) for h in bundle.hits)


def test_refusals_name_the_reason(kb, tmp_path):
    root, out, _ = kb
    ctx = SessionContext(data_dir=str(root), runs_root=tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    bad = load_knowledge_base(ctx, empty, HashEmbedder(), use_pinecone=False)
    assert not bad.ok and "missing children.json" in bad.message
    wrong_store = load_knowledge_base(ctx, out, HashEmbedder(), use_pinecone=True)
    assert not wrong_store.ok and "did not build a Pinecone index" in wrong_store.message


def test_pinecone_mode_needs_this_sessions_key(kb, tmp_path):
    root, out, _ = kb
    folder = tmp_path / "pc"
    folder.mkdir()
    for f in out.iterdir():
        (folder / f.name).write_bytes(f.read_bytes())
    info = json.loads((folder / KB_FILE).read_text("utf-8"))
    (folder / KB_FILE).write_text(json.dumps({**info, "store": "pinecone"}), encoding="utf-8")
    ctx = SessionContext(data_dir=str(root), runs_root=tmp_path)
    result = load_knowledge_base(ctx, folder, HashEmbedder(), use_pinecone=True)
    assert not result.ok and "Pinecone key" in result.message and ctx.vector_store is None


def test_loading_refuses_records_that_contain_a_quarantined_document(kb, tmp_path):
    root, out, run = kb
    folder = tmp_path / "tampered"
    folder.mkdir()
    for f in out.iterdir():
        (folder / f.name).write_bytes(f.read_bytes())
    info = json.loads((folder / KB_FILE).read_text("utf-8"))
    info["held_sources"].append(run.children[0].source_path)
    (folder / KB_FILE).write_text(json.dumps(info), encoding="utf-8")
    ctx = SessionContext(data_dir=str(root), runs_root=tmp_path)
    result = load_knowledge_base(ctx, folder, HashEmbedder(), use_pinecone=False)
    assert not result.ok and "quarantined" in result.message


def test_second_session_reuses_the_passage_vectors(kb, tmp_path):
    """A hosted app loads the same knowledge base for every visitor; the passages are encoded once."""
    root, out, _ = kb

    class Counting(HashEmbedder):
        calls = 0

        def encode(self, texts):
            Counting.calls += len(texts)
            return super().encode(texts)

    emb = Counting()
    emb.name = "counting-hash"                      # its own cache entries, independent of other tests
    first, second = (SessionContext(data_dir=str(root), runs_root=tmp_path) for _ in range(2))
    assert load_knowledge_base(first, out, emb, use_pinecone=False).ok
    encoded = Counting.calls
    assert load_knowledge_base(second, out, emb, use_pinecone=False).ok
    assert encoded > 0 and Counting.calls == encoded                 # nothing encoded again
    assert second.query_namespace == second.namespace != first.namespace
    assert second.vector_store is not first.vector_store              # each session has its own index
    assert second.vector_store.count(second.namespace) == first.vector_store.count(first.namespace)
