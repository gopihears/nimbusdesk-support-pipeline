"""Index Builder (steps 12-15): reload the saved children from disk, embed with MiniLM (384), upsert to
this session's namespace in batches of 100, and reconcile the count. Pinecone when a key is set;
an exact in-memory index otherwise (same filters, same retrieval code)."""

from __future__ import annotations

import json

import streamlit as st

from app_support.cloud import build_index, delete_namespace
from app_support.session import get_context
from app_support.ui.components import chip, note
from nimbus import config
from nimbus.indexing import vector_metadata
from views.cloud_ui import run_step, usage_panel
from views.core_build import build_panel, load_embedder

TARGETS = {"pinecone": "Pinecone (serverless)", "memory": "In-memory (this session, offline)"}


def render() -> None:
    ctx = get_context(st.session_state)
    st.title("Index Builder")
    st.markdown('<p class="nd-muted">The index is built from the saved children.json, not from memory, so what '
                "is searched is exactly what was inspected and saved. Only accepted documents have children; "
                "quarantined ones cannot reach the index.</p>", unsafe_allow_html=True)
    if not build_panel(ctx, "nd_build_index"):
        return
    run = ctx.core_run
    has_key = ctx.has_secret("pinecone")
    st.markdown(chip(f"index {config.PINECONE_INDEX_NAME}") + chip(f"{config.EMBEDDING_DIM} dims")
                + chip(config.PINECONE_METRIC) + chip(f"{config.PINECONE_CLOUD} {config.PINECONE_REGION}")
                + chip(f"namespace {ctx.namespace}", "ok"), unsafe_allow_html=True)
    options = list(TARGETS)
    default = 0 if has_key else 1
    target = st.radio("Where to build", options, index=default, horizontal=True, key="nd_index_target",
                      format_func=lambda t: TARGETS[t] + ("" if t != "pinecone" or has_key else " (needs a key)"))
    embedder = load_embedder()
    if "MiniLM" not in embedder.name or "tokenizer only" in embedder.name:
        note(f"Embedding model in use: {embedder.name}. On Colab this is the real MiniLM model; locally a stand-in "
             "may be used when torch is not installed. Retrieval code is identical either way.", "warn")
    est_children = len(run.children)
    run_step(f"Build the index ({TARGETS[target].split(' (')[0]})", "nd_index_build",
             f"{est_children} children → {-(-est_children // 100)} upsert batches of up to 100. A rebuild clears "
             "this session's namespace first, so runs never mix.",
             lambda progress: build_index(ctx, target, embedder, progress),
             "" if target == "memory" or has_key else "Needs a Pinecone key; choose the in-memory index instead.")

    report = ctx.index_report
    if report is None:
        return
    st.subheader("Reconciliation")
    cols = st.columns(5)
    cols[0].metric("Saved children", report.expected)
    cols[1].metric("Upserted", report.upserted)
    cols[2].metric("In namespace", report.count)
    cols[3].metric("Batches", report.batches)
    cols[4].metric("From held documents", report.held_hits)
    st.markdown(chip("✓ counts reconcile" if report.reconciled else "✕ not reconciled",
                     "ok" if report.reconciled else "bad")
                + chip(f"store: {report.store}") + chip(f"embed {report.seconds.get('embed', 0):.1f}s")
                + chip(f"upsert {report.seconds.get('upsert', 0):.1f}s"), unsafe_allow_html=True)
    for p in report.problems[:10]:
        note(p, "warn")
    parents, children = ctx.index_records
    if children:
        with st.expander("One vector's metadata (flat, null-free; what filters run against)"):
            meta = vector_metadata(children[0])
            meta["original_text"] = meta["original_text"][:200] + ("…" if len(meta["original_text"]) > 200 else "")
            st.code(json.dumps({"id": children[0].chunk_id, "values": f"[{config.EMBEDDING_DIM} floats]",
                                "metadata": meta}, indent=2, ensure_ascii=False), language="json")
    if report.store == "pinecone":
        run_step("Delete my namespace", "nd_index_delete", f"Removes every vector in {ctx.namespace}. Forget keys "
                 "on Session Setup also ends the session.", lambda progress: delete_namespace(ctx))
    with st.expander("Cloud usage this session"):
        usage_panel(ctx, ("pinecone", "index"))
