"""Shared 'Build core' action: runs the local pipeline (no keys, no cloud) for this session."""

from __future__ import annotations

import streamlit as st

from app_support.cloud import pending_cloud_inputs, run_llm_enrichment
from app_support.ui.components import chip
from nimbus.embedding import Embedder, default_embedder
from nimbus.pipeline import run_core, save_run


@st.cache_resource(show_spinner="Loading the embedding model…")
def _load_embedder() -> Embedder:
    """Model weights are shared across sessions. No secrets involved, so a shared cache is safe."""
    return default_embedder()


def load_embedder() -> Embedder:
    """The shared embedder (same one the core build used), for screens that re-run a method."""
    return _load_embedder()


def build_panel(ctx, key: str) -> bool:
    """Show the build button and current state. Returns True when a run is available."""
    ready = ctx.corpus is not None and ctx.corpus.ok
    run = ctx.core_run
    cols = st.columns([1, 3], vertical_alignment="center")
    label = "Rebuild core" if run else "Build core"
    if cols[0].button(label, type="secondary" if run else "primary", disabled=not ready, key=key,
                      width="stretch", help="Parse, trust-check, clean, chunk and enrich locally. No keys needed."):
        embedder = _load_embedder()
        with st.status("Building the knowledge core…", expanded=True) as status:
            bar = st.progress(0.0)

            def progress(message: str, fraction: float) -> None:
                bar.progress(min(1.0, fraction), text=message)

            cloud_inputs = pending_cloud_inputs(ctx)
            run = run_core(ctx.data_dir, ctx.corpus, embedder, progress, overrides=ctx.trust_overrides,
                           **cloud_inputs)
            out = save_run(run, ctx.workspace / "outputs" / run.run_id)
            ctx.core_run, ctx.core_out_dir = run, out
            if ctx.llm_enrichment is not None and ctx.has_secret("llm"):
                run_llm_enrichment(ctx, limit=0)      # re-apply earlier LLM results from cache; no new calls
            s = run.summary()
            status.update(label=f"Built {s['parents']} parents and {s['children']} children from "
                                f"{s['accepted']} accepted PDFs", state="complete", expanded=False)
    if not ready:
        cols[1].caption("Check the data folder on Session Setup first.")
    elif run is None:
        cols[1].caption("Runs on this machine with pypdf; the trust gate runs before anything else.")
    else:
        s = run.summary()
        cols[1].markdown(chip(f"run {s['run_id']}") + chip(f"{s['accepted']} accepted", "ok")
                         + chip(f"{s['quarantined']} quarantined", "bad" if s["quarantined"] else "")
                         + chip(f"embedder: {run.embedder.rsplit('/', 1)[-1]}"),
                         unsafe_allow_html=True)
    return ctx.core_run is not None
