"""Chunking Lab (step 5): four methods on the same accepted passage, measured on the trade-offs the
brief cares about (table rows with their header, exclusions near their rule, size limit)."""

from __future__ import annotations

from html import escape

import streamlit as st

from app_support.session import get_context
from app_support.ui.components import chip, note, text_pane
from nimbus.inspection import compare_chunking, heading_pattern
from views.core_build import build_panel, load_embedder


def render() -> None:
    ctx = get_context(st.session_state)
    st.title("Chunking Lab")
    st.markdown('<p class="nd-muted">The same parent passage split four ways. Semantic chunking is the method '
                "used for every child record; the other three are shown so the choice is measured, not "
                "assumed.</p>", unsafe_allow_html=True)
    if not build_panel(ctx, "nd_build_chunking"):
        return
    run = ctx.core_run
    # Passages with a table or an exclusion first: they show the differences best.
    def interest(p) -> int:
        text = p.original_text
        return -(("P1 -" in text) * 2 + ("excluded" in text) + (p.page != p.page_end))

    parents = sorted((p for p in run.parents if p.section_number), key=interest)
    labels = {p.parent_id: f"{p.source_file} · {p.section} · p{p.page}–{p.page_end}" for p in parents}
    pid = st.selectbox("Passage (a section parent)", list(labels), format_func=lambda k: labels[k],
                       key="nd_chunk_parent")
    parent = next(p for p in parents if p.parent_id == pid)
    seg = parent.segments[0]
    layout = run.layout(parent.source_path)
    group = run.groups[run.parsed[parent.source_path].group_id]
    size = st.slider("Characters per chunk for the three character-based methods", 300, 1200, 600, 50,
                     key="nd_chunk_size")
    results = compare_chunking(layout, seg.start, seg.end, load_embedder(), heading_pattern(group.parsing),
                               size=size, overlap=size // 6)

    st.dataframe([{"Method": r.method, "Used for records": "✓ selected" if r.used else "",
                   "Chunks": r.count, "Avg tokens": r.avg_tokens, "Max tokens": r.max_tokens,
                   "Over 128": "✕ yes" if r.max_tokens > 128 else "✓ no",
                   "Mid-line cuts": r.mid_line_cuts, "Table rows without header": r.rows_without_header,
                   "Exclusions cut from rule": r.exclusions_separated, "Settings": r.settings}
                  for r in results], hide_index=True, width="stretch")
    st.caption("Mid-line cuts split a sentence or a table row. Token counts use the embedding model's "
               f"tokenizer ({run.embedder.rsplit('/', 1)[-1]}) on the cleaned search copy.")

    tabs = st.tabs([r.method for r in results])
    text = layout.text
    for tab, result in zip(tabs, results, strict=True):
        with tab:
            html = []
            for k, ((s, e), tokens) in enumerate(zip(result.spans, result.tokens, strict=True)):
                body = escape(text[s:e])
                html.append(f'<span class="c{k % 2}"><span class="cid">#{k + 1} · {tokens} tok</span>{body}</span>')
            text_pane("\n".join(html), f"{result.method} chunks")
    sem = results[-1]
    note(f"Selected: semantic, {sem.settings}. Settings are recorded in processing_manifest.json "
         f"(child_chunking). Overlap is 0 because overlap re-cuts table rows and exclusions, and the parent "
         f"record already supplies the surrounding context at answer time.")
    st.markdown(chip("table rows keep their header line", "ok") + chip("exclusion joins its rule", "ok")
                + chip("headings join the next unit", "ok"), unsafe_allow_html=True)
