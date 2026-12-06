"""Hierarchy (steps 6-9): section parents that span pages, children with their own page ranges, and
the continuation map. The parent text is drawn with each child's exact span and the page breaks."""

from __future__ import annotations

from html import escape

import streamlit as st

from app_support.session import get_context
from app_support.ui.components import chip, note, scope_chips, text_pane
from nimbus.inspection import parent_pieces
from views.core_build import build_panel


def render() -> None:
    ctx = get_context(st.session_state)
    st.title("Hierarchy")
    st.markdown('<p class="nd-muted">Parents are numbered sections (memos: the whole document). A section that '
                "runs onto the next page, or resumes later under a 'continued' heading, stays one parent. Each "
                "child's page range comes from its own text, never from its parent.</p>", unsafe_allow_html=True)
    if not build_panel(ctx, "nd_build_hierarchy"):
        return
    run = ctx.core_run

    cross = [p for p in run.parents if p.page != p.page_end or len(p.segments) > 1]
    by_parent = {p.parent_id: p for p in run.parents}
    own_range = sum(1 for c in run.children
                    if (c.page, c.page_end) != (by_parent[c.parent_id].page, by_parent[c.parent_id].page_end))
    m = st.columns(4)
    m[0].metric("Parents", len(run.parents))
    m[1].metric("Children", len(run.children))
    m[2].metric("Cross-page parents", len(cross))
    m[3].metric("Children narrower than parent", own_range,
                help="Children whose page range is smaller than their parent's: proof that ranges are not inherited.")

    with st.expander("Continuation map (every parent that crosses a page or resumes later)",
                     icon=":material/link:"):
        st.dataframe([{"Source": p.source_path, "Parent": p.parent_id, "Section": p.section,
                       "Pages": f"{p.page}–{p.page_end}",
                       "Segments": " + ".join(f"p{s.page}–{s.page_end}" for s in p.segments)} for p in cross],
                     hide_index=True, width="stretch")

    docs = sorted({p.source_path for p in run.parents})
    default = next((i for i, d in enumerate(docs) if d.startswith("support_guides/")), 0)
    path = st.selectbox("Document", docs, index=default, key="nd_hier_doc")
    parents = [p for p in run.parents if p.source_path == path]
    st.markdown(scope_chips(parents[0].metadata), unsafe_allow_html=True)

    left, right = st.columns([2, 3])
    with left:
        st.markdown("**Parents › children**")
        rows = []
        for p in parents:
            badge = "↔ cross-page" if p.page != p.page_end else ""
            badge = "⤴ resumed" if len(p.segments) > 1 else badge
            rows.append({"Parent": p.parent_id.rsplit("-", 1)[-1], "Section": p.section,
                         "Pages": f"{p.page}–{p.page_end}", "Children": len(p.child_ids), "": badge})
        st.dataframe(rows, hide_index=True, width="stretch")
        default_parent = next((i for i, p in enumerate(parents) if len(p.segments) > 1 or p.page != p.page_end), 0)
        pid = st.selectbox("Open parent", [p.parent_id for p in parents], index=default_parent,
                           format_func=lambda x: next(p.section for p in parents if p.parent_id == x),
                           key="nd_hier_parent")
    parent = next(p for p in parents if p.parent_id == pid)
    children = [c for c in run.children if c.parent_id == pid]
    with right:
        st.markdown(f"**{escape(parent.section)}** " + chip(f"{parent.parent_id}")
                    + chip(f"pages {parent.page}–{parent.page_end}", "ok" if parent.page != parent.page_end else "")
                    + chip(f"{len(parent.segments)} segment(s)"), unsafe_allow_html=True)
        colour = {c.chunk_id: k % 2 for k, c in enumerate(children)}
        html, seen = [], set()
        for text, tag in parent_pieces(parent, run.children, run.layout(parent.source_path)):
            if tag.startswith("page:"):
                html.append(f'<span class="pg">── page {tag[5:]} ──</span>')
            elif tag.startswith("segment:"):
                html.append(f'<span class="seg">── resumes later on page {tag[8:]} (same parent) ──</span>')
            elif tag == "header":
                html.append(f'<span class="hdr">{escape(text)}</span>')
            elif tag:
                label = "" if tag in seen else f'<span class="cid">{escape(tag.rsplit("-", 1)[-1])}</span>'
                seen.add(tag)
                html.append(f'<span class="c{colour.get(tag, 0)}">{label}{escape(text)}</span>')
            else:
                html.append(escape(text))
        text_pane("".join(html), "Parent text with child spans")
        st.markdown('<span class="nd-legend">Shaded spans are children (alternating colours, label = child '
                    "number). Striped lines are running headers: kept in the parent's original text, removed from "
                    "search_text, never a duplicate passage.</span>", unsafe_allow_html=True)

    st.dataframe([{"Child": c.chunk_id, "Pages": f"{c.page}–{c.page_end}",
                   "Same as parent": ("yes" if (c.page, c.page_end) == (parent.page, parent.page_end)
                                      else "no, own range"),
                   "Tokens": c.token_count, "Starts with": " ".join(c.search_text.split()[:12]) + "…"}
                  for c in children], hide_index=True, width="stretch")
    note("A child carries its parent's section label as context. The label does not prove that every clause of "
         "the section is inside this child: the evidence is the child's own original_text, and the parent is "
         "fetched for full context at answer time.")
