"""Inspect & Save screen: what the core build produced, and the data-quality checks on it."""

from __future__ import annotations

import streamlit as st

from app_support.session import get_context
from app_support.ui.components import chip, plain_pane, scope_chips
from nimbus.inspection import required_inspections
from nimbus.quality import run_quality_checks
from views.core_build import build_panel
from views.parser_lab import fidelity_pages


def render() -> None:
    ctx = get_context(st.session_state)
    st.title("Inspect & Save")
    st.markdown('<p class="nd-muted">Records are checked before anything is indexed. Every check lists the '
                "first records that fail, so a problem points to an ID.</p>", unsafe_allow_html=True)
    if not build_panel(ctx, "nd_build_inspect"):
        return
    run = ctx.core_run
    s = run.summary()
    m = st.columns(4)
    m[0].metric("Parents", s["parents"])
    m[1].metric("Children", s["children"])
    m[2].metric("Largest child", f"{s['max_child_tokens']} tokens")
    m[3].metric("Build time", f"{sum(s['timings_seconds'].values()):.1f} s")
    st.markdown("".join(chip(f"{k}: {v}") for k, v in s["children_by_type"].items()), unsafe_allow_html=True)

    st.subheader("Three required inspections")
    st.caption("Chosen by content: the first accepted child with an exclusion, a table-derived fact and a "
               "cross-page relationship.")
    picks = required_inspections(run.children, run.parents)
    for item in picks:
        c, p = item.child, item.parent
        with st.container(border=True):
            st.markdown(f"**{item.kind}** " + chip(c.chunk_id) + chip(f"{c.source_file} · p{c.page}–{c.page_end}")
                        + chip(f"parent {p.parent_id} · p{p.page}–{p.page_end}", "ok"), unsafe_allow_html=True)
            st.caption(item.why)
            cols = st.columns(2)
            with cols[0]:
                st.markdown("original_text")
                plain_pane(c.original_text, f"{item.kind} original text")
            with cols[1]:
                st.markdown("search_text")
                plain_pane(c.search_text, f"{item.kind} search text")
            st.markdown("Inherited metadata " + scope_chips(c.metadata) + chip(f"section: {c.section}"),
                        unsafe_allow_html=True)
    if len(picks) < 3:
        missing = {"Exclusion", "Table-derived fact", "Cross-page relationship"} - {i.kind for i in picks}
        st.warning("Not all three kinds were found among accepted children: " + ", ".join(sorted(missing)))

    st.subheader("Data-quality checks")
    checks = run_quality_checks(run)
    passed = sum(c.ok for c in checks)
    st.markdown(chip(f"{passed} / {len(checks)} passed", "ok" if passed == len(checks) else "bad"),
                unsafe_allow_html=True)
    for q in checks:
        icon = ":material/check_circle:" if q.ok else ":material/error:"
        with st.expander(f"{q.name}: {q.detail}", icon=icon, expanded=not q.ok):
            st.write("\n".join(f"- {f}" for f in q.failures) if q.failures else "No failures.")

    st.subheader("Parser fidelity")
    if st.button("Compare with reference_originals.json", key="nd_fidelity"):
        pages = fidelity_pages(ctx)
        if not pages:
            st.info("reference_originals.json not found; fidelity cannot be measured.")
        else:
            worst = min(pages, key=lambda p: p.similarity)
            lacking = [p for p in pages if p.missing_tokens]
            st.markdown(chip(f"{len(pages)} pages compared") + chip(f"lowest similarity {worst.similarity:.3f}")
                        + chip(f"{len(lacking)} pages missing protected tokens", "bad" if lacking else "ok"),
                        unsafe_allow_html=True)
            st.caption(f"Lowest: {worst.source_path} page {worst.page}. Running headers are excluded on both "
                       "sides; the reference is used for checking only, never as input.")

    st.subheader("Saved files")
    if ctx.core_out_dir:
        files = sorted(p for p in ctx.core_out_dir.iterdir() if p.is_file())
        st.code(f"{ctx.core_out_dir}\n" + "\n".join(f"  {f.name}" for f in files), language=None)
        st.caption("Saved in this session's workspace, never in the data folder. Forget keys deletes it.")
        dl = st.columns(min(4, max(1, len(files))))
        for k, f in enumerate(files):
            dl[k % len(dl)].download_button(f.name, f.read_bytes(), file_name=f.name, mime="application/json",
                                                key=f"nd_dl_{f.name}", icon=":material/download:", width="stretch")
