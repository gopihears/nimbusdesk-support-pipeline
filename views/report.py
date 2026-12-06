"""Run Report (plan 7.2, 11, 12): the rubric audit, the definition-of-done checklist computed from what
this session actually ran, the processing manifest and every saved file. A cloud step that did not run is
labelled "not run", never shown as done. Content comes from app_support.run_report (shared with the
offline baseline script and the submission notebook)."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from app_support.run_report import (
    FILES,
    MARK,
    done_checklist,
    rubric,
    run_report_markdown,
    save_run_report,
    scan_for_keys,
)
from app_support.session import get_context
from app_support.ui.components import chip, empty_state
from nimbus.pipeline import processing_manifest

__all__ = ["done_checklist", "render", "rubric", "scan_for_keys"]


def render() -> None:
    ctx = get_context(st.session_state)
    st.title("Run Report")
    st.markdown('<p class="nd-muted">What this session proved, where, and what it saved. Each line is computed '
                "from the run itself; a step that did not run says so.</p>", unsafe_allow_html=True)
    if ctx.core_run is None:
        empty_state("No run yet", "The report fills in as stages run.", "Build the core on the Trust Gate screen.")
        return
    st.subheader("Rubric audit")
    rows = rubric(ctx)
    st.dataframe([{**r, "Status": f"{MARK[r['Status']]} {r['Status']}"} for r in rows], hide_index=True,
                 width="stretch", column_config={"Evidence": st.column_config.TextColumn(width="large")})
    st.caption("✓ proven this session · ◐ partly shown (usually a cloud step that needs a key) · ○ not run")

    st.subheader("Definition of done")
    for label, ok in done_checklist(ctx):
        kind, sym = ("ok", "✓") if ok else (("bad", "✕") if ok is False else ("", "○ not run"))
        st.markdown(chip(sym, kind) + f" {label}", unsafe_allow_html=True)

    folder = Path(ctx.core_out_dir) if ctx.core_out_dir else None
    st.subheader("Saved files")
    if folder is None or not folder.is_dir():
        st.caption("Nothing saved yet: Inspect & Save writes the run folder.")
        st.download_button("run_report.md", run_report_markdown(ctx), "run_report.md", "text/markdown",
                           key="nd_rep_md_unsaved")
    else:
        save_run_report(ctx)   # refreshed on every visit, so it always matches what is shown here
        leaks = scan_for_keys(ctx, folder)
        st.markdown(chip("✓ no session key or provider-format key in any saved file", "ok") if not leaks
                    else chip("✕ key found in: " + ", ".join(leaks), "bad"), unsafe_allow_html=True)
        st.caption(f"Run folder: {folder}")
        cols = st.columns(3)
        present = [f for f in FILES if (folder / f).is_file()]
        for i, name in enumerate(present):
            data = (folder / name).read_bytes()
            cols[i % 3].download_button(f"{name} · {len(data) / 1024:,.0f} KB", data, name, key=f"nd_rep_{name}",
                                        width="stretch")
    with st.expander("Processing manifest (rules only: no keys, no absolute paths)"):
        st.code(json.dumps(processing_manifest(ctx.core_run), indent=2, ensure_ascii=False), language="json")
