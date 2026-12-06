"""Parser Lab (step 3): pypdf, LlamaParse and the reference side by side, with the checks the brief
names (row associations, negation, headings, page boundaries, exact identifiers) and a parser
decision per group that is backed by measurements."""

from __future__ import annotations

from collections import defaultdict
from functools import partial
from pathlib import Path

import streamlit as st

from app_support.cloud import accepted_sources, parse_estimate, run_llamaparse
from app_support.session import get_context
from app_support.ui.components import chip, note, plain_pane, text_pane
from nimbus.fidelity import _body_pages, compare, load_reference
from nimbus.inspection import body_text, column_marks, diff_html, probe_tokens, table_row_integrity
from views.cloud_ui import run_step, usage_panel
from views.core_build import build_panel


def fidelity_pages(ctx) -> list:
    """Per-page comparison with the reference, computed once per core run."""
    run = ctx.core_run
    cached = st.session_state.get("_nd_fidelity")
    if cached and cached[0] == run.run_id:
        return cached[1]
    pages = compare(run.parsed, load_reference(Path(ctx.data_dir)))
    st.session_state["_nd_fidelity"] = (run.run_id, pages)
    return pages


def llamaparse_pages(ctx, source_path: str) -> list[str] | None:
    """LlamaParse output for a document if this session produced it (cloud adapters, M3)."""
    cache = getattr(ctx, "llamaparse_pages", None) or {}
    return cache.get(source_path)


def llamaparse_fidelity(ctx) -> list:
    """The same per-page comparison, for the documents LlamaParse has parsed in this session."""
    run = ctx.core_run
    docs = {path: run.parsed[path].model_copy(update={"pages": pages, "parser": "llamaparse"})
            for path, pages in ctx.llamaparse_pages.items() if path in run.parsed}
    return compare(docs, load_reference(Path(ctx.data_dir))) if docs else []


def _stats(measured: list) -> tuple[float, float, int]:
    low = min(m.similarity for m in measured)
    mean = sum(m.similarity for m in measured) / len(measured)
    return mean, low, sum(len(m.missing_tokens) for m in measured)


def render() -> None:
    ctx = get_context(st.session_state)
    st.title("Parser Lab")
    st.markdown('<p class="nd-muted">Compare parser output with the reference text page by page. The reference '
                "is used to check parsers, never as an input. A model-based parser is not assumed to be better: "
                "each group gets the parser its measurements support.</p>", unsafe_allow_html=True)
    if not build_panel(ctx, "nd_build_parser"):
        return
    run = ctx.core_run
    reference = load_reference(Path(ctx.data_dir))
    if not reference:
        st.info("reference_originals.json was not found in the data folder, so fidelity cannot be measured.")

    accepted = [a.source_path for a in run.accepted]
    default = next((i for i, p in enumerate(accepted) if "sla-apac-2026" in p),
                   next((i for i, p in enumerate(accepted) if p.startswith("service_agreements/")), 0))
    path = st.selectbox("Document (a table-bearing SLA is the most telling)", accepted, index=default,
                        key="nd_parser_doc")
    doc = run.parsed[path]
    ref_pages = reference.get(path, [])
    number = st.radio("Page", list(range(1, len(doc.pages) + 1)), horizontal=True, key="nd_parser_page",
                      format_func=lambda n: f"p{n}")

    got_body, ref_body = _body_pages(doc.pages), _body_pages(ref_pages) if ref_pages else []
    left = got_body[number - 1]
    right = ref_body[number - 1] if number <= len(ref_body) else ""
    cols = st.columns(3)
    with cols[0]:
        st.markdown("**pypdf** " + chip("local, no key", "ok"), unsafe_allow_html=True)
        if right:
            text_pane(diff_html(left, right)[0], "pypdf page text")
        else:
            plain_pane(left, "pypdf page text")
    with cols[1]:
        llama = llamaparse_pages(ctx, path)
        if llama:
            st.markdown("**LlamaParse** " + chip("cloud", ""), unsafe_allow_html=True)
            plain_pane(llama[number - 1] if number <= len(llama) else "", "LlamaParse page text")
        else:
            st.markdown("**LlamaParse** " + chip("not run", "warn"), unsafe_allow_html=True)
            reason = ("Add a LlamaCloud key on Session Setup to run it for this document."
                      if not ctx.has_secret("llama_cloud") else "Not run for this document yet.")
            st.markdown(f'<div class="nd-empty"><p>{reason}</p><p class="nd-muted">Marked as not run rather '
                        "than hidden, so the comparison stays honest about what was measured.</p></div>",
                        unsafe_allow_html=True)
            sources = [s for s in accepted_sources(ctx) if s[0] == path]
            est = parse_estimate(ctx, sources)
            run_step("Run LlamaParse", "nd_lp_one", f"About {est['credits']} credits for {est['pages']} pages "
                     "(cached afterwards). Only this accepted document is sent.",
                     lambda progress: run_llamaparse(ctx, sources, progress),
                     "" if ctx.has_secret("llama_cloud") else "Needs a LlamaCloud key.")
    with cols[2]:
        st.markdown("**Reference** " + chip("check only", ""), unsafe_allow_html=True)
        if right:
            text_pane(diff_html(left, right)[1], "Reference page text")
        else:
            plain_pane("No reference text for this page.", "Reference page text")
    st.markdown('<span class="nd-legend">Running headers are removed on both sides (they differ by design). '
                "Struck-through text is only in pypdf output; underlined text is only in the reference.</span>",
                unsafe_allow_html=True)

    st.subheader("Fidelity probes")
    probes = probe_tokens(body_text(doc.pages), body_text(ref_pages)) if ref_pages else []
    shown = [p for p in probes if p.present]
    absent = [p.token for p in probes if not p.present]
    st.dataframe([{"Token": p.token, "Reference": p.reference, "pypdf": p.parsed,
                   "Result": "✓ identical count" if p.ok else "✕ differs"} for p in shown],
                 hide_index=True, width="stretch")
    if absent:
        st.caption("Brief probes not printed in this document: " + ", ".join(absent))

    rows = table_row_integrity(doc)
    if rows:
        st.markdown("**Table rows** (priority, target and coverage must stay on one extracted line)")
        st.dataframe([{"Page": r.page, "Row": r.row, "One line": "✓ yes" if r.one_line else "✕ split"}
                      for r in rows], hide_index=True, width="stretch")
        ref_marked, got_marked = column_marks(body_text(doc.pages), body_text(ref_pages)) if ref_pages else (0, 0)
        if ref_marked and not got_marked:
            note("Observed difference: the reference separates cells with ' | ', pypdf joins them with spaces. "
                 "Each row still holds priority, target and coverage in order on one line, so a child keeps the "
                 "whole row; only the visible cell boundary is lost. The chunker treats the block as a table and "
                 "repeats its header line when a table is split.", "warn")

    st.subheader("Parser per group")
    st.caption("The choice applies on the next core build. LlamaParse text is used only for accepted documents "
               "it has parsed with the same page count; everything else stays on pypdf.")
    by_group: dict[str, list] = defaultdict(list)
    for p in fidelity_pages(ctx):
        by_group[run.parsed[p.source_path].group_id].append(p)
    llama_by_group: dict[str, list] = defaultdict(list)
    for p in llamaparse_fidelity(ctx):
        llama_by_group[run.parsed[p.source_path].group_id].append(p)
    for gid, group in run.groups.items():
        measured = by_group.get(gid, [])
        if not measured:
            continue
        mean, low, missing = _stats(measured)
        current = ctx.parser_choice.get(gid, "pypdf")
        with st.container(border=True):
            st.markdown(f"**{group.folder}/** " + chip(f"manifest suggests: {group.parser}")
                        + chip(f"batch parser: {current}", "ok") + chip(f"{len(measured)} pages")
                        + chip(f"pypdf mean {mean:.3f}") + chip(f"lowest {low:.3f}")
                        + chip(f"{missing} protected tokens missing", "bad" if missing else "ok"),
                        unsafe_allow_html=True)
            lp = llama_by_group.get(gid, [])
            if lp:
                lmean, llow, lmissing = _stats(lp)
                st.markdown(chip(f"LlamaParse on {len({p.source_path for p in lp})} docs") + chip(f"mean {lmean:.3f}")
                            + chip(f"lowest {llow:.3f}")
                            + chip(f"{lmissing} protected tokens missing", "bad" if lmissing else "ok"),
                            unsafe_allow_html=True)
                better = lmissing < missing or (lmissing == missing and lmean > mean + 0.005)
                note("LlamaParse measures better here; worth choosing for this group." if better else
                     "LlamaParse does not measure better than pypdf here, so pypdf stays the sensible choice.",
                     "" if better else "warn")
            elif missing == 0 and low >= 0.97:
                note("pypdf keeps every protected token and table row on one line here, and it runs locally "
                     "before any cloud call. LlamaParse stays available for comparison; switching is only "
                     "worth its cost if it measures better on these probes.")
            else:
                note("pypdf loses protected tokens or similarity on some pages; compare LlamaParse on the "
                     "pages listed above before choosing the batch parser.", "warn")
            parsed_here = [s for s in accepted_sources(ctx, {gid}) if s[0] in ctx.llamaparse_pages]
            options = ["pypdf", "llamaparse"]
            choice = st.radio("Batch parser for this group", options, index=options.index(current), horizontal=True,
                              key=f"nd_parser_choice_{gid}",
                              help="LlamaParse is only selectable after it has parsed documents in this group.",
                              disabled=not parsed_here and current == "pypdf")
            if choice != current:
                ctx.parser_choice[gid] = choice
                st.toast(f"{group.folder}: {choice} will be used on the next core build.")
            group_sources = accepted_sources(ctx, {gid})
            todo = [s for s in group_sources if s[0] not in ctx.llamaparse_pages]
            if todo:
                est = parse_estimate(ctx, todo)
                run_step(f"Parse the rest of {group.folder}/ with LlamaParse", f"nd_lp_group_{gid}",
                         f"{est['documents']} accepted documents, {est['pages']} pages, about {est['credits']} "
                         "credits. Quarantined documents are never sent.",
                         partial(run_llamaparse, ctx, todo),
                         "" if ctx.has_secret("llama_cloud") else "Needs a LlamaCloud key.")

    with st.expander("Cloud usage this session"):
        usage_panel(ctx, ("llamaparse",))
