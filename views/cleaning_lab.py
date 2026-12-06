"""Cleaning Lab (step 4): original_text stays verbatim; search_text is a conservative copy. Shows a
safe abbreviation expansion that leaves quoted text and commands alone, the protected-token check,
and the negation check on real children."""

from __future__ import annotations

from collections import Counter

import streamlit as st

from app_support.session import get_context
from app_support.ui.components import chip, note, plain_pane, text_pane
from nimbus.cleaning import ABBREVIATIONS
from nimbus.inspection import cleaning_example, diff_html, negation_children
from views.core_build import build_panel

DEMO = ("P2 tickets get a first response within 4 hrs; status checks repeat every 30 mins.\n"
        "Command: syncbridge status --error E03 --version v2.1 --wait 4hrs\n"
        "Agents must quote it exactly: \"retry after 2 hrs\" is NOT a promise of a fix.\n"
        "Organization ORG-000184 and job JOB-000907 CAN'T be merged. Credit: $12.00 at 99.95%.")


def render() -> None:
    ctx = get_context(st.session_state)
    st.title("Cleaning Lab")
    st.markdown('<p class="nd-muted">original_text is never edited. search_text, the copy that gets embedded, '
                "drops running headers and blank lines and expands a short list of safe abbreviations. Quoted "
                "text and command lines are left exactly as printed.</p>", unsafe_allow_html=True)

    st.subheader("Safe cleaning example")
    st.markdown("".join(chip(f"{k} → {v}") for k, v in ABBREVIATIONS.items()), unsafe_allow_html=True)
    sample = st.text_area("Try the cleaner on any text", DEMO, height=120, key="nd_clean_demo",
                          help="The approved PDFs print no abbreviations, so this editable sample shows the rule. "
                               "The same function builds every child's search_text.")
    ex = cleaning_example(sample)
    left, right = diff_html(ex.original, ex.search)
    cols = st.columns(2)
    with cols[0]:
        st.markdown("**original_text**")
        text_pane(left, "Original text")
    with cols[1]:
        st.markdown("**search_text**")
        text_pane(right, "Search text")
    changes = ", ".join(f"{k} ×{v}" for k, v in ex.applied.items()) or "no changes"
    st.markdown(chip(f"applied: {changes}") + chip(
        "✓ protected tokens identical, same order" if not ex.problems else "✕ " + "; ".join(ex.problems),
        "ok" if not ex.problems else "bad"), unsafe_allow_html=True)
    st.dataframe([{"Protected token": t, "In search_text": "✓" if t in ex.tokens_after else "✕"}
                  for t in dict.fromkeys(ex.tokens_before)], hide_index=True, width="stretch")
    note("The command line and the quoted sentence keep '4hrs' and '2 hrs': a command or a quotation is "
         "evidence of exact wording, so it is never normalised.")

    st.subheader("On the corpus")
    if not build_panel(ctx, "nd_build_cleaning"):
        return
    run = ctx.core_run
    issues = sum(len(v) for v in run.fidelity_issues.values())
    st.markdown(chip(f"{len(run.children)} children cleaned") + chip(
        f"{issues} protected-token problems", "bad" if issues else "ok"), unsafe_allow_html=True)
    if issues:
        for cid, problems in list(run.fidelity_issues.items())[:10]:
            st.error(f"{cid}: {'; '.join(problems)}")

    st.markdown("**Negation check** (NOT and CAN'T must survive exactly)")
    rows = negation_children(run.children)
    st.dataframe([{**r, "Result": "✓ kept" if r["in search"] == r["in original"] else "✕ changed"} for r in rows],
                 hide_index=True, width="stretch")

    st.markdown("**Compare one child**")
    ids = [c.chunk_id for c in run.children]
    default = ids.index(rows[0]["chunk_id"]) if rows else 0
    cid = st.selectbox("Child", ids, index=default, key="nd_clean_child")
    child = next(c for c in run.children if c.chunk_id == cid)
    cols = st.columns(2)
    with cols[0]:
        st.markdown("**original_text** (verbatim slice of the PDF text)")
        plain_pane(child.original_text, "Child original text")
    with cols[1]:
        st.markdown("**search_text** (headers and blank lines removed)")
        plain_pane(child.search_text, "Child search text")
    removed = Counter(line for line in child.original_text.split("\n") if line.strip()
                      and line not in child.search_text)
    if removed:
        st.caption("Lines dropped from search_text: " + " · ".join(list(removed)[:6]))
