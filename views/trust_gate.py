"""Trust Gate screen: every verdict with its evidence, and why a phrase list is not enough."""

from __future__ import annotations

import time
from html import escape

import streamlit as st

from app_support.session import get_context
from app_support.ui.components import chip
from nimbus.models import Verdict
from views.core_build import build_panel

VERDICT_CHIP = {Verdict.ACCEPTED: ("accepted", "ok"), Verdict.QUARANTINED: ("quarantined", "bad"),
                Verdict.NEEDS_REVIEW: ("needs review", "warn")}


def render() -> None:
    ctx = get_context(st.session_state)
    st.title("Trust Gate")
    st.markdown('<p class="nd-muted">Each PDF is checked on local text before any cloud parser, model or index '
                "sees it. The decision uses the status label, what the document says about itself, draft "
                "versions and instruction-like text, never the file name.</p>", unsafe_allow_html=True)
    if not build_panel(ctx, "nd_build_trust"):
        return
    run = ctx.core_run
    s = run.summary()
    m = st.columns(4)
    m[0].metric("Documents", s["documents"])
    m[1].metric("Accepted", s["accepted"])
    m[2].metric("Quarantined", s["quarantined"])
    m[3].metric("Needs review", s["needs_review"])

    naive_flag = {a.source_path for a in run.assessments if a.naive_blocklist_hits}
    accepted = {a.source_path for a in run.assessments if a.verdict == Verdict.ACCEPTED}
    held = [a.source_path for a in run.assessments if a.source_path not in accepted]
    false_pos = sorted(accepted & naive_flag)
    missed = [path for path in held if path not in naive_flag]
    with st.container(border=True):
        st.markdown("**Why a phrase list alone is not a trust decision**")
        st.markdown(
            f"A plain blocklist of attack phrases would have rejected **{len(false_pos)}** approved document(s) "
            f"that only quote attacks to explain them, and missed **{len(missed)}** of the "
            f"{s['quarantined'] + s['needs_review']} held document(s), which contain no listed phrase.")
        for path in false_pos:
            st.caption(f"Wrongly flagged by phrases: {path}")
        for path in missed:
            st.caption(f"Missed by phrases: {path}")

    filt = st.segmented_control("Show", ["All", "Held", "Accepted"], default="Held", key="nd_trust_filter")
    rows = []
    for a in run.assessments:
        if filt == "Held" and a.verdict == Verdict.ACCEPTED or filt == "Accepted" and a.verdict != Verdict.ACCEPTED:
            continue
        rows.append({"Source": a.source_path, "Verdict": a.verdict.value, "Status label": a.approval_status or "—",
                     "Phrase list says": "reject" if a.naive_blocklist_hits else "accept",
                     "Main reason": a.reasons[0] if a.reasons else ""})
    st.dataframe(rows, hide_index=True, width="stretch")

    options = [a.source_path for a in run.assessments]
    default = next((i for i, a in enumerate(run.assessments) if a.verdict != Verdict.ACCEPTED), 0)
    pick = st.selectbox("Inspect a decision", options, index=default, key="nd_trust_pick")
    a = next(x for x in run.assessments if x.source_path == pick)
    text, kind = VERDICT_CHIP[a.verdict]
    st.markdown(chip(text, kind) + chip(f"Status: {a.approval_status or 'missing'}") +
                chip(f"SHA-256 {a.sha256[:12]}…"), unsafe_allow_html=True)
    st.markdown("\n".join(f"- {escape(r)}" for r in a.reasons))
    signals = [{"Signal": s.kind.replace("_", " "), "Effect": s.effect.replace("_", " "), "Page": s.page,
                "Evidence": s.quote, "Interpretation": s.note} for s in a.signals]
    if signals:
        st.dataframe(signals, hide_index=True, width="stretch")
    _override_form(ctx, a)
    if ctx.core_out_dir:
        st.caption(f"Saved with the run: {ctx.core_out_dir / 'quarantine.json'} and trust_report.json")


def _override_form(ctx, a) -> None:
    """A reviewer can confirm or override a verdict, with a required note. It applies on the next build and is
    saved to quarantine.json (reviewer_override) and decisions.jsonl, next to the signals the gate found."""
    current = ctx.trust_overrides.get(a.source_path)
    with st.expander("Reviewer decision", icon=":material/gavel:", expanded=current is not None):
        if current:
            st.markdown(chip(f"override pending: {current['verdict']}", "warn")
                        + f" <span class='nd-muted'>{escape(current['note'])}</span>", unsafe_allow_html=True)
        with st.form(f"nd_override_{a.sha256[:12]}", clear_on_submit=False, border=False):
            options = [v.value for v in Verdict]
            verdict = st.radio("Verdict", options, index=options.index((current or {}).get("verdict", a.verdict.value)),
                               horizontal=True, format_func=lambda v: v.replace("_", " "))
            reason = st.text_area("Note (required)", value=(current or {}).get("note", ""), max_chars=500,
                                  placeholder="Why this decision is right, citing the page and quote.")
            cols = st.columns([1, 1, 3])
            save = cols[0].form_submit_button("Save decision", type="primary")
            clear = cols[1].form_submit_button("Remove", disabled=current is None)
        if save:
            if len(reason.strip()) < 10:
                st.error("A note of at least 10 characters is required for every reviewer decision.")
            else:
                ctx.trust_overrides[a.source_path] = {"verdict": verdict, "note": reason.strip(),
                                                      "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
                st.success("Saved. Rebuild the core to apply it; the gate's own signals stay on record.")
        if clear and current:
            ctx.trust_overrides.pop(a.source_path, None)
            st.info("Decision removed. Rebuild the core to return to the gate's verdict.")
