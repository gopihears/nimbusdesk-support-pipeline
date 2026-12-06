"""Shared UI for cloud steps: a run button with an estimate, live progress and a redacted result,
plus the session cost meter."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from app_support.cloud import StepResult, meter
from app_support.ui.components import chip

SERVICE_LABELS = {"llamaparse": "LlamaParse", "llamaextract": "LlamaExtract", "llm": "LLM enrichment",
                  "pinecone": "Pinecone"}


def run_step(label: str, key: str, estimate: str, action: Callable[[Callable[[str, float], None]], StepResult],
             disabled_reason: str = "") -> None:
    """A button that runs a cloud action with a progress bar; the last result stays shown under it."""
    cols = st.columns([1, 3], vertical_alignment="center")
    clicked = cols[0].button(label, key=key, disabled=bool(disabled_reason), width="stretch")
    cols[1].caption(disabled_reason or estimate)
    if not clicked:
        last = st.session_state.get(f"{key}_result")
        if last:
            _show(last)
        return None
    with st.status(f"{label}…", expanded=True) as status:
        bar = st.progress(0.0)
        def report(message: str, fraction: float) -> None:
            bar.progress(min(1.0, max(0.0, fraction)), text=message)

        result = action(report)
        status.update(label=result.message, state="complete" if result.ok else "error", expanded=False)
    st.session_state[f"{key}_result"] = result
    st.rerun()       # redraw the page so tables above the button show the new results; the result stays shown


def _show(result: StepResult) -> None:
    (st.success if result.ok else st.warning)(result.message)
    if result.errors:
        with st.expander(f"Details ({len(result.errors)})"):
            st.dataframe([{"Item": k, "Reason": v} for k, v in result.errors.items()], hide_index=True,
                         width="stretch")


def usage_panel(ctx, services: tuple[str, ...] | None = None) -> None:
    """The session's spend so far: calls, cache hits, failures, credits and tokens per service."""
    summary = meter(ctx).summary()
    rows = [{"Service": SERVICE_LABELS.get(name, name), "Calls": s["calls"], "From cache": s["cached"],
             "Failed": s["failed"], "Items": s["items"], "Credits": s["credits"],
             "Tokens in/out": f"{s['tokens_in']:,} / {s['tokens_out']:,}", "Seconds": s["seconds"]}
            for name, s in summary.items() if services is None or name in services]
    if not rows:
        st.markdown(chip("No cloud calls yet in this session"), unsafe_allow_html=True)
        return
    st.dataframe(rows, hide_index=True, width="stretch")
    m = meter(ctx)
    if m.rate_limit_waits or m.fallbacks:
        st.caption(f"Rate-limit waits: {m.rate_limit_waits} · Children kept extractive: {m.fallbacks}")
