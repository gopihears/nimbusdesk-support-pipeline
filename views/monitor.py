"""Run Monitor (plan 3.12): where time went, what external calls cost, how retrieval is behaving, data
quality, the redacted log tail and run-over-run comparison. All in-process: nothing is sent anywhere."""

from __future__ import annotations

from collections import Counter

import streamlit as st

from app_support.cloud import meter
from app_support.redaction import recent_logs
from app_support.session import get_context
from app_support.ui.components import chip, empty_state
from nimbus.evaluation import _pct
from nimbus.quality import run_quality_checks
from views.cloud_ui import usage_panel

STAGE_LABELS = {"parse_and_trust": "Parse + trust gate", "records": "Parents + children", "embed": "Embedding",
                "upsert": "Upsert", "evaluation": "Evaluation"}


def _timeline(ctx) -> list[dict]:
    rows = []
    if ctx.core_run is not None:
        rows += [{"Stage": STAGE_LABELS.get(k, k), "Seconds": round(v, 2)} for k, v in ctx.core_run.timings.items()]
    if ctx.index_report is not None:
        rows += [{"Stage": STAGE_LABELS.get(k, k), "Seconds": round(v, 2)} for k, v in ctx.index_report.seconds.items()]
    if ctx.evaluation:
        rows.append({"Stage": "Evaluation", "Seconds": ctx.evaluation["info"]["seconds"]})
    return rows


def render() -> None:
    ctx = get_context(st.session_state)
    st.title("Run Monitor")
    st.markdown('<p class="nd-muted">Traces, metrics and logs stay in this session. Logs pass a redaction filter '
                "before they are kept, so a key-shaped string never appears here.</p>", unsafe_allow_html=True)
    if ctx.core_run is None:
        empty_state("Nothing has run yet", "Timings, calls and quality appear once the core is built.",
                    "Build the core on the Trust Gate screen.")
        return

    st.subheader("Stage timeline")
    rows = _timeline(ctx)
    if rows:
        st.bar_chart(rows, x="Stage", y="Seconds", horizontal=True, height=60 + 32 * len(rows), color="#00a862")
        st.dataframe(rows, hide_index=True, width="stretch")

    st.subheader("External calls and cost")
    usage_panel(ctx)
    calls = meter(ctx).calls
    if calls:
        with st.expander(f"Every call ({len(calls)})"):
            st.dataframe([{"Service": c.service, "OK": "✓" if c.ok else "✕", "Seconds": round(c.seconds, 2),
                           "Items": c.items, "Cached": "yes" if c.cached else "", "Tokens in/out":
                           f"{c.tokens_in}/{c.tokens_out}", "Note": c.note} for c in calls],
                         hide_index=True, width="stretch")

    st.subheader("Retrieval")
    log = ctx.retrieval_log
    ev = ctx.evaluation
    ms = [x["ms"] for x in log] + ([r.ms for r in ev["results"]] if ev else [])
    statuses = Counter([x["status"] for x in log] + ([r.actual_status for r in ev["results"]] if ev else []))
    c = st.columns(4)
    c[0].metric("Queries", len(ms))
    c[1].metric("p50 latency", f"{_pct(ms, 50)} ms" if ms else "—")
    c[2].metric("p95 latency", f"{_pct(ms, 95)} ms" if ms else "—", help="Target < 1,500 ms")
    c[3].metric("Vectors in namespace", ctx.index_report.count if ctx.index_report else "—")
    if statuses:
        st.markdown("**Result-status mix** " + "".join(chip(f"{k.replace('_', ' ')}: {v}")
                                                        for k, v in statuses.most_common()), unsafe_allow_html=True)
    if log:
        with st.expander(f"Recent Evidence Console queries ({len(log)})"):
            st.dataframe([{"Question": x["question"], "Status": x["status"], "Passages": x["hits"], "ms": x["ms"]}
                          for x in reversed(log)], hide_index=True, width="stretch")

    st.subheader("Data quality")
    checks = run_quality_checks(ctx.core_run)
    st.dataframe([{"Check": q.name, "Result": "✓ pass" if q.ok else "✕ fail", "Detail": q.detail}
                  for q in checks], hide_index=True, width="stretch")

    if ctx.eval_history:
        st.subheader("Run-over-run")
        st.dataframe([{"At": h["at"], "Store": h["store"], "Embedder": h["embedder"], "top_k": h["top_k"],
                       "Passed": f"{h['passed']}/{h['questions']}", "Recall": h["evidence_recall"],
                       "Applicability": h["applicability_precision"], "Behaviour": h["behaviour_ok"],
                       "Gates": "✓ met" if h["accepted"] else "✕ not met"} for h in reversed(ctx.eval_history)],
                     hide_index=True, width="stretch")

    st.subheader("Log tail")
    level = st.radio("Level", ["All", "WARNING+"], horizontal=True, key="nd_mon_level")
    lines = [x for x in recent_logs() if level == "All" or x.get("level") in ("warning", "error", "critical")]
    if lines:
        st.dataframe([{k: x.get(k, "") for k in ("at", "level", "logger", "event")} for x in reversed(lines)][:200],
                     hide_index=True, width="stretch")
    else:
        st.caption("No log lines yet at this level.")
