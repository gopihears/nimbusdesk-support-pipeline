"""Evaluation (plan 3.13, 6.6): run the 50 sample questions against this session's index, score them with
the rubric checks, show the release gates, failures with reasons, studies and downloads.
The answer key is opened only by nimbus.evaluation, after retrieval."""

from __future__ import annotations

from functools import partial

import streamlit as st

from app_support.cloud import run_evaluation, run_study
from app_support.session import get_context
from app_support.ui.components import chip, note
from nimbus.evaluation import by_tag, export_rows, gates, report_markdown, summary, to_csv, to_json
from views.cloud_ui import run_step
from views.core_build import load_embedder
from views.evidence import index_ready

STUDIES = {
    "unfiltered": ("Unfiltered vs filtered", "Counts passages similarity alone would show from another edition, "
                                             "plan, region or product (uses the baseline of the last run)."),
    "top_k": ("top_k sweep (3 / 5 / 10)", "Reruns all 50 questions three times."),
    "chunking": ("Chunking methods", "Re-cuts the saved parents with fixed, overlapping and recursive chunking, "
                                     "indexes each in memory and scores the same questions."),
    "parity": ("Live vs offline parity", "Compares Pinecone's top-k ids with an exact in-memory index built "
                                         "from the same saved children."),
}


def _gates(results, previous) -> None:
    rows = gates(results, previous)
    cols = st.columns(len(rows))
    for col, g in zip(cols, rows, strict=True):
        col.metric(g.name, g.actual, help=f"Target {g.target}")
        col.markdown(chip("✓ gate met" if g.ok else "✕ gate not met", "ok" if g.ok else "bad"),
                     unsafe_allow_html=True)


def _table(results, top_k: int) -> None:
    rows = export_rows(results, top_k)
    tags = sorted({t for r in results for t in r.tags})
    c = st.columns([1, 1, 2])
    show = c[0].radio("Show", ["All", "Failed", "Passed"], horizontal=True, key="nd_eval_show")
    tag = c[1].selectbox("Tag", ["All tags"] + tags, key="nd_eval_tag")
    brief_only = c[2].toggle("Brief acceptance cases only", key="nd_eval_brief")
    picked = [r for r in rows if (show == "All" or r["pass"] == (show == "Passed"))
              and (tag == "All tags" or tag in r["tags"]) and (not brief_only or r["brief_id"])]
    st.dataframe([{"Question": r["question_id"], "Brief": r["brief_id"] or "—", "Pass": "✓" if r["pass"] else "✕",
                   "Expected": r["expected_behavior"], "Returned": r["actual_status"],
                   "Evidence": {True: "✓", False: "✕", None: "—"}[r["evidence_hit"]],
                   "Quotes": {True: "✓", False: "✕", None: "—"}[r["quote_hit"]],
                   "In scope": "✓" if r["applicability_ok"] else "✕", "Why": r["explanation"],
                   "Sources": ", ".join(x.rsplit("/", 1)[-1] for x in r["retrieved_sources"]), "ms": r["ms"]}
                  for r in picked], hide_index=True, width="stretch",
                 column_config={"Why": st.column_config.TextColumn(width="large")})
    st.caption(f"{len(picked)} of {len(rows)} questions shown. ✓ / ✕ are also written out so status never "
               "relies on colour alone.")
    ids = [r["question_id"] for r in picked]
    if not ids:
        return
    qid = st.selectbox("Inspect one question", ids, key="nd_eval_pick")
    r = next(x for x in results if x.question_id == qid)
    with st.container(border=True):
        st.markdown(f"**{qid}** · {r.question}")
        st.markdown(chip(f"expected {r.expected_behavior}") + chip(f"returned {r.actual_status}",
                                                                   "ok" if r.behaviour_ok else "bad")
                    + "".join(chip(t) for t in r.tags), unsafe_allow_html=True)
        st.write(r.explanation)
        for n in r.notes:
            st.caption(n)
        st.markdown("**Filters sent (verbatim)**")
        st.json(r.filters, expanded=False)
        st.markdown("**Pages shown (children + expanded parents)**")
        st.write(", ".join(r.sources_pages) or "—")
        if r.baseline_out_of_scope is not None:
            st.caption(f"Without filters, {r.baseline_out_of_scope} of the top-{top_k} passages would have come from "
                       "another scope.")


def render() -> None:
    ctx = get_context(st.session_state)
    st.title("Evaluation")
    st.markdown('<p class="nd-muted">The 50 sample questions, each with its own context, are retrieved first; '
                "only then does the scorer open the answer key. A question passes when its behaviour, evidence "
                "pages, quotes, applicability and (for comparisons) separate groups all check out.</p>",
                unsafe_allow_html=True)
    if not index_ready(ctx):
        return
    embedder = load_embedder()
    store = ctx.index_report.store if ctx.index_report else "?"
    st.markdown(chip(f"store {store}") + chip(f"namespace {ctx.query_namespace}") + chip(f"embedder {embedder.name}"),
                unsafe_allow_html=True)
    c = st.columns([1, 1, 2], vertical_alignment="center")
    top_k = c[0].slider("top_k", 3, 10, 5, key="nd_eval_topk")
    baseline = c[1].toggle("Record unfiltered baseline", value=True, key="nd_eval_baseline")
    run_step("Run all 50 questions", "nd_eval_run", f"Retrieval on the {store} index, then scoring. Results, "
             "eval_report.md and the results table are saved with the run.",
             lambda progress: run_evaluation(ctx, embedder, top_k, baseline, progress))
    ev = ctx.evaluation
    if not ev:
        return
    results, info = ev["results"], ev["info"]
    s = summary(results)
    st.subheader("Release gates")
    _gates(results, ev.get("previous_recall"))
    st.caption(f"Run at {info['at']} · {info['store']} · {info['embedder']} · top_k {info['top_k']} · "
               f"{info['seconds']}s · p50 {s['p50_ms']} ms · p95 {s['p95_ms']} ms per question")
    if "hash" in info["embedder"] or "tokenizer" in info["embedder"]:
        note("This run used a stand-in embedder (torch is not installed here). On Colab the real MiniLM model is "
             "used; the release gates are tested with both.", "warn")
    cols = st.columns(5)
    cols[0].metric("Passed", f"{s['passed']}/{s['questions']}")
    cols[1].metric("Quote recall", f"{s['quote_recall']:.1%}")
    cols[2].metric("MRR", f"{s['mrr']:.3f}")
    cols[3].metric("Quarantine leakage", s["quarantine_leakage"])
    cols[4].metric("Behaviour", f"{s['behaviour_ok']}/{s['questions']}")

    st.subheader("Results")
    _table(results, info["top_k"])
    with st.expander("Metrics by tag"):
        st.dataframe(by_tag(results), hide_index=True, width="stretch")

    st.subheader("Studies")
    for name, (label, why) in STUDIES.items():
        reason = ""
        if name == "parity" and store != "pinecone":
            reason = "Needs a Pinecone index (build it on Index Builder with a key)."
        if name == "chunking" and ctx.core_run is None:
            reason = "Needs this session's own core build (it re-cuts the parents)."
        if name == "unfiltered" and not any(r.baseline_out_of_scope is not None for r in results):
            reason = "Turn on 'Record unfiltered baseline' and run again."
        run_step(label, f"nd_study_{name}", why, partial(run_study, ctx, embedder, name),
                 reason)
        rows = ev["studies"].get(name)
        if rows:
            st.dataframe(rows[:60], hide_index=True, width="stretch")
    if ev["studies"].get("chunking"):
        st.caption("The chunking study keeps parents, labels and filters fixed and changes only the children. The "
                   "chosen method also keeps table rows whole and repeats a split table's header, which these "
                   "recall numbers do not measure.")

    st.subheader("Downloads")
    d = st.columns(3)
    d[0].download_button("retrieval_results.csv", to_csv(results, info["top_k"]), "retrieval_results.csv",
                         "text/csv", key="nd_eval_csv")
    d[1].download_button("retrieval_results.json", to_json(results, info["top_k"], info),
                         "retrieval_results.json", "application/json", key="nd_eval_json")
    d[2].download_button("eval_report.md", report_markdown(results, info, ev["studies"], ev.get("previous_recall")),
                         "eval_report.md", "text/markdown", key="nd_eval_md")
