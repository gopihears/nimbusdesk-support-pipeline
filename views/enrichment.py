"""Enrichment (step 10): a visible Pydantic schema, validated search aids per child, and a grounding
check. Extractive mode needs no key; LLM mode (OpenRouter via LangChain) is a cloud step."""

from __future__ import annotations

import json
from html import escape

import streamlit as st

from app_support.cloud import run_llm_enrichment
from app_support.session import get_context
from app_support.ui.components import chip, note, plain_pane
from nimbus.adapters.llm import BATCH_SIZE, SYSTEM_PROMPT, EnrichmentBatch, estimate
from nimbus.inspection import grounding_problems
from nimbus.models import ChildEnrichment
from views.cloud_ui import run_step, usage_panel
from views.core_build import build_panel

SAMPLE = 16


def render() -> None:
    ctx = get_context(st.session_state)
    st.title("Enrichment")
    st.markdown('<p class="nd-muted">Title, summary, keywords and questions help search find a passage. They are '
                "kept apart from original_text and are never quoted as policy evidence.</p>",
                unsafe_allow_html=True)
    if not build_panel(ctx, "nd_build_enrichment"):
        return
    run = ctx.core_run
    modes = {c.enrichment.mode for c in run.children}
    problems = {c.chunk_id: grounding_problems(c) for c in run.children}
    failing = [cid for cid, p in problems.items() if p]
    llm_ready = ctx.has_secret("llm")
    st.markdown(chip("mode: " + ", ".join(sorted(modes)))
                + chip(f"{len(run.children) - len(failing)} / {len(run.children)} grounded",
                       "ok" if not failing else "bad")
                + chip("LLM mode: " + ("available (cloud step)" if llm_ready else "not run, no LLM key"),
                       "" if llm_ready else "warn"), unsafe_allow_html=True)

    with st.expander("Schema every result is validated against", icon=":material/data_object:"):
        schema = ChildEnrichment.model_json_schema()
        st.code(json.dumps(schema, indent=2), language="json")
        st.caption("extra='forbid': an LLM answer with unexpected fields is rejected, not silently trimmed.")

    note("Extractive summaries are verbatim sentences from the passage, so they cannot add entitlements or drop "
         "exclusions. LLM summaries get the same check: every number, amount, version and ID must appear in the "
         "passage, or the child falls back to the extractive result and is flagged.")
    if failing:
        st.error(f"{len(failing)} children failed the grounding check: " + ", ".join(failing[:10]))

    st.subheader("LLM enrichment")
    llm_count = sum(c.enrichment.mode == "llm" for c in run.children)
    st.markdown(chip(f"model: {ctx.llm_model}") + chip(f"{llm_count} / {len(run.children)} children LLM-enriched",
                                                       "ok" if llm_count else ""), unsafe_allow_html=True)
    no_key = "" if llm_ready else "Needs an OpenRouter (LLM) key; extractive enrichment is used meanwhile."
    pending = [c for c in run.children if c.enrichment.mode != "llm"]
    sample = estimate(pending[:SAMPLE])
    run_step(f"Try on {min(SAMPLE, len(pending))} children", "nd_llm_sample",
             f"{sample['calls']} calls of up to {BATCH_SIZE} children, about {sample['input_tokens']:,} input tokens. "
             "A quick look before the full run.",
             lambda progress: run_llm_enrichment(ctx, limit=SAMPLE, progress=progress), no_key)
    full = estimate(pending)
    run_step(f"Enrich all {len(pending)} remaining children", "nd_llm_all",
             f"{full['calls']} calls, about {full['input_tokens']:,} input tokens, roughly "
             f"{full['minutes_at_free_tier']} minutes at the free-tier pace. Finished batches are cached, so a stop "
             "at the daily quota loses nothing.",
             lambda progress: run_llm_enrichment(ctx, progress=progress),
             no_key or ("" if pending else "Nothing left."))
    report = ctx.llm_enrichment
    if report is not None and report.rejected:
        with st.expander(f"{len(report.rejected)} LLM answers rejected by validation (extractive kept)"):
            st.dataframe([{"Child": k, "Why": "; ".join(v)} for k, v in report.rejected.items()], hide_index=True,
                         width="stretch")
    with st.expander("Prompt and output schema sent to the model"):
        st.code(SYSTEM_PROMPT, language="text")
        st.code(json.dumps(EnrichmentBatch.model_json_schema(), indent=2), language="json")
    with st.expander("Cloud usage this session"):
        usage_panel(ctx, ("llm",))

    ids = [c.chunk_id for c in run.children]
    default = next((i for i, c in enumerate(run.children)
                    if c.metadata.document_type == "sla" and "%" in c.search_text), 0)
    cid = st.selectbox("Child", ids, index=default, key="nd_enrich_child")
    child = next(c for c in run.children if c.chunk_id == cid)
    e = child.enrichment
    cols = st.columns(2)
    with cols[0]:
        st.markdown("**original_text** (the evidence)")
        plain_pane(child.original_text, "Child original text")
    with cols[1]:
        # Model output is shown as escaped text, never interpreted as markdown or HTML.
        st.markdown(f"<p><strong>{escape(e.title)}</strong></p><p>{escape(e.summary)}</p>",
                    unsafe_allow_html=True)
        st.markdown("".join(chip(k) for k in e.keywords), unsafe_allow_html=True)
        st.markdown("<ul>" + "".join(f"<li>{escape(q)}</li>" for q in e.questions) + "</ul>",
                    unsafe_allow_html=True)
        bad = problems[cid]
        st.markdown(chip("✓ grounded in the passage" if not bad else "✕ " + "; ".join(bad), "ok" if not bad else "bad")
                    + chip(f"mode: {e.mode}"), unsafe_allow_html=True)
