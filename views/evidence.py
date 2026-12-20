"""Evidence Console: ask with customer context and see exactly which approved passages apply, why,
and which filter selected them. Clarify and insufficient-evidence states are first-class results."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from app_support.cloud import retriever
from app_support.session import get_context
from app_support.ui.components import empty_state
from views.core_build import load_embedder
from views.evidence_ui import answer_panel, render_bundle

NONE = "—"
FIELDS = ("effective_year", "region", "plan", "product", "product_version", "error_code")


def sample_questions(data_dir: str) -> list[dict]:
    """Questions and contexts only (the answer key is never read here). Read from the data folder, or from the
    loaded knowledge-base folder when the app runs without the pack (a hosted deployment)."""
    path = Path(data_dir) / "sample_questions.json"
    try:
        return json.loads(path.read_text("utf-8"))["questions"]
    except (OSError, ValueError, KeyError):
        return []


def index_ready(ctx) -> bool:
    if ctx.vector_store is not None and ctx.index_records is not None:
        return True
    empty_state("No index yet", "Retrieval searches the index built from the saved children.",
                "Open Index Builder and build it (in memory works without a key).")
    if st.button("Open Index Builder", type="primary"):
        st.switch_page(st.session_state["_nd_pages"]["index"])
    return False


def _load_sample(samples: list[dict]) -> None:
    pick = st.session_state.get("nd_ev_sample")
    q = next((s for s in samples if f"{s['id']} · {s['question']}" == pick), None)
    if not q:
        return
    st.session_state["nd_ev_q"] = q["question"]
    c = q["context"]
    for f in FIELDS:
        st.session_state[f"nd_ev_{f}"] = c.get(f, NONE)
    st.session_state["nd_ev_document_type"] = c.get("document_type", NONE)
    st.session_state["nd_ev_policy_topic"] = c.get("policy_topic", "")
    if c.get("compare_years"):
        st.session_state["nd_ev_mode"] = "Compare years"
        st.session_state["nd_ev_cmp_years"] = c["compare_years"]
    elif c.get("compare_product_versions"):
        st.session_state["nd_ev_mode"] = "Compare product versions"
        st.session_state["nd_ev_cmp_versions"] = c["compare_product_versions"]
    else:
        st.session_state["nd_ev_mode"] = "Single scope"


def context_inputs(catalog, samples: list[dict]) -> tuple[str, dict, int, bool]:
    if samples:
        st.selectbox("Start from a sample question (optional)", [NONE] + [f"{s['id']} · {s['question']}"
                                                                          for s in samples],
                     key="nd_ev_sample", on_change=_load_sample, args=(samples,))
    question = st.text_area("Question", key="nd_ev_q", height=80,
                            placeholder="e.g. The service is unavailable. What first-response target applies?")
    eds = catalog.editions
    values = {
        "effective_year": sorted({e.effective_year for e in eds if e.effective_year}),
        "region": sorted({e.region for e in eds if e.region}),
        "plan": sorted({e.plan for e in eds if e.plan}),
        "product": sorted({e.product for e in eds if e.product}),
        "product_version": sorted({e.product_version for e in eds if e.product_version}),
        "error_code": sorted({e.error_code for e in eds if e.error_code}),
    }
    labels = {"effective_year": "Year", "region": "Region", "plan": "Plan", "product": "Product",
              "product_version": "Product version", "error_code": "Error code"}
    cols = st.columns(6)
    context: dict = {}
    for col, f in zip(cols, FIELDS, strict=True):
        choices = [NONE] + values[f]
        current = st.session_state.get(f"nd_ev_{f}", NONE)
        if current not in choices:            # a sample may ask for a scope the corpus lacks (e.g. 2027)
            choices.append(current)
        v = col.selectbox(labels[f], choices, key=f"nd_ev_{f}")
        if v != NONE:
            context[f] = v
    routing = st.columns([1, 1, 2])
    families = [NONE] + sorted({e.family for e in eds})
    current = st.session_state.get("nd_ev_document_type", NONE)
    if current not in families:
        families.append(current)
    doc_type = routing[0].selectbox("Document type", families, key="nd_ev_document_type",
                                    help="Optional. Searches only this document family instead of routing by the "
                                         "question's wording.")
    if doc_type != NONE:
        context["document_type"] = doc_type
    topic = routing[1].text_input("Policy topic", key="nd_ev_policy_topic",
                                  placeholder="e.g. service_accounts",
                                  help="Optional. Any value routes the search to the access policies.")
    if topic.strip():
        context["policy_topic"] = topic.strip()
    mode = st.radio("Mode", ["Single scope", "Compare years", "Compare product versions"], horizontal=True,
                    key="nd_ev_mode")
    if mode == "Compare years":
        context.pop("effective_year", None)
        context["compare_years"] = st.multiselect("Years to compare", values["effective_year"],
                                                  default=values["effective_year"][:2], key="nd_ev_cmp_years")
    elif mode == "Compare product versions":
        context.pop("product_version", None)
        context["compare_product_versions"] = st.multiselect("Versions to compare", values["product_version"],
                                                             key="nd_ev_cmp_versions")
    knobs = st.columns([1, 1, 2])
    top_k = knobs[0].slider("top_k", 1, 10, 5, key="nd_ev_topk")
    baseline = knobs[1].toggle("Show unfiltered baseline", value=True, key="nd_ev_baseline",
                              help="Runs one extra search without filters, only to show what similarity alone "
                                   "would return and which filter excludes each passage.")
    return question, context, top_k, baseline


def render() -> None:
    ctx = get_context(st.session_state)
    st.title("Evidence Console")
    st.markdown('<p class="nd-muted">Ask with the customer\'s context. The filter is built from that context and '
                "shown verbatim; similarity only ranks passages inside it. Missing context is asked for, and a "
                "scope the corpus lacks is reported, never substituted.</p>", unsafe_allow_html=True)
    if not index_ready(ctx):
        return
    pending = st.session_state.pop("nd_ev_pending", None)     # a scope picked in the clarify panel
    if pending:
        for f, v in pending.items():
            st.session_state[f"nd_ev_{f}"] = v
    embedder = load_embedder()
    r = retriever(ctx, embedder)
    samples = sample_questions(ctx.data_dir) or (sample_questions(ctx.kb["folder"]) if ctx.kb else [])
    question, context, top_k, baseline = context_inputs(r.catalog, samples)
    clicked = st.button("Retrieve", type="primary", key="nd_ev_go")
    if clicked and not question.strip():
        st.warning("Type a question first.")
    elif clicked:
        bundle = r.retrieve(question, context, top_k=top_k, baseline=baseline)
        st.session_state["nd_ev_bundle"] = bundle
        ctx.retrieval_log = (ctx.retrieval_log + [{"question": question, "context": context, "status": bundle.status,
                                                   "hits": len(bundle.hits), "ms": round(bundle.seconds * 1000)}])[-50:]
    bundle = st.session_state.get("nd_ev_bundle")
    if bundle is None:
        return
    st.divider()
    choice = render_bundle(bundle, "nd_ev")
    st.divider()
    answer_panel(ctx, bundle, "nd_ev")
    if choice:
        st.session_state["nd_ev_pending"] = choice
        st.session_state["nd_ev_bundle"] = r.retrieve(bundle.question, {**bundle.context, **choice}, top_k=top_k,
                                                      baseline=baseline)
        st.rerun()
