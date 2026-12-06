"""Compare Editions: two separately filtered, labelled searches side by side (2025 vs 2026, or
product v3.0 vs v3.1). Each side only ever shows its own edition's evidence."""

from __future__ import annotations

import streamlit as st

from app_support.cloud import retriever
from app_support.session import get_context
from views.core_build import load_embedder
from views.evidence import index_ready
from views.evidence_ui import route_panel, search_block, status_panel

KINDS = {"years": "Policy or SLA editions (by year)", "versions": "Product versions (support guides)"}


def render() -> None:
    ctx = get_context(st.session_state)
    st.title("Compare Editions")
    st.markdown('<p class="nd-muted">Each side is its own filtered search with its own label. Evidence from one '
                "edition is never shown under the other, and a side the corpus lacks says so.</p>",
                unsafe_allow_html=True)
    if not index_ready(ctx):
        return
    r = retriever(ctx, load_embedder())
    eds = r.catalog.editions
    kind = st.radio("Compare", list(KINDS), format_func=KINDS.get, horizontal=True, key="nd_cmp_kind")
    question = st.text_input("Question", key="nd_cmp_q",
                             value="What changed in the recovery audit retention?" if kind == "years"
                             else "What does the error mean and which command diagnoses it?")
    context: dict = {}
    if kind == "years":
        cols = st.columns(4)
        regions = sorted({e.region for e in eds if e.region and e.region != "Global"})
        plans = sorted({e.plan for e in eds if e.plan and e.plan != "All plans"})
        years = sorted({e.effective_year for e in eds if e.effective_year})
        context["region"] = cols[0].selectbox("Region", regions, key="nd_cmp_region",
                                              index=regions.index("APAC") if "APAC" in regions else 0)
        context["plan"] = cols[1].selectbox("Plan", plans, key="nd_cmp_plan",
                                            index=plans.index("Standard") if "Standard" in plans else 0)
        left = cols[2].selectbox("Earlier", years, index=0, key="nd_cmp_y1")
        right = cols[3].selectbox("Later", years, index=len(years) - 1, key="nd_cmp_y2")
        context["compare_years"] = [left, right]
    else:
        cols = st.columns(4)
        products = sorted({e.product for e in eds if e.product})
        product = cols[0].selectbox("Product", products, key="nd_cmp_product",
                                    index=products.index("SecureLogin") if "SecureLogin" in products else 0)
        versions = sorted({e.product_version for e in eds if e.product == product})
        codes = sorted({e.error_code for e in eds if e.product == product and e.error_code})
        context["product"] = product
        code = cols[1].selectbox("Error code", ["—"] + codes, key="nd_cmp_code", index=1 if codes else 0)
        if code != "—":
            context["error_code"] = code
        left = cols[2].selectbox("Version A", versions, index=0, key="nd_cmp_v1")
        right = cols[3].selectbox("Version B", versions, index=len(versions) - 1, key="nd_cmp_v2")
        context["compare_product_versions"] = [left, right]
    if left == right:
        st.info("Pick two different editions to compare.")
        return
    if st.button("Compare", type="primary", key="nd_cmp_go") and question.strip():
        st.session_state["nd_cmp_bundle"] = r.retrieve(question, context, top_k=st.session_state.get("nd_cmp_k", 3))
    st.slider("Passages per side", 1, 8, 3, key="nd_cmp_k")
    bundle = st.session_state.get("nd_cmp_bundle")
    if bundle is None:
        return
    status_panel(bundle)
    route_panel(bundle)
    sides = st.columns(max(1, len(bundle.searches)))
    for i, (col, search) in enumerate(zip(sides, bundle.searches, strict=True)):
        with col:
            search_block(search, f"nd_cmp_{i}", show_parents=False)
