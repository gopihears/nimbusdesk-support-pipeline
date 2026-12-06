"""Metadata (step 7): deterministic label extraction next to schema-based LlamaExtract, one shared
schema, field-level agreement, provenance for every value, and missing values left missing."""

from __future__ import annotations

import json

import streamlit as st

from app_support.cloud import accepted_sources, extract_estimate, run_llamaextract
from app_support.session import get_context
from app_support.ui.components import chip, note
from nimbus.inspection import metadata_provenance
from nimbus.models import SourceMetadata
from views.cloud_ui import run_step, usage_panel
from views.core_build import build_panel

FIELDS = [f for f in SourceMetadata.model_fields if f != "review_notes"]


def extracted_by_llamaextract(ctx) -> dict[str, SourceMetadata]:
    """LlamaExtract results for this session (cloud adapters, M3); empty when not run."""
    return getattr(ctx, "llamaextract_metadata", None) or {}


def agreement(det: SourceMetadata, other: SourceMetadata | None) -> dict[str, str]:
    """Per field: agree / differ / only one side has a value / not run."""
    out = {}
    for name in FIELDS:
        a = getattr(det, name)
        if other is None:
            out[name] = "not run"
            continue
        b = getattr(other, name)
        if a is None and b is None:
            out[name] = "both empty"
        elif str(a).strip().lower() == str(b).strip().lower():
            out[name] = "agree"
        else:
            out[name] = "differ: review"
    return out


def _extract_value(other: SourceMetadata | None, name: str) -> str:
    if other is None:
        return "not run"
    value = getattr(other, name)
    return "—" if value is None else str(value)


def render() -> None:
    ctx = get_context(st.session_state)
    st.title("Metadata")
    st.markdown('<p class="nd-muted">Applicability labels come from what is printed on the document. The same '
                "SourceMetadata schema is used by the deterministic reader and by LlamaExtract, so the two can "
                "be compared field by field. A missing label stays empty with a review note.</p>",
                unsafe_allow_html=True)
    if not build_panel(ctx, "nd_build_metadata"):
        return
    run = ctx.core_run
    extract = extracted_by_llamaextract(ctx)

    grid = []
    for path, meta in run.metadata.items():
        row = {"Source": path}
        row.update({k: ("—" if v is None else str(v)) for k, v in meta.model_dump(exclude={"review_notes"}).items()})
        row["Notes"] = len(meta.review_notes)
        grid.append(row)
    st.dataframe(grid, hide_index=True, width="stretch")
    guides = [m for m in run.metadata.values() if m.document_type == "support_guide"]
    if guides:
        g = guides[0]
        note(f"Edition and product version are separate fields: a guide printed 'Version {g.document_version}' "
             f"and 'Product version: {g.product_version}' keeps document_version={g.document_version} and "
             f"product_version={g.product_version}. Filters on product_version never match an edition number.")

    st.subheader("Compare and trace one document")
    paths = list(run.metadata)
    default = next((i for i, p in enumerate(paths) if p.startswith("support_guides/")), 0)
    path = st.selectbox("Document", paths, index=default, key="nd_meta_doc")
    meta = run.metadata[path]
    other = extract.get(path)
    agree = agreement(meta, other)
    provenance = {p.field: p for p in metadata_provenance(run.parsed[path], meta)}
    rows = []
    for name in FIELDS:
        prov = provenance[name]
        rows.append({"Field": name, "Deterministic": prov.value or "—",
                     "LlamaExtract": _extract_value(other, name),
                     "Agreement": agree[name], "Printed on page": str(prov.page or "—"),
                     "Source line / note": prov.line or prov.note})
    st.dataframe(rows, hide_index=True, width="stretch")
    if other is None:
        reason = ("Add a LlamaCloud key on Session Setup to run LlamaExtract with this schema."
                  if not ctx.has_secret("llama_cloud") else "LlamaExtract has not been run for this document yet.")
        st.markdown(chip("LlamaExtract: not run", "warn") + f" <span class='nd-muted'>{reason}</span>",
                    unsafe_allow_html=True)
    no_key = "" if ctx.has_secret("llama_cloud") else "Needs a LlamaCloud key."
    one = [s for s in accepted_sources(ctx) if s[0] == path]
    est = extract_estimate(ctx, one)
    run_step("Run LlamaExtract on this document", "nd_lx_one",
             f"About {est['credits']} credits ({est['pages']} pages, tier cost_effective); cached afterwards.",
             lambda progress: run_llamaextract(ctx, one, progress), no_key)
    rest = [s for s in accepted_sources(ctx) if s[0] not in extract]
    if rest:
        est = extract_estimate(ctx, rest)
        run_step("Run LlamaExtract on all remaining accepted documents", "nd_lx_all",
                 f"{est['documents']} documents, about {est['credits']} credits. Quarantined documents are never sent.",
                 lambda progress: run_llamaextract(ctx, rest, progress), no_key)
    if extract:
        st.caption("On the next core build, printed labels stay authoritative: LlamaExtract only fills a field the "
                   "labels left empty, and every disagreement becomes a review note on the record.")
    differ = [k for k, v in agree.items() if v.startswith("differ")]
    if differ:
        st.warning("Flagged for review: " + ", ".join(differ) + ". The deterministic value is kept until a "
                   "reviewer decides.")
    for n in meta.review_notes:
        note(n, "warn")
    with st.expander("Shared schema (SourceMetadata)", icon=":material/data_object:"):
        st.code(json.dumps(SourceMetadata.model_json_schema(), indent=2), language="json")
    with st.expander("Cloud usage this session"):
        usage_panel(ctx, ("llamaextract",))
