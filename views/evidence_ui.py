"""Renders an EvidenceBundle: status panel, route, one block per search (filter verbatim, where each
filter value came from, ranked evidence cards with lineage, parents), and the unfiltered baseline.
Everything document-derived is escaped; nothing here is interpreted as markdown."""

from __future__ import annotations

import json
from html import escape

import streamlit as st

from app_support.ui.components import chip, plain_pane
from nimbus.retrieval import CLARIFY, INSUFFICIENT, PARTIAL, RETRIEVED, EvidenceBundle, Search, filter_reason

STATE = {
    RETRIEVED: ("retrieved", "Evidence found", "Ranked passages from approved documents that match the scope."),
    CLARIFY: ("clarify", "Clarification needed", "The answer depends on context the question does not give."),
    INSUFFICIENT: ("insufficient", "Insufficient evidence",
                   "The approved corpus has no document for this scope. Nothing is substituted."),
    PARTIAL: ("partial", "Partial evidence", "Part of what was asked is covered and part is not (a scope the "
                                             "corpus lacks, or a value the source says it does not provide). "
                                             "Each gap is labelled; nothing is filled in."),
}


def status_panel(bundle: EvidenceBundle) -> None:
    cls, title, body = STATE[bundle.status]
    notes = [s.note for s in bundle.searches if s.note]
    extra = "".join(f"<p>{escape(n)}</p>" for n in dict.fromkeys(notes + bundle.warnings))
    if bundle.missing:
        extra += f"<p><b>Missing context:</b> {escape(', '.join(bundle.missing))}</p>"
    st.markdown(f'<div class="nd-state {cls}" role="status"><h4>{escape(title)}</h4><p>{escape(body)}</p>{extra}'
                "</div>", unsafe_allow_html=True)


def clarify_options(bundle: EvidenceBundle, key: str) -> dict | None:
    """One-click scope pickers. Returns the chosen scope (the caller reruns with it)."""
    if not bundle.options:
        return None
    st.markdown("**Pick the customer's scope to continue**")
    cols = st.columns(min(4, len(bundle.options)))
    for i, option in enumerate(bundle.options):
        label = " · ".join(str(v) for v in option.values())
        if cols[i % len(cols)].button(label, key=f"{key}_opt_{i}", width="stretch"):
            return option
    return None


def route_panel(bundle: EvidenceBundle) -> None:
    fams = "".join(chip(f) for f in bundle.route.families)
    st.markdown(f"**Searched:** {fams} <span class='nd-muted'>{escape('; '.join(bundle.route.reasons))}</span>",
                unsafe_allow_html=True)


def _hit_card(hit, search: Search, n_parent: dict) -> None:
    m = hit.metadata
    pages = f"p{m['page']}" + (f"–{m['page_end']}" if m.get("page_end") != m.get("page") else "")
    applicable = chip("✓ in scope", "ok") if hit.applicable else chip("✕ " + "; ".join(hit.mismatches), "bad")
    scope = "".join(chip(str(m[k])) for k in ("document_type", "effective_year", "region", "plan", "product",
                                              "product_version", "error_code") if k in m)
    st.markdown(
        f'<div class="nd-hit"><div class="head"><span class="rank">#{hit.rank}</span>'
        f'<span class="score">cosine {hit.score:.3f}</span><b>{escape(m.get("source_file", ""))}</b>'
        f'<span>edition {escape(str(m.get("document_version", "—")))}</span><span>{pages}</span>'
        f'<span class="nd-muted">{escape(m.get("section", ""))}</span></div>{scope}{applicable}</div>',
        unsafe_allow_html=True)
    text = hit.child.original_text if hit.child else m.get("original_text", "")
    plain_pane(text, f"Evidence {hit.rank} original text")
    sha = hit.child and hit.child.document_id
    st.markdown(
        f'<div class="nd-crumb">Lineage: <b>{escape(m.get("source_path", ""))}</b> (document {escape(str(sha or "—"))})'
        f" → {pages} → parent <b>{escape(m.get('parent_id', ''))}</b> → child <b>{escape(hit.chunk_id)}</b>"
        f" → vector id <b>{escape(hit.chunk_id)}</b></div>", unsafe_allow_html=True)


def search_block(search: Search, key: str, show_parents: bool = True) -> None:
    state = {RETRIEVED: "ok", INSUFFICIENT: "bad", CLARIFY: "warn"}.get(search.status, "")
    with st.container(border=True):
        st.markdown(f"**{escape(search.label)}** " + chip(search.status.replace("_", " "), state)
                    + chip(f"top_k {search.top_k}"), unsafe_allow_html=True)
        if search.note:
            st.caption(search.note)
        with st.expander("Filter sent to the index (verbatim) and where each value came from"):
            st.code(json.dumps(search.flt, indent=2), language="json")
            st.dataframe([{"Filter key": k, "Value": str(v), "Came from": search.origin.get(k, "fixed rule")}
                          for k, v in search.scope.items()]
                         + [{"Filter key": "document_type", "Value": search.family, "Came from": "scope router"},
                            {"Filter key": "approval_status", "Value": "Approved", "Came from": "always required"}],
                         hide_index=True, width="stretch")
        n_parent: dict = {}
        for hit in search.hits:
            _hit_card(hit, search, n_parent)
        if show_parents and search.parents:
            st.markdown("**Parent context** (deduplicated; continuation pages included)")
            for pv in search.parents:
                p = pv.parent
                badge = chip(f"spans p{p.page}–{p.page_end}", "warn") if pv.continuation else chip(f"p{p.page}")
                with st.expander(f"{p.section} · {p.source_file} · from {len(pv.child_ids)} hit(s)"):
                    st.markdown(badge + chip(p.parent_id), unsafe_allow_html=True)
                    plain_pane(p.original_text, f"Parent {p.parent_id}")


def baseline_table(bundle: EvidenceBundle) -> None:
    target = next((s for s in bundle.searches if s.hits), None)
    if not bundle.baseline or target is None:      # nothing filtered to compare with (clarify / gap)
        return
    st.markdown("**Without filters** (similarity alone; shown only to explain why filters matter)")
    rows = []
    for h in bundle.baseline:
        reason = filter_reason(h.metadata, target.flt)
        rows.append({"Rank": h.rank, "Cosine": round(h.score, 3), "Source": h.metadata.get("source_file"),
                     "Page": h.metadata.get("page"), "Would the filter keep it?": "yes" if not reason else "no",
                     "Excluded because": reason or "—"})
    st.dataframe(rows, hide_index=True, width="stretch")
    wrong = sum(r["Would the filter keep it?"] == "no" for r in rows)
    if wrong:
        st.caption(f"{wrong} of {len(rows)} unfiltered results come from another edition, plan, region or "
                   "product: a higher score is not proof that a passage applies.")


def render_bundle(bundle: EvidenceBundle, key: str) -> dict | None:
    """Draw everything. Returns a scope option if the user picked one in the clarify panel."""
    status_panel(bundle)
    choice = clarify_options(bundle, key) if bundle.status == CLARIFY else None
    route_panel(bundle)
    st.caption(f"{len(bundle.hits)} passages · {len(bundle.parents)} parents · {bundle.seconds * 1000:.0f} ms · "
               "quarantined documents are never indexed, so they contribute 0 passages.")
    for i, search in enumerate(bundle.searches):
        search_block(search, f"{key}_{i}")
    baseline_table(bundle)
    return choice


def answer_panel(ctx, bundle: EvidenceBundle, key: str) -> None:
    """Optional cited answer. Sentences that fail the grounding check are blocked and listed, not shown."""
    from app_support.cloud import draft_answer

    st.subheader("Cited answer (optional)")
    has_key = ctx.has_secret("llm")
    st.caption("Written only from the passages above. Each sentence cites them; any sentence whose numbers or "
               "IDs are not in its cited passages, or that adds a promise they do not make, is blocked. "
               + ("" if has_key else "No OpenRouter key this session: gaps and clarifications still answer "
                                      "without a model; other questions need the key."))
    stored = st.session_state.get(f"{key}_answer")
    if stored is not None and stored[0] is not bundle:
        stored = None
    if st.button("Draft a cited answer", key=f"{key}_answer_go"):
        with st.spinner("Drafting from the evidence…"):
            stored = (bundle, draft_answer(ctx, bundle))
        st.session_state[f"{key}_answer"] = stored
    if stored is None:
        return
    result = stored[1]
    ranks = {h.chunk_id: h.rank for h in bundle.hits}
    labels = {"answered": ("ok", "answer"), "abstained": ("warn", "no answer: evidence missing"),
              "clarify": ("warn", "needs the customer's scope"), "blocked": ("bad", "not shown")}
    state, label = labels.get(result.status, ("", result.status))
    st.markdown(chip(label, state) + (chip(f"model {result.model}") if result.model else "")
                + (chip(f"{result.tokens[0]}+{result.tokens[1]} tokens") if result.called_model else
                   chip("no model call")), unsafe_allow_html=True)
    if result.note:
        st.info(result.note)
    for s in result.shown:
        cites = "".join(chip(f"#{ranks.get(c, '?')} {c}") for c in s.citations)
        st.markdown(f'<div class="nd-answer">{escape(s.text)} {cites}</div>', unsafe_allow_html=True)
    if result.blocked:
        with st.expander(f"Blocked sentences ({len(result.blocked)}) and why"):
            st.dataframe([{"Sentence": s.text, "Cited": ", ".join(s.citations), "Why blocked": "; ".join(s.problems)}
                          for s in result.blocked], hide_index=True, width="stretch")
