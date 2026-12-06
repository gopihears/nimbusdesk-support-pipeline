"""Routes each stage to its screen; stages not built yet get a designed placeholder."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from app_support.session import get_context
from app_support.stages import Stage, Status, lock_reason, stage_status
from app_support.ui.components import empty_state
from views import (
    chunking_lab,
    cleaning_lab,
    compare,
    corpus,
    enrichment,
    evaluation,
    evidence,
    hierarchy,
    index_builder,
    inspect_save,
    metadata,
    monitor,
    parser_lab,
    report,
    trust_gate,
)

# Screens that already have a working implementation.
LIVE: dict[str, Callable[[], None]] = {
    "corpus": corpus.render, "trust": trust_gate.render, "parser": parser_lab.render,
    "cleaning": cleaning_lab.render, "chunking": chunking_lab.render, "hierarchy": hierarchy.render,
    "metadata": metadata.render, "enrichment": enrichment.render, "inspect": inspect_save.render,
    "index": index_builder.render, "evidence": evidence.render, "compare": compare.render,
    "evaluation": evaluation.render, "monitor": monitor.render, "report": report.render,
}


def make_page(stage: Stage) -> Callable[[], None]:
    if stage.slug in LIVE:
        return LIVE[stage.slug]

    def render() -> None:
        ctx = get_context(st.session_state)
        st.title(stage.title)
        st.markdown(f'<p class="nd-muted">{stage.summary}</p>', unsafe_allow_html=True)
        status = stage_status(stage, ctx)
        if status == Status.NOT_RUN:
            title = "Not run this session"
        elif status == Status.DONE:
            title = "Done by the core build; this screen's detail view arrives in " + stage.milestone
        else:
            title = "Coming in " + stage.milestone
        empty_state(title, stage.summary, lock_reason(stage, ctx))

    render.__name__ = f"page_{stage.slug}"
    return render
