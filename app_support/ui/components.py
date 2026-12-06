"""Small UI building blocks. Every value that may come from files or users is escaped."""

from __future__ import annotations

from html import escape
from pathlib import Path

import streamlit as st

from ..session import KEY_LABELS, SessionContext
from ..stages import STAGES, Status, setup_status, stage_status

_CSS = (Path(__file__).with_name("theme.css")).read_text(encoding="utf-8")

_DOT = {Status.DONE: "done", Status.READY: "ready", Status.FAILED: "failed",
        Status.STALE: "stale", Status.NOT_RUN: "notrun"}


def inject_theme() -> None:
    st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)


def chip(text: str, kind: str = "") -> str:
    return f'<span class="nd-chip {escape(kind)}">{escape(str(text))}</span>'


def status_chip(ok: bool | None, yes: str, no: str, unknown: str = "not checked") -> str:
    if ok is None:
        return chip(unknown)
    return chip(("✓ " + yes) if ok else ("✕ " + no), "ok" if ok else "bad")


def sidebar_stepper(ctx: SessionContext) -> None:
    rows = []
    s0 = setup_status(ctx)
    rows.append(_step_row("0", "Session Setup", s0))
    for stage in STAGES:
        if stage.section != "Build":
            continue
        rows.append(_step_row(stage.number, stage.title, stage_status(stage, ctx)))
    st.sidebar.markdown(
        '<div class="nd-muted">Pipeline</div><ul class="nd-steps">' + "".join(rows) + "</ul>",
        unsafe_allow_html=True,
    )


def _step_row(number: str, title: str, status: Status) -> str:
    dot = _DOT.get(status, "")
    return (f'<li><span class="nd-dot {dot}" aria-hidden="true"></span><span class="n">{escape(number)}</span>'
            f'<span>{escape(title)}<span class="s">{escape(status.value)}</span></span></li>')


def sidebar_session_card(ctx: SessionContext) -> None:
    keys = " ".join(
        chip(("✓ " if ctx.key_status.get(n) and ctx.key_status[n].ok else ("• " if ctx.has_secret(n) else "– "))
             + label.split(" ")[0],
             "ok" if ctx.key_status.get(n) and ctx.key_status[n].ok else "")
        for n, label in KEY_LABELS.items()
    )
    pdfs = ctx.corpus.total_pdfs if ctx.corpus else 0
    data = chip(f"{pdfs} PDFs", "ok" if ctx.corpus and ctx.corpus.ok else ("bad" if ctx.corpus else ""))
    st.sidebar.markdown(
        f'<div class="nd-card"><div class="nd-muted">Session {escape(ctx.short_id)}</div>'
        f"<div>{keys}</div><div>{data}{chip(ctx.namespace)}</div></div>",
        unsafe_allow_html=True,
    )


def empty_state(title: str, body: str, reason: str) -> None:
    st.markdown(
        f'<div class="nd-empty"><h3>{escape(title)}</h3><p>{escape(body)}</p>'
        f'<p class="nd-muted">{escape(reason)}</p></div>',
        unsafe_allow_html=True,
    )


def text_pane(inner_html: str, label: str = "") -> None:
    """Verbatim text box. inner_html must already be escaped by the caller."""
    aria = f' role="region" aria-label="{escape(label)}"' if label else ""
    st.markdown(f'<div class="nd-text"{aria}>{inner_html}</div>', unsafe_allow_html=True)


def plain_pane(text: str, label: str = "") -> None:
    text_pane(escape(text), label)


def note(text: str, kind: str = "") -> None:
    st.markdown(f'<div class="nd-note {escape(kind)}">{escape(text)}</div>', unsafe_allow_html=True)


def scope_chips(meta) -> str:
    """Applicability labels as chips; missing values are shown as missing, never guessed."""
    parts = [meta.document_type, meta.effective_year, meta.region, meta.plan]
    if meta.product:
        parts += [meta.product, meta.product_version]
    return "".join(chip(str(p)) for p in parts if p is not None) + (
        chip(f"edition {meta.document_version}" if meta.document_version else "no edition label", "")
    )
