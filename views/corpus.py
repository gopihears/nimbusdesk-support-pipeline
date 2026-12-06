"""Corpus Explorer (step 1): what was discovered, and a page-by-page look at headings, tables,
labels and continuations before any parser is chosen. Works before the core build."""

from __future__ import annotations

from html import escape
from pathlib import Path

import streamlit as st

from app_support.session import get_context
from app_support.ui.components import chip, empty_state, note, text_pane
from nimbus.discovery import load_manifest
from nimbus.inspection import heading_pattern, profile_document
from nimbus.layout import PageLayout
from nimbus.models import ParsedDocument
from nimbus.parsing import read_pdf_pages


@st.cache_data(show_spinner="Reading the PDF with pypdf…", max_entries=64)
def _pages(root: str, source_path: str, sha256: str) -> list[str]:
    """Cached by content hash, so an edited PDF is read again. Holds document text only, no secrets."""
    return read_pdf_pages(Path(root) / source_path)


def render() -> None:
    ctx = get_context(st.session_state)
    st.title("Corpus Explorer")
    st.markdown('<p class="nd-muted">PDFs are discovered only inside the folders that manifest.json names. '
                "Inspect headings, tables, labels and page continuations here before choosing a parser.</p>",
                unsafe_allow_html=True)
    report = ctx.corpus
    if report is None or not report.ok:
        empty_state("No corpus yet", "Check the data folder on Session Setup to discover the PDFs.",
                    "Check the data folder on Session Setup first.")
        return

    verdicts = {a.source_path: a.verdict.value for a in ctx.core_run.assessments} if ctx.core_run else {}
    st.markdown("".join(chip(f"{g.folder}/ · {g.pdf_count} PDFs · {g.parser} · parent: {g.parent_unit}", "ok")
                        for g in report.groups) + chip(f"{report.total_pdfs} PDFs total"), unsafe_allow_html=True)
    folders = [g.folder for g in report.groups]
    pick = st.segmented_control("Folder", ["All", *folders], default="All", key="nd_corpus_folder")
    pdfs = [p for p in report.pdfs if pick in (None, "All") or p.source_path.startswith(f"{pick}/")]
    rows = [{"Source path": p.source_path, "Document type": p.document_type,
             "Trust verdict": verdicts.get(p.source_path, "not checked yet"),
             "Size (KB)": round(p.size_bytes / 1024, 1), "SHA-256": p.sha256[:12] + "…"} for p in pdfs]
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("The folder only selects the manifest group's processing rules. Approval is decided by the "
               "Trust Gate from the document's own text, never from its folder or file name.")

    st.subheader("Inspect a document")
    paths = [p.source_path for p in pdfs]
    if not paths:
        return
    default = next((i for i, p in enumerate(paths) if p.startswith("service_agreements/")), 0)
    path = st.selectbox("Document", paths, index=default, key="nd_corpus_doc")
    pdf = next(p for p in report.pdfs if p.source_path == path)
    groups = {g.group_id: g for g in load_manifest(Path(ctx.data_dir)).groups}
    group = groups[pdf.group_id]
    try:
        pages = _pages(str(ctx.data_dir), pdf.source_path, pdf.sha256)
    except Exception as exc:  # unreadable PDF: show the problem, keep the app usable
        st.error(f"pypdf could not read this file ({type(exc).__name__}).")
        return
    doc = ParsedDocument(source_path=pdf.source_path, group_id=pdf.group_id, document_type=pdf.document_type,
                         sha256=pdf.sha256, parser="pypdf", pages=pages)
    profile = profile_document(doc, heading_pattern(group.parsing))
    meta = profile.labels
    st.markdown(chip(f"{len(pages)} pages") + chip(f"{len(profile.headings)} headings")
                + chip(f"{len(profile.tables)} table blocks")
                + chip(f"Status: {meta.approval_status or 'missing'}",
                       "ok" if meta.approval_status == "Approved" else "warn")
                + (chip(verdicts[path], "ok" if verdicts[path] == "accepted" else "bad") if path in verdicts else ""),
                unsafe_allow_html=True)

    tab_pages, tab_structure, tab_labels = st.tabs(["Pages", "Headings, tables & continuations", "Labels"])
    with tab_pages:
        number = st.radio("Page", list(range(1, len(pages) + 1)), horizontal=True, key="nd_corpus_page",
                          format_func=lambda n: f"p{n}")
        layout = PageLayout.build(pages)
        html = []
        for line in layout.lines:
            if line.page != number:
                continue
            safe = escape(line.text)
            html.append(f'<span class="hdr">{safe}</span>' if line.is_header else safe)
        text_pane("\n".join(html), f"Page {number} text")
        st.markdown('<span class="nd-legend">Striped lines repeat at the top of several pages (running header). '
                    "They stay in original_text but are removed from search_text and never count toward a "
                    "page range.</span>", unsafe_allow_html=True)
    with tab_structure:
        if profile.continuations:
            for text in profile.continuations:
                note(text)
        else:
            st.caption("No section crosses a page boundary in this document.")
        st.dataframe([{"Section": n, "Title": t, "Page": p} for n, t, p in profile.headings],
                     hide_index=True, width="stretch")
        for table in profile.tables:
            with st.expander(f"Table on page {table.page}: {table.header}", icon=":material/table:"):
                st.code("\n".join([table.header, *table.rows]), language=None)
    with tab_labels:
        fields = meta.model_dump(exclude={"review_notes"})
        st.dataframe([{"Field": k, "Printed value": "—" if v is None else str(v)} for k, v in fields.items()],
                     hide_index=True, width="stretch")
        for n in meta.review_notes:
            note(n, "warn")
        st.caption("Read from printed labels only. Missing values stay empty with a note; nothing is guessed "
                   "from the file name.")
