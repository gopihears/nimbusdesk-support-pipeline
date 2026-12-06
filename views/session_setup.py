"""Session Setup: check the data folder, take this session's API keys, show the index target."""

from __future__ import annotations

from html import escape

import streamlit as st

from app_support.key_checks import run_check
from app_support.redaction import redact
from app_support.session import KEY_LABELS, REQUIRED_FOR, end_session, get_context
from app_support.ui.components import chip
from nimbus import config
from nimbus.discovery import Severity, validate_corpus


def render() -> None:
    ctx = get_context(st.session_state)
    st.title("Session Setup")
    st.markdown(
        '<p class="nd-muted">Point the app at the mounted data folder and enter this session\'s keys. '
        "Keys stay in this browser tab's memory only: they are never written to files, logs, caches or URLs, "
        "and they are gone when you click Forget keys or close the tab.</p>",
        unsafe_allow_html=True,
    )
    _data_section(ctx)
    _keys_section(ctx)
    _index_section(ctx)
    _kb_section(ctx)
    _start_section(ctx)


# ---------------------------------------------------------------- data folder
def _data_section(ctx) -> None:
    with st.container(border=True):
        st.subheader("1 · Data folder")
        cols = st.columns([5, 1], vertical_alignment="bottom")
        path = cols[0].text_input(
            "Folder that holds manifest.json and the four document-type folders",
            value=ctx.data_dir, key="nd_data_dir",
            help="In Colab this is your mounted Drive path, e.g. " + config.COLAB_DATA_DIR,
        )
        if cols[1].button("Check folder", type="primary", width="stretch", key="nd_check_folder"):
            ctx.data_dir = path.strip()
            with st.spinner("Reading manifest and checking folders…"):
                ctx.corpus = validate_corpus(ctx.data_dir)
                ctx.core_run, ctx.core_out_dir = None, None   # a new folder check invalidates the build
        report = ctx.corpus
        if report is None:
            st.caption("Not checked yet. The four folders must stay separate: access_policies/, "
                       "service_agreements/, support_guides/, internal_memos/.")
            return
        if report.ok:
            st.markdown(
                chip(f"✓ {report.total_pdfs} PDFs in {len(report.groups)} folders", "ok")
                + chip("✓ manifest.json", "ok")
                + "".join(chip(("✓ " if v else "– ") + k, "ok" if v else "") for k, v in report.qa_files.items()),
                unsafe_allow_html=True,
            )
        else:
            st.error("The folder can't be used yet. Fix the items below and check again.", icon=":material/block:")
        if report.groups:
            st.dataframe(
                [{"Folder": g.folder + "/", "Document type": g.document_type,
                  "PDFs": f"{g.pdf_count}" + (f" / {g.expected}" if g.expected is not None else ""),
                  "Parser (manifest)": g.parser, "Parent unit": g.parent_unit,
                  "Status": "ok" if g.exists and (g.expected is None or g.pdf_count == g.expected) else "problem"}
                 for g in report.groups],
                hide_index=True, width="stretch",
            )
        for issue in report.issues:
            show = {Severity.ERROR: st.error, Severity.WARNING: st.warning, Severity.INFO: st.info}[issue.severity]
            show(issue.message)
            if issue.paths:
                with st.expander(f"{len(issue.paths)} path(s)"):
                    st.code("\n".join(issue.paths), language=None)


# ---------------------------------------------------------------- keys
def _keys_section(ctx) -> None:
    with st.container(border=True):
        st.subheader("2 · API keys for this session")
        c1, c2 = st.columns(2)
        ctx.llm_base_url = c1.text_input("LLM base URL (OpenAI-compatible)", value=ctx.llm_base_url, key="nd_llm_base")
        ctx.llm_model = c2.text_input("LLM model id", value=ctx.llm_model, key="nd_llm_model")

        # The inputs get a fresh widget key after every save or forget, so a typed key never
        # stays in a widget (clear_on_submit alone is not relied on).
        nonce = st.session_state.get("_nd_key_nonce", 0)
        with st.form("nd_keys_form", clear_on_submit=True, border=False):
            cols = st.columns(3)
            entered: dict[str, str] = {}
            for col, (name, label) in zip(cols, KEY_LABELS.items(), strict=True):
                entered[name] = col.text_input(
                    label, type="password", key=f"nd_key_{name}_{nonce}",
                    placeholder="saved · leave blank to keep" if ctx.has_secret(name) else "paste key",
                    help=REQUIRED_FOR[name], autocomplete="off",
                )
            submitted = st.form_submit_button("Save and check keys", type="primary")
        if submitted:
            for name, value in entered.items():
                ctx.set_secret(name, value)
            entered.clear()
            _check_all(ctx)
            _rotate_inputs(nonce)
            st.rerun()

        rows = []
        for name, label in KEY_LABELS.items():
            res = ctx.key_status.get(name)
            if not ctx.has_secret(name):
                state = chip("not set")
                detail = "Stages that need it will show as not run." if name != "llm" else \
                    "Optional: enrichment falls back to extractive summaries."
            elif res is None:
                state, detail = chip("saved · not checked"), ""
            else:
                state = chip("✓ valid", "ok") if res.ok else chip(f"✕ {res.status}", "bad")
                detail = redact(res.detail, ctx.secret_values())
            rows.append(
                f"<tr><td><b>{escape(label)}</b></td><td class='nd-mono'>{escape(ctx.masked(name))}</td>"
                f"<td>{state}</td><td class='nd-muted'>{escape(detail)}</td></tr>"
            )
        st.markdown(f"<table style='width:100%'>{''.join(rows)}</table>", unsafe_allow_html=True)

        b1, b2, _ = st.columns([1, 1, 3])
        if b1.button("Re-check keys", disabled=not any(ctx.has_secret(n) for n in KEY_LABELS), key="nd_recheck"):
            _check_all(ctx)
            st.rerun()
        if b2.button("Forget keys", key="nd_forget", help="Wipes keys, clients and this session's workspace"):
            end_session(st.session_state)
            _rotate_inputs(nonce)
            st.toast("Keys forgotten. A new session id and namespace were created.", icon=":material/lock_reset:")
            st.rerun()


def _rotate_inputs(nonce: int) -> None:
    for name in KEY_LABELS:
        st.session_state.pop(f"nd_key_{name}_{nonce}", None)
    st.session_state["_nd_key_nonce"] = nonce + 1


def _check_all(ctx) -> None:
    with st.spinner("Checking keys with read-only calls…"):
        for name in KEY_LABELS:
            if ctx.has_secret(name):
                ctx.key_status[name] = run_check(name, ctx.reveal(name), ctx.llm_base_url)


# ---------------------------------------------------------------- index
def _index_section(ctx) -> None:
    with st.container(border=True):
        st.subheader("3 · Vector index")
        st.markdown(
            "<dl class='nd-kv'>"
            f"<dt>Index</dt><dd class='nd-mono'>{escape(config.PINECONE_INDEX_NAME)}</dd>"
            f"<dt>Metric · dimension</dt><dd>{config.PINECONE_METRIC} · {config.EMBEDDING_DIM}</dd>"
            f"<dt>Embedding model</dt><dd class='nd-mono'>{escape(config.EMBEDDING_MODEL)}</dd>"
            f"<dt>Your namespace</dt><dd class='nd-mono'>{escape(ctx.namespace)}</dd>"
            f"<dt>Session workspace</dt><dd class='nd-mono'>{escape(str(ctx.runs_root / ctx.session_id))}</dd>"
            "</dl>",
            unsafe_allow_html=True,
        )
        st.caption("Each browser tab gets its own namespace, so sessions never overwrite each other's vectors.")


# ---------------------------------------------------------------- knowledge base (notebook 2)
def _kb_section(ctx) -> None:
    from functools import partial

    from app_support.kb import kb_dir_from_env, load_knowledge_base, read_kb
    from views.cloud_ui import run_step
    from views.core_build import load_embedder

    preset = kb_dir_from_env()
    with st.container(border=True):
        st.subheader("4 · Query a saved knowledge base" + ("" if preset else " (optional)"))
        st.caption("Notebook 1 builds the records and the index; this loads them so you can ask questions "
                   "straight away. Nothing is parsed again and the folder is only read.")
        folder = st.text_input("Folder with knowledge_base.json, parents.json and children.json",
                               value=preset, key="nd_kb_dir")
        if not folder.strip():
            return
        info, problems = read_kb(folder.strip())
        if info is None:
            st.error("; ".join(problems), icon=":material/block:")
            return
        st.markdown(chip(f"built {info['built_at']}") + chip(f"{info['children']} children")
                    + chip(f"store {info['store']}") + chip(f"namespace {info['namespace']}")
                    + chip(f"{len(info['held_sources'])} quarantined, never indexed"), unsafe_allow_html=True)
        options = {"memory": "Rebuild in memory from children.json (no key)"}
        if info["store"] == "pinecone":
            options = {"pinecone": f"Notebook 1's Pinecone index ({info['namespace']})", **options}
        target = st.radio("Query from", list(options), format_func=lambda k: options[k], horizontal=True,
                          key="nd_kb_target")
        reason = "" if target == "memory" or ctx.has_secret("pinecone") else "Add your Pinecone key in section 2."
        run_step("Load knowledge base", "nd_kb_load",
                 "Embeds the saved children in memory." if target == "memory" else
                 "Attaches read-only to the namespace and checks its vector count.",
                 partial(load_knowledge_base, ctx, folder.strip(), load_embedder(), target == "pinecone"), reason)
        if ctx.kb and ctx.vector_store is not None:
            if st.button("Ask a question → Evidence Console", type="primary", key="nd_kb_go"):
                st.switch_page(st.session_state["_nd_pages"]["evidence"])


# ---------------------------------------------------------------- start
def _start_section(ctx) -> None:
    ready = ctx.corpus is not None and ctx.corpus.ok
    cols = st.columns([1, 3], vertical_alignment="center")
    if cols[0].button("Start building →", type="primary", disabled=not ready, key="nd_start",
                      width="stretch"):
        st.switch_page(st.session_state["_nd_pages"]["corpus"])
    missing = [KEY_LABELS[n] for n in ("llama_cloud", "pinecone") if not ctx.has_secret(n)]
    if not ready:
        cols[1].caption("Check the data folder first.")
    elif missing:
        cols[1].caption("You can start now. Without " + " and ".join(missing)
                        + ", the stages that need them are marked not run.")
