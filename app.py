"""NimbusDesk Knowledge Studio: entry point.

Run locally:   streamlit run app.py
Run in Colab:  notebook/01_build_knowledge_base.ipynb builds the knowledge base; notebook/02_query_ui.ipynb
               starts this app on it and opens a tunnel.
"""

from __future__ import annotations

import streamlit as st

from app_support.access import check_passphrase, gate_enabled
from app_support.redaction import install_logging
from app_support.session import get_context
from app_support.stages import STAGES
from app_support.ui.components import inject_theme, sidebar_session_card, sidebar_stepper
from views import session_setup
from views.stage_page import make_page

st.set_page_config(page_title="NimbusDesk Studio", page_icon=":material/hub:", layout="wide")
install_logging()
inject_theme()


def _passphrase_gate() -> None:
    st.title("NimbusDesk Studio")
    with st.form("nd_gate", clear_on_submit=True):
        phrase = st.text_input("Passphrase", type="password", autocomplete="off")
        if st.form_submit_button("Enter", type="primary"):
            if check_passphrase(phrase):
                st.session_state["_nd_unlocked"] = True
                st.rerun()
            st.error("That passphrase is not correct.")
    st.stop()


if gate_enabled() and not st.session_state.get("_nd_unlocked"):
    _passphrase_gate()

ctx = get_context(st.session_state)

setup_page = st.Page(session_setup.render, title="Session Setup", icon=":material/key:",
                     url_path="setup", default=True)
pages = {"setup": setup_page}
sections: dict[str, list] = {"Start": [setup_page], "Build": [], "Use": [], "Observe": []}
for stage in STAGES:
    page = st.Page(make_page(stage), title=stage.title, icon=stage.icon, url_path=stage.slug)
    pages[stage.slug] = page
    sections[stage.section].append(page)
st.session_state["_nd_pages"] = pages  # page objects only (no secrets), used by st.switch_page

nav = st.navigation(sections, expanded=True)  # all 16 stages visible, no "View more"
nav.run()

# Drawn after the page so the card and stepper reflect what the page just did
# (e.g. a folder check), instead of lagging one rerun behind.
with st.sidebar:
    ctx = get_context(st.session_state)  # the page may have replaced it (Forget keys)
    st.markdown("### NimbusDesk Studio")
    sidebar_session_card(ctx)
    sidebar_stepper(ctx)
