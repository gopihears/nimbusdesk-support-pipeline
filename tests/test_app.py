import hashlib

from streamlit.testing.v1 import AppTest

KEY = "pcsk_apptest_0123456789abcdef"


def run_app(monkeypatch, data_dir, **env):
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return AppTest.from_file("../app.py", default_timeout=60).run()


def page_text(at) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [str(e.value) for kind in (at.error, at.warning, at.info, at.success) for e in kind]
    return "\n".join(parts)


def test_setup_renders_and_checks_folder(monkeypatch, small_corpus):
    import nimbus.config as cfg

    monkeypatch.setattr(cfg, "EXPECTED_PDFS_PER_FOLDER", {f: 2 for f in
                        ("access_policies", "service_agreements", "support_guides", "internal_memos")})
    at = run_app(monkeypatch, small_corpus)
    assert not at.exception
    assert at.title[0].value == "Session Setup"
    assert at.button(key="nd_start").disabled
    at.button(key="nd_check_folder").click().run()
    assert not at.exception
    assert at.session_state["_nimbus_ctx"].corpus.ok
    assert not at.button(key="nd_start").disabled


def test_saved_key_is_never_echoed(monkeypatch, small_corpus):
    import app_support.key_checks as kc

    monkeypatch.setattr(kc, "check_pinecone", lambda key, client=None: kc.KeyCheck(ok=True, status="valid",
                                                                                    detail="ok"))
    at = run_app(monkeypatch, small_corpus)
    box = next(t for t in at.text_input if t.label == "Pinecone")
    box.input(KEY)
    at.button[[b.label for b in at.button].index("Save and check keys")].click().run()
    assert not at.exception
    ctx = at.session_state["_nimbus_ctx"]
    assert ctx.has_secret("pinecone")
    assert next(t for t in at.text_input if t.label == "Pinecone").value == ""  # input cleared
    assert all(t.value != KEY for t in at.text_input)
    assert KEY not in page_text(at)
    assert "pcsk••••cdef" in page_text(at)
    at.button(key="nd_forget").click().run()
    assert not at.session_state["_nimbus_ctx"].has_secret("pinecone")


def test_passphrase_gate(monkeypatch, small_corpus):
    at = run_app(monkeypatch, small_corpus,
                 NIMBUS_PASSPHRASE_SHA256=hashlib.sha256(b"open sesame").hexdigest())
    assert at.title[0].value == "NimbusDesk Studio" and len(at.text_input) == 1
    at.text_input[0].input("wrong")
    at.button[0].click().run()
    assert at.error
    at.text_input[0].input("open sesame")
    at.button[0].click().run()
    assert at.title[0].value == "Session Setup"


def _screen_app(view: str) -> None:
    import importlib

    import streamlit as st

    from app_support.session import get_context
    from nimbus.discovery import validate_corpus

    ctx = get_context(st.session_state)
    if ctx.corpus is None:
        ctx.data_dir = st.session_state["_test_root"]
        ctx.corpus = validate_corpus(ctx.data_dir, {})
    importlib.import_module(f"views.{view}").render()


def test_trust_gate_screen_builds_core(tmp_path):
    import json

    from nimbus.embedding import HashEmbedder
    from tests.helpers import page, write_text_pdf
    from views import core_build

    root = tmp_path / "pack"
    (root / "memos").mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({"groups": [{
        "group_id": "memos", "folder": "memos", "document_type": "memo",
        "parsing": {"parser": "pypdf"}, "chunking": {"parent_unit": "document"}}]}), encoding="utf-8")
    for name, status in (("good.pdf", "Approved"), ("bad.pdf", "Draft - not approved")):
        write_text_pdf(root / "memos" / name, [page(1, "1.1 Purpose\nRouting guidance for support staff.",
                                                     status=status, doc_type="memo"),
                                                page(2, "2.1 More\nEscalate with the case reference.",
                                                     status=status, doc_type="memo")])
    core_build._load_embedder.clear()
    import nimbus.embedding as emb
    original = emb.default_embedder
    emb.default_embedder = lambda: HashEmbedder()
    core_build.default_embedder = emb.default_embedder
    try:
        at = AppTest.from_function(_screen_app, args=("trust_gate",), default_timeout=120)
        at.session_state["_test_root"] = str(root)
        at.run()
        assert not at.exception
        at.button(key="nd_build_trust").click().run()
        assert not at.exception
        values = {m.label: m.value for m in at.metric}
        assert values["Accepted"] == "1" and values["Quarantined"] == "1"
    finally:
        emb.default_embedder = original
        core_build.default_embedder = original
        core_build._load_embedder.clear()
