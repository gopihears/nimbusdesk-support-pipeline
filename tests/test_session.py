import pickle

import pytest

from app_support.session import STATE_KEY, SessionContext, end_session, get_context

KEY = "pcsk_abcdefghijklmnop1234567890"


def test_sessions_are_isolated():
    a, b = {}, {}
    ca, cb = get_context(a), get_context(b)
    ca.set_secret("pinecone", KEY)
    assert ca.has_secret("pinecone") and not cb.has_secret("pinecone")
    assert ca.session_id != cb.session_id and ca.namespace != cb.namespace
    assert ca.namespace.startswith("nimbus-") and len(ca.namespace) == len("nimbus-") + 8
    assert get_context(a) is ca


def test_secret_never_in_repr_or_str():
    ctx = SessionContext()
    ctx.set_secret("pinecone", KEY)
    assert KEY not in repr(ctx) and KEY not in str(ctx.__dict__)
    assert ctx.masked("pinecone") == "pcsk••••7890"
    assert ctx.reveal("pinecone") == KEY


def test_blank_input_keeps_existing_key():
    ctx = SessionContext()
    ctx.set_secret("llm", "sk-or-v1-abcdefghijklmnop")
    assert ctx.set_secret("llm", "   ") is False
    assert ctx.has_secret("llm")


def test_unknown_key_name_rejected():
    with pytest.raises(KeyError):
        SessionContext().set_secret("openai", "x")


def test_forget_keys_wipes_keys_clients_and_workspace():
    ctx = SessionContext()
    ctx.set_secret("pinecone", KEY)
    ctx.clients["pinecone"] = object()
    (ctx.workspace / "f.txt").write_text("x")
    ctx.forget_keys()
    assert not ctx.has_secret("pinecone") and not ctx.clients
    assert not (ctx.runs_root / ctx.session_id).exists()


def test_end_session_gives_new_identity():
    state = {}
    old = get_context(state)
    old.set_secret("pinecone", KEY)
    end_session(state)
    assert STATE_KEY not in state
    new = get_context(state)
    assert new.session_id != old.session_id and not new.has_secret("pinecone")


def test_context_refuses_pickling():
    ctx = SessionContext()
    ctx.set_secret("pinecone", KEY)
    with pytest.raises(TypeError):
        pickle.dumps(ctx)


def test_context_survives_a_module_reload():
    """Streamlit reloads edited modules; the stored context then has a stale class. Keep the session."""
    import dataclasses

    from app_support.session import STATE_KEY, SessionContext, get_context

    stale_cls = dataclasses.make_dataclass("SessionContext", [("session_id", str), ("data_dir", str),
                                                              ("trust_overrides", dict)])
    stale = stale_cls(session_id="abc12345" * 4, data_dir="/data", trust_overrides={"x.pdf": {"verdict": "accepted"}})
    state = {STATE_KEY: stale}
    ctx = get_context(state)
    assert isinstance(ctx, SessionContext) and state[STATE_KEY] is ctx
    assert ctx.session_id == stale.session_id and ctx.data_dir == "/data"
    assert ctx.trust_overrides == {"x.pdf": {"verdict": "accepted"}}
    assert get_context({STATE_KEY: object()}).session_id != stale.session_id   # unrelated object: new session
