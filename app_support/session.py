"""Per-session context: keys, data folder and workspace (architecture decisions D4, D5).

Security rules enforced here:
* Keys live only in this object, which lives only in one browser tab's st.session_state.
* Keys are pydantic SecretStr: repr/str/logging show '**********', never the value.
* Nothing in this module writes keys to disk, environment variables, logs or caches.
* forget_keys() drops keys and clients and deletes the session workspace.

The functions take any MutableMapping, so tests can pass a plain dict instead of
st.session_state and check isolation between two sessions.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import shutil
import tempfile
import time
import uuid
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from nimbus import config
from nimbus.discovery import CorpusReport

from .key_checks import KeyCheck

log = logging.getLogger("nimbus.session")

STATE_KEY = "_nimbus_ctx"

# name -> label shown in the UI
KEY_LABELS: dict[str, str] = {
    "pinecone": "Pinecone",
    "llama_cloud": "LlamaCloud",
    "llm": "OpenRouter (LLM)",
}
REQUIRED_FOR: dict[str, str] = {
    "pinecone": "Index build and live retrieval (stages 14-15)",
    "llama_cloud": "LlamaParse comparison, batch parse, LlamaExtract (stages 3, 4, 8)",
    "llm": "LLM enrichment and optional cited answers (stage 10). Optional: extractive fallback without it",
}


def default_runs_root() -> Path:
    env = os.environ.get("NIMBUS_RUNS_DIR")
    if env:
        return Path(env)
    if Path("/content").is_dir():  # Google Colab local disk
        return Path("/content/nimbus_runs")
    return Path(tempfile.gettempdir()) / "nimbus_runs"


def default_data_dir() -> str:
    return os.environ.get("DATA_DIR") or config.COLAB_DATA_DIR


@dataclass
class SessionContext:
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: float = field(default_factory=time.time)
    data_dir: str = field(default_factory=default_data_dir)
    corpus: CorpusReport | None = None
    # Result of the local core build (nimbus.pipeline.CoreRun). Holds no secrets.
    core_run: Any = field(default=None, repr=False)
    core_out_dir: Path | None = None
    trust_overrides: dict = field(default_factory=dict)   # reviewer decisions, applied on the next build
    # M3 cloud results (document-derived text only; never keys). Applied on the next build.
    llamaparse_pages: dict = field(default_factory=dict, repr=False)      # source_path -> ParseResult
    llamaextract_metadata: dict = field(default_factory=dict, repr=False)  # source_path -> SourceMetadata
    parser_choice: dict = field(default_factory=dict)      # document group -> "pypdf" | "llamaparse"
    llm_enrichment: Any = field(default=None, repr=False)  # EnrichmentReport of the last LLM run
    usage: Any = field(default=None, repr=False)           # nimbus.adapters.base.UsageMeter
    # M4 index and retrieval. vector_store is this session's store object (in-memory, or a Pinecone
    # client built from this session's key); index_records are the children/parents reloaded from disk.
    vector_store: Any = field(default=None, repr=False)
    index_report: Any = field(default=None, repr=False)
    index_records: Any = field(default=None, repr=False)   # (parents, children) as reloaded from disk
    retrieval_log: list = field(default_factory=list, repr=False)   # recent bundles (no secrets)
    evaluation: Any = field(default=None, repr=False)      # last 50-question run: results, info, studies
    eval_history: list = field(default_factory=list, repr=False)    # one summary per evaluation run
    # Query mode (notebook 2): a knowledge base saved by notebook 1. kb is its knowledge_base.json (no keys);
    # index_namespace is where its vectors are queried (notebook 1's Pinecone namespace, or this session's
    # own namespace when the vectors were rebuilt in memory).
    kb: Any = field(default=None, repr=False)
    index_namespace: str | None = None
    llm_base_url: str = config.DEFAULT_LLM_BASE_URL
    llm_model: str = config.DEFAULT_LLM_MODEL
    runs_root: Path = field(default_factory=default_runs_root)
    _secrets: dict[str, SecretStr] = field(default_factory=dict, repr=False)
    key_status: dict[str, KeyCheck] = field(default_factory=dict)
    # Provider clients are built lazily per session and never cached globally.
    clients: dict[str, Any] = field(default_factory=dict, repr=False)

    # ---- identity -------------------------------------------------------
    @property
    def short_id(self) -> str:
        return self.session_id[:8]

    @property
    def namespace(self) -> str:
        return f"{config.NAMESPACE_PREFIX}{self.short_id}"

    @property
    def query_namespace(self) -> str:
        """Namespace retrieval reads from: a loaded knowledge base's, otherwise this session's own."""
        return self.index_namespace or self.namespace

    @property
    def workspace(self) -> Path:
        path = self.runs_root / self.session_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    # ---- secrets ----------------------------------------------------------
    def set_secret(self, name: str, value: str | None) -> bool:
        """Store a key for this session. Blank input leaves an existing key unchanged."""
        if name not in KEY_LABELS:
            raise KeyError(f"unknown key name: {name}")
        value = (value or "").strip()
        if not value:
            return False
        self._secrets[name] = SecretStr(value)
        self.key_status.pop(name, None)
        self.clients.pop(name, None)
        log.info("key set for %s in session %s", name, self.short_id)
        return True

    def has_secret(self, name: str) -> bool:
        return name in self._secrets

    def reveal(self, name: str) -> str:
        """Return the raw key for an outgoing API call. Never display or log the result."""
        return self._secrets[name].get_secret_value()

    def masked(self, name: str) -> str:
        from .redaction import mask

        return mask(self.reveal(name)) if self.has_secret(name) else "not set"

    def secret_values(self) -> list[str]:
        """Raw values, only for redacting them out of provider error messages."""
        return [s.get_secret_value() for s in self._secrets.values()]

    def forget_keys(self) -> None:
        """Drop keys, clients and key status, and delete this session's workspace."""
        self._secrets.clear()
        self.clients.clear()
        self.key_status.clear()
        target = self.runs_root / self.session_id
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        log.info("keys and workspace cleared for session %s", self.short_id)

    def __getstate__(self) -> dict:
        # Refuse to be pickled with keys inside (e.g. by an accidental cache).
        raise TypeError("SessionContext holds secrets and must not be serialised")


def get_context(state: MutableMapping) -> SessionContext:
    """Return this session's context, creating it on first use."""
    ctx = state.get(STATE_KEY)
    if isinstance(ctx, SessionContext):
        return ctx
    if type(ctx).__name__ == "SessionContext" and hasattr(ctx, "__dict__"):
        # Same session, but Streamlit reloaded this module after a source change, so the stored object
        # belongs to the previous class. Carry its fields over instead of silently starting a new session.
        fresh = SessionContext()
        names = {f.name for f in dataclasses.fields(SessionContext)}
        for name, value in vars(ctx).items():
            if name in names:
                object.__setattr__(fresh, name, value)
        state[STATE_KEY] = fresh
        log.info("session %s carried over after a code reload", fresh.short_id)
        return fresh
    ctx = SessionContext()
    state[STATE_KEY] = ctx
    log.info("new session %s", ctx.short_id)
    return ctx


def end_session(state: MutableMapping) -> None:
    """Forget keys and start over with a fresh session id and namespace."""
    ctx = state.get(STATE_KEY)
    if isinstance(ctx, SessionContext):
        ctx.forget_keys()
    state.pop(STATE_KEY, None)
