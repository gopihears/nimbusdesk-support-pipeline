"""Hand-off between the two Colab notebooks.

Notebook 1 (build) saves parents.json, children.json, quarantine.json and knowledge_base.json, a small
description of the index it built: store, index name, namespace, embedding model, vector count and run id.
It never holds keys. Notebook 2 starts the app with NIMBUS_KB_DIR pointing at that folder; the app loads the
saved records and either attaches to notebook 1's Pinecone namespace (read only, with this session's own
key) or rebuilds the same vectors in memory from the saved children. Nothing is parsed or re-chunked, and
nothing is written back into the knowledge-base folder.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from nimbus import config
from nimbus.indexing import IndexReport

KB_FILE = "knowledge_base.json"
KB_ENV = "NIMBUS_KB_DIR"
REQUIRED = ("parents.json", "children.json", "quarantine.json", KB_FILE)


def kb_namespace(run_id: str) -> str:
    """Stable namespace for a knowledge base, so notebook 2 can find what notebook 1 built."""
    return f"{config.NAMESPACE_PREFIX}kb-{run_id}"


def write_kb_manifest(out_dir: Path, *, run_id: str, report: IndexReport, embedder_name: str,
                      held: set[str]) -> Path:
    info = {
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_id": run_id,
        "store": report.store,
        "index_name": config.PINECONE_INDEX_NAME if report.store == "pinecone" else None,
        "namespace": report.namespace,
        "metric": config.PINECONE_METRIC,
        "embedding_model": config.EMBEDDING_MODEL,
        "embedder_used": embedder_name,
        "dimension": config.EMBEDDING_DIM,
        "vectors": report.count,
        "children": report.expected,
        "reconciled": report.reconciled,
        "held_sources": sorted(held),
    }
    path = Path(out_dir) / KB_FILE
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return path


def kb_dir_from_env() -> str:
    return os.environ.get(KB_ENV, "").strip()


def read_kb(folder: Path | str) -> tuple[dict | None, list[str]]:
    """(knowledge_base.json, problems). Problems name missing files; the folder is only read."""
    folder = Path(folder)
    missing = [name for name in REQUIRED if not (folder / name).is_file()]
    if missing:
        return None, [f"missing {name}" for name in missing]
    try:
        return json.loads((folder / KB_FILE).read_text("utf-8")), []
    except ValueError as exc:
        return None, [f"{KB_FILE} is not valid JSON: {exc}"]


class SharedVectorEmbedder:
    """Wraps the shared embedder with a process-wide cache of passage vectors.

    On a hosted app every visitor loads the same saved knowledge base; without this each session would
    re-encode all children (minutes on a small CPU). Each session still builds its own in-memory index
    under its own namespace; only the vectors of the saved passages are shared. No secrets are involved.
    """

    _cache: dict[tuple[str, str], np.ndarray] = {}
    _lock = threading.Lock()

    def __init__(self, inner) -> None:
        self._inner = inner
        self.name = inner.name
        self.dimension = inner.dimension

    def count_tokens(self, text: str) -> int:
        return self._inner.count_tokens(text)

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        with self._lock:   # concurrent first loads wait for one encoding instead of repeating it
            missing = [t for t in dict.fromkeys(texts) if (self.name, t) not in self._cache]
            if missing:
                for text, vector in zip(missing, self._inner.encode(missing), strict=True):
                    self._cache[(self.name, text)] = vector
            return np.stack([self._cache[(self.name, t)] for t in texts])


def held_sources(ctx) -> set[str]:
    """Documents that must never be retrieved: from this session's build, or from the loaded knowledge base."""
    if ctx.core_run is not None:
        return {a.source_path for a in ctx.core_run.held}
    return set(ctx.kb.get("held_sources", [])) if ctx.kb else set()


def load_knowledge_base(ctx, folder: Path | str, embedder, use_pinecone: bool,
                        progress: Callable[[str, float], None] | None = None):
    """Attach this session to a saved knowledge base. Returns a StepResult."""
    from nimbus.indexing import InMemoryStore, index_children
    from nimbus.pipeline import load_records

    from .cloud import StepResult, clean, make_store

    folder = Path(folder)
    info, problems = read_kb(folder)
    if info is None:
        return StepResult(False, "Not a knowledge-base folder from notebook 1: " + "; ".join(problems))
    if info.get("dimension") != embedder.dimension:
        return StepResult(False, f"The knowledge base uses {info.get('dimension')}-d vectors; this app's embedder "
                                 f"gives {embedder.dimension}.")
    parents, children = load_records(folder)
    held = set(info.get("held_sources", []))
    if any(c.source_path in held for c in children):
        return StepResult(False, "The saved children include a quarantined document; refusing to load.")
    ctx.kb = {**info, "folder": str(folder)}
    try:
        if use_pinecone:
            if info.get("store") != "pinecone":
                return StepResult(False, "Notebook 1 did not build a Pinecone index; load it in memory instead.")
            if not ctx.has_secret("pinecone"):
                return StepResult(False, "Add your Pinecone key above to query notebook 1's index.")
            store = make_store(ctx, "pinecone")
            namespace = info["namespace"]
            report = IndexReport(namespace=namespace, store="pinecone", expected=len({c.chunk_id for c in children}))
            report.count = store.count(namespace)
            if report.count != report.expected:
                report.problems.append(f"namespace {namespace} holds {report.count} vectors; the saved records "
                                       f"have {report.expected}")
        else:
            store = InMemoryStore()
            namespace = ctx.namespace
            report = index_children(children, SharedVectorEmbedder(embedder), store, namespace, held,
                                    progress=progress)
    except Exception as exc:  # provider errors: redact and report
        ctx.kb = None
        return StepResult(False, f"Could not load the knowledge base: {clean(ctx, exc)}")
    ctx.vector_store, ctx.index_report, ctx.index_records = store, report, (parents, children)
    ctx.index_namespace = namespace
    where = f"Pinecone namespace {namespace}" if use_pinecone else "an in-memory index rebuilt from children.json"
    if not report.reconciled:
        return StepResult(False, "Loaded, but not reconciled: " + "; ".join(report.problems[:3]))
    return StepResult(True, f"Knowledge base {info['run_id'][:8]} loaded: {len(children)} children, "
                            f"{len(parents)} parents, queried from {where}.")
