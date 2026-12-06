"""Stages 12-15: package saved children as vectors, upsert them to a store, reconcile counts.

Two stores behind one protocol (decision D5):
* InMemoryStore: exact cosine search with the same filter language as Pinecone. Used offline, in
  tests and for the evaluation's parity check.
* PineconeStore: the serverless index, one namespace per session. The key is passed in by the
  app for one action and kept only inside the client object that the session owns.

Vector metadata is flat and null-free (Pinecone rejects nulls): missing labels are simply absent,
so a filter on a missing label never matches. Lists of strings are allowed.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from . import config
from .embedding import Embedder
from .models import ChildRecord

Progress = Callable[[str, float], None]
FILTER_FIELDS = ("document_type", "effective_year", "region", "plan", "product", "product_version", "error_code",
                 "approval_status", "document_version")
MAX_TEXT = 3000          # characters of original_text kept in metadata (Pinecone allows 40 KB per vector)


# ----------------------------------------------------------------------------- packaging
def vector_metadata(child: ChildRecord) -> dict:
    meta = {
        "chunk_id": child.chunk_id, "parent_id": child.parent_id, "document_id": child.document_id,
        "source_path": child.source_path, "source_file": child.source_file, "section": child.section,
        "page": child.page, "page_end": child.page_end, "parser_used": child.parser_used,
        "chunk_method": child.chunk_method, "original_text": child.original_text[:MAX_TEXT],
        "search_text": child.search_text[:MAX_TEXT], "title": child.enrichment.title,
        "summary": child.enrichment.summary, "keywords": list(child.enrichment.keywords),
        "questions": list(child.enrichment.questions), "enrichment_mode": child.enrichment.mode,
    }
    for name in FILTER_FIELDS:
        value = getattr(child.metadata, name)
        if value is not None:
            meta[name] = value
    return {k: v for k, v in meta.items() if v is not None}


def build_vectors(children: list[ChildRecord], embedder: Embedder, batch: int = 64,
                  progress: Progress | None = None) -> list[dict]:
    """Embed search_text (the cleaned copy) and package {"id", "values", "metadata"}."""
    out: list[dict] = []
    for start in range(0, len(children), batch):
        part = children[start:start + batch]
        if progress:
            progress(f"Embedding children {start + 1}-{start + len(part)} of {len(children)}",
                     start / max(1, len(children)))
        values = embedder.encode([c.search_text for c in part])
        for child, vector in zip(part, values, strict=True):
            out.append({"id": child.chunk_id, "values": [float(x) for x in vector], "metadata": vector_metadata(child)})
    return out


def validate_vectors(vectors: list[dict], dimension: int = config.EMBEDDING_DIM) -> list[str]:
    """Problems that must block an upsert (empty list = fine)."""
    problems = []
    ids = [v["id"] for v in vectors]
    if len(ids) != len(set(ids)):
        problems.append("duplicate vector ids")
    for v in vectors:
        if len(v["values"]) != dimension:
            problems.append(f"{v['id']}: {len(v['values'])} dimensions, expected {dimension}")
        elif not any(v["values"]):
            problems.append(f"{v['id']}: all-zero vector")
        if any(val is None for val in v["metadata"].values()):
            problems.append(f"{v['id']}: null metadata value")
    return problems


# ----------------------------------------------------------------------------- filters
def matches_filter(meta: dict, flt: dict | None) -> bool:
    """Pinecone's filter semantics for the operators this app uses: $eq, $ne, $in, $nin, $and, $or."""
    if not flt:
        return True
    for key, cond in flt.items():
        if key == "$and":
            if not all(matches_filter(meta, c) for c in cond):
                return False
            continue
        if key == "$or":
            if not any(matches_filter(meta, c) for c in cond):
                return False
            continue
        if not isinstance(cond, dict):
            cond = {"$eq": cond}
        value, present = meta.get(key), key in meta
        for op, target in cond.items():
            if op == "$eq" and not (present and value == target):
                return False
            if op == "$ne" and present and value == target:
                return False
            if op == "$in" and not (present and value in target):
                return False
            if op == "$nin" and present and value in target:
                return False
    return True


# ----------------------------------------------------------------------------- stores
@dataclass
class Match:
    id: str
    score: float
    metadata: dict


class VectorStore(Protocol):
    name: str

    def upsert(self, vectors: list[dict], namespace: str) -> int: ...

    def query(self, vector: list[float], top_k: int, flt: dict | None, namespace: str) -> list[Match]: ...

    def count(self, namespace: str) -> int: ...

    def delete_namespace(self, namespace: str) -> None: ...


class InMemoryStore:
    name = "in-memory"

    def __init__(self) -> None:
        self._data: dict[str, dict[str, dict]] = {}

    def upsert(self, vectors: list[dict], namespace: str) -> int:
        space = self._data.setdefault(namespace, {})
        for v in vectors:
            space[v["id"]] = {"values": np.asarray(v["values"], dtype=np.float32), "metadata": dict(v["metadata"])}
        return len(vectors)

    def query(self, vector: list[float], top_k: int, flt: dict | None, namespace: str) -> list[Match]:
        q = np.asarray(vector, dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1.0)
        scored = []
        for vid, item in self._data.get(namespace, {}).items():
            if matches_filter(item["metadata"], flt):
                v = item["values"]
                scored.append((float(np.dot(q, v) / (np.linalg.norm(v) or 1.0)), vid, item["metadata"]))
        scored.sort(key=lambda t: (-t[0], t[1]))         # ties broken by id: deterministic
        return [Match(vid, score, meta) for score, vid, meta in scored[:top_k]]

    def count(self, namespace: str) -> int:
        return len(self._data.get(namespace, {}))

    def delete_namespace(self, namespace: str) -> None:
        self._data.pop(namespace, None)

    def ids(self, namespace: str) -> set[str]:
        return set(self._data.get(namespace, {}))


class PineconeStore:
    """Serverless Pinecone index (created on first use if missing). Namespaces isolate sessions."""

    name = "pinecone"

    def __init__(self, api_key: str, index_name: str = config.PINECONE_INDEX_NAME,
                 dimension: int = config.EMBEDDING_DIM, metric: str = config.PINECONE_METRIC,
                 cloud: str = config.PINECONE_CLOUD, region: str = config.PINECONE_REGION) -> None:
        from pinecone import Pinecone, ServerlessSpec

        self._pc = Pinecone(api_key=api_key)
        self.index_name = index_name
        if not self._pc.has_index(index_name):
            self._pc.create_index(name=index_name, dimension=dimension, metric=metric,
                                  spec=ServerlessSpec(cloud=cloud, region=region))
        description = self._pc.describe_index(index_name)
        found_metric = str(getattr(description.metric, "value", description.metric)).lower()
        if int(description.dimension or 0) != dimension or found_metric != metric:
            raise ValueError(f"Index {index_name} is {description.dimension}-d {description.metric}; "
                             f"this app needs {dimension}-d {metric}.")
        self._index = self._pc.Index(index_name)

    def upsert(self, vectors: list[dict], namespace: str) -> int:
        response = self._index.upsert(vectors=vectors, namespace=namespace, show_progress=False)
        return int(getattr(response, "upserted_count", len(vectors)) or len(vectors))

    def query(self, vector: list[float], top_k: int, flt: dict | None, namespace: str) -> list[Match]:
        result = self._index.query(vector=vector, top_k=top_k, filter=flt or None, namespace=namespace,
                                   include_metadata=True)
        return [Match(m.id, float(m.score), dict(m.metadata or {})) for m in result.matches]

    def count(self, namespace: str) -> int:
        stats = self._index.describe_index_stats()
        space = (stats.namespaces or {}).get(namespace)
        return int(space.vector_count) if space else 0

    def delete_namespace(self, namespace: str) -> None:
        try:
            self._index.delete(delete_all=True, namespace=namespace)
        except Exception as exc:  # noqa: BLE001 - deleting a namespace that does not exist is fine
            if "not found" not in str(exc).lower():
                raise


# ----------------------------------------------------------------------------- index build
@dataclass
class IndexReport:
    namespace: str
    store: str
    expected: int = 0
    upserted: int = 0
    batches: int = 0
    count: int = 0
    held_hits: int = 0                     # vectors found from non-accepted documents (must be 0)
    problems: list[str] = field(default_factory=list)
    seconds: dict[str, float] = field(default_factory=dict)

    @property
    def reconciled(self) -> bool:
        return not self.problems and self.count == self.expected and self.held_hits == 0


def index_children(children: list[ChildRecord], embedder: Embedder, store: VectorStore, namespace: str,
                   held_sources: set[str] | None = None, batch_size: int = 100, progress: Progress | None = None,
                   settle_seconds: float = 20.0, sleep: Callable[[float], None] = time.sleep) -> IndexReport:
    """Embed, validate, upsert in batches, then reconcile the namespace count with the children."""
    report = IndexReport(namespace=namespace, store=store.name, expected=len({c.chunk_id for c in children}))
    started = time.perf_counter()
    vectors = build_vectors(children, embedder, progress=lambda m, f: progress(m, 0.6 * f) if progress else None)
    report.seconds["embed"] = time.perf_counter() - started
    report.problems = validate_vectors(vectors, embedder.dimension)
    if held_sources:
        report.problems += [f"{v['id']}: from a document that is not accepted" for v in vectors
                            if v["metadata"]["source_path"] in held_sources]
    if report.problems:
        return report
    started = time.perf_counter()
    for start in range(0, len(vectors), batch_size):
        part = vectors[start:start + batch_size]
        if progress:
            progress(f"Upserting batch {start // batch_size + 1} ({len(part)} vectors)",
                     0.6 + 0.35 * start / max(1, len(vectors)))
        report.upserted += store.upsert(part, namespace)
        report.batches += 1
    report.seconds["upsert"] = time.perf_counter() - started
    waited = 0.0
    report.count = store.count(namespace)
    while report.count != report.expected and waited < settle_seconds:     # Pinecone counts settle shortly
        sleep(2.0)
        waited += 2.0
        report.count = store.count(namespace)
    if held_sources and vectors:
        probe = vectors[0]["values"]
        report.held_hits = len(store.query(probe, 5, {"source_path": {"$in": sorted(held_sources)}}, namespace))
    if progress:
        progress("Done", 1.0)
    return report
