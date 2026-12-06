"""Evaluation studies (plan 6.6): unfiltered vs filtered, a top_k sweep, chunking methods compared on
the same questions, and the live-vs-offline parity check. Scoring always goes through
nimbus.evaluation, the only module that reads the answer key.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from .chunking import fixed_spans, overlapping_spans, recursive_spans
from .cleaning import clean_for_search
from .embedding import Embedder
from .evaluation import QuestionResult, evaluate, load_questions, summary
from .indexing import InMemoryStore, index_children
from .models import ChildRecord
from .retrieval import Retriever

Progress = Callable[[str, float], None]
METHODS: dict[str, Callable[[str], list[tuple[int, int]]]] = {
    "fixed": lambda t: fixed_spans(t, 600),
    "overlapping": lambda t: overlapping_spans(t, 600, 100),
    "recursive": lambda t: recursive_spans(t, 600, 100),
}


def unfiltered_study(results: list[QuestionResult]) -> list[dict]:
    """How often similarity alone (no filter) puts another edition, plan, region or product in the top-k."""
    rows = [r for r in results if r.baseline_out_of_scope is not None]
    hurt = [r for r in rows if r.baseline_out_of_scope]
    total = sum(r.baseline_out_of_scope or 0 for r in rows)
    return [{"questions compared": len(rows), "with ≥1 out-of-scope passage unfiltered": len(hurt),
             "out-of-scope passages unfiltered": total,
             "out-of-scope passages with filters": sum(not r.applicability_ok for r in results)}]


def top_k_sweep(root: Path, retriever: Retriever, held: set[str], ks=(3, 5, 10),
                progress: Progress | None = None) -> list[dict]:
    rows = []
    for i, k in enumerate(ks):
        if progress:
            progress(f"top_k = {k}", i / len(ks))
        s = summary(evaluate(root, retriever, held, top_k=k))
        rows.append({"top_k": k, "passed": f"{s['passed']}/{s['questions']}", "evidence recall": s["evidence_recall"],
                     "quote recall": s["quote_recall"], "applicability": s["applicability_precision"],
                     "MRR": s["mrr"]})
    return rows


def rechunk(run, method: str) -> list[ChildRecord]:
    """Re-cut every saved parent with a comparison method. Parents, labels and pages are kept exactly:
    each new child takes its page range from its own character span, like the chosen method."""
    split = METHODS[method]
    first: dict[str, ChildRecord] = {}
    for c in run.children:
        first.setdefault(c.parent_id, c)
    out: list[ChildRecord] = []
    for p in run.parents:
        template = first.get(p.parent_id)
        layout = run.layout(p.source_path) if template is not None else None
        if template is None or layout is None:
            continue
        n = 0
        for seg in p.segments:
            text = layout.text[seg.start:seg.end]
            for a, b in split(text):
                start, end = seg.start + a, seg.start + b
                original = layout.text[start:end].strip()
                if not original:
                    continue
                page, page_end = layout.page_range(start, end)
                n += 1
                out.append(template.model_copy(update={
                    "chunk_id": f"{p.parent_id}-{method[:3]}{n:03d}", "start": start, "end": end, "page": page,
                    "page_end": page_end, "original_text": original,
                    "search_text": clean_for_search(layout.strip_headers(start, end)).text or original,
                    "token_count": len(original.split()), "chunk_method": method, "table_header": None}))
    return out


def chunking_study(root: Path, run, embedder: Embedder, held: set[str], top_k: int = 5,
                   methods=("fixed", "overlapping", "recursive"), progress: Progress | None = None) -> list[dict]:
    """Same questions, same filters, same retriever; only the children change."""
    variants = [("semantic (chosen)", run.children)] + [(m, None) for m in methods]
    rows = []
    for i, (name, children) in enumerate(variants):
        if progress:
            progress(f"Chunking method: {name}", i / len(variants))
        children = children if children is not None else rechunk(run, name)
        store = InMemoryStore()
        report = index_children(children, embedder, store, "study", held)
        dropped = {msg.split(":")[0] for msg in report.problems}
        if dropped:     # e.g. a fixed-size cut holding only punctuation embeds to an all-zero vector
            children = [c for c in children if c.chunk_id not in dropped]
            index_children(children, embedder, store, "study", held)
        r = Retriever(store, embedder, children, run.parents, "study", top_k)
        s = summary(evaluate(root, r, held, top_k=top_k))
        rows.append({"method": name, "children": len(children), "dropped (unembeddable)": len(dropped),
                     "passed": f"{s['passed']}/{s['questions']}",
                     "evidence recall": s["evidence_recall"], "quote recall": s["quote_recall"],
                     "applicability": s["applicability_precision"], "MRR": s["mrr"]})
    return rows


def parity(root: Path, live: Retriever, offline: Retriever, top_k: int = 5,
           progress: Progress | None = None) -> list[dict]:
    """Live (Pinecone) top-k ids against the exact in-memory store for every question. Scores that tie
    can swap places, so the overlap is reported as well as exact equality."""
    rows = []
    questions = load_questions(root)
    for i, q in enumerate(questions):
        if progress:
            progress(f"{q['id']}", i / max(1, len(questions)))
        a = live.retrieve(q["question"], q["context"], top_k=top_k)
        b = offline.retrieve(q["question"], q["context"], top_k=top_k)
        ids_a, ids_b = [h.chunk_id for h in a.hits], [h.chunk_id for h in b.hits]
        same = set(ids_a) == set(ids_b)
        rows.append({"question_id": q["id"], "status live": a.status, "status offline": b.status,
                     "same ids": same, "overlap": f"{len(set(ids_a) & set(ids_b))}/{max(len(ids_a), len(ids_b))}"})
    return rows
