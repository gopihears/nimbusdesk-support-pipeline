"""Run all 50 questions on saved records and write a per-question log (docs/eval_log_50.md).

For every failure it shows which child holds each expected quote and how the dense, BM25 and per-part
BM25 rankers placed it inside the applied filter. It opens the answer key only after retrieval, like
nimbus/evaluation.py, and is a diagnostic: nothing in retrieval reads its output.

    python tools/eval_log.py <pack folder> <records folder, e.g. submission> <out.md> [top_k]
"""
import json
import sys
from pathlib import Path

from nimbus.embedding import default_embedder
from nimbus.evaluation import _load_key, _norm, evaluate, gates, load_questions, summary
from nimbus.indexing import InMemoryStore, index_children, matches_filter
from nimbus.pipeline import load_records
from nimbus.retrieval import Retriever, aspects

ROOT = Path(sys.argv[1])
RECORDS = Path(sys.argv[2])
OUT = Path(sys.argv[3])
TOP_K = int(sys.argv[4]) if len(sys.argv) > 4 else 5

parents, children = load_records(RECORDS)
held = set(json.loads((RECORDS / "knowledge_base.json").read_text("utf-8"))["held_sources"])
emb = default_embedder()
store = InMemoryStore()
index_children(children, emb, store, "ns", held)
r = Retriever(store, emb, children, parents, "ns", TOP_K)
res = evaluate(ROOT, r, held, top_k=TOP_K)
sm = summary(res)
key = _load_key(ROOT)
qs = {q["id"]: q for q in load_questions(ROOT)}
by_id = {c.chunk_id: c for c in children}

lines = [f"# 50-question log (top_k {TOP_K}, embedder {emb.name})", "", "```", json.dumps(sm), "```", ""]
for g in gates(res, None):
    lines.append(f"- {'MET' if g.ok else 'MISS'} {g.name}: {g.actual} (target {g.target})")
lines.append("")
for x in res:
    q = qs[x.question_id]
    b = r.retrieve(q["question"], q["context"], top_k=TOP_K)
    lines += [f"## {x.question_id} {'PASS' if x.passed else 'FAIL'} ({x.brief_id or '-'}) {x.actual_status}",
              f"Q: {q['question']}", f"context: `{json.dumps(q['context'])}`", f"expected: {x.expected_behavior}",
              f"why: {x.explanation}"]
    for s in b.searches:
        lines.append(f"- search [{s.label}] status {s.status} filter `{json.dumps(s.flt)}`")
        for h in s.hits:
            m = h.metadata
            txt = (h.child.original_text if h.child else "")[:140].replace("\n", " | ")
            lines.append(f"  - #{h.rank} {h.score:.3f} {m['source_file']} p{m['page']}-{m['page_end']} "
                         f"{h.chunk_id} :: {txt}")
    if not x.passed:
        lines.append("- **diagnosis**")
        vec = [float(v) for v in emb.encode([q["question"]])[0]]
        for e in key[x.question_id].get("evidence", []):
            nq = _norm(e["quote"])
            holders = [c for c in children if c.source_path == e["source_file"] and nq in _norm(c.original_text)]
            pholders = [p for p in parents if p.source_path == e["source_file"] and nq in _norm(p.original_text)]
            lines.append(f"  - quote '{e['quote']}' ({e['source_file']} p{e['pages']}): "
                         f"children {[c.chunk_id for c in holders]} parents {[p.parent_id for p in pholders]}")
            for s in b.searches:
                in_scope = [cid for cid, meta in r._meta.items() if matches_filter(meta, s.flt)]
                if not any(c.chunk_id in in_scope for c in holders):
                    continue
                dense = store.query(vec, len(in_scope), s.flt, "ns")
                drank = {m.id: i + 1 for i, m in enumerate(dense)}
                terms = r._query_terms(q["question"], s.scope, q["context"])
                lex = sorted(in_scope, key=lambda c: -r.lexical.score(terms, c))
                lrank = {c: i + 1 for i, c in enumerate(lex)}
                parts = [r._query_terms(a, s.scope, q["context"]) for a in aspects(q["question"])]
                for c in holders:
                    if c.chunk_id not in in_scope:
                        continue
                    arank = []
                    for t in parts:
                        if t:
                            o = sorted(in_scope, key=lambda cid: -r.lexical.score(t, cid))
                            arank.append((" ".join(t), o.index(c.chunk_id) + 1))
                    lines.append(f"    - [{s.label}] {c.chunk_id} ({len(in_scope)} in scope): "
                                 f"dense #{drank.get(c.chunk_id)} bm25 #{lrank[c.chunk_id]} terms {terms}; "
                                 f"per-aspect bm25 {arank}; "
                                 f"text: {c.original_text[:160]!r}; search_text: {c.search_text[:160]!r}")
    lines.append("")
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(json.dumps(sm))
print("failed:", [x.question_id for x in res if not x.passed])
