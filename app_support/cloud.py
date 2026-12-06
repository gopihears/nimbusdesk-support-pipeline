"""App-side glue for the cloud steps (M3): builds clients from this session's keys at call time,
keeps the cache and the cost meter in the session workspace, and redacts every error message.

Rules (plan 3.3, 3.8):
* only documents the trust gate accepted are ever sent;
* a key is read with ctx.reveal() only to construct a client for one action and is not kept;
* results are cached under the session workspace by content hash, so reruns cost nothing;
* a missing key never raises: callers get a plain reason and the step is shown as "not run".

Tests replace the factories (make_parser, make_extractor, make_caller) with fakes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from nimbus.adapters.base import CloudError, JsonCache, Throttle, UsageMeter
from nimbus.adapters.llamacloud import (
    EXTRACT_CREDITS_PER_PAGE,
    LlamaExtractClient,
    LlamaParseClient,
    extract_many,
    parse_many,
)
from nimbus.adapters.llm import LangChainCaller, enrich_children

from .redaction import redact

Progress = Callable[[str, float], None]


# Factories: tests monkeypatch these to inject fakes.
def make_parser(ctx):
    return LlamaParseClient(ctx.reveal("llama_cloud"))


def make_extractor(ctx):
    return LlamaExtractClient(ctx.reveal("llama_cloud"))


def make_caller(ctx):
    return LangChainCaller(ctx.reveal("llm"), ctx.llm_base_url, ctx.llm_model)


def make_throttle(ctx) -> Throttle:
    return Throttle()


@dataclass
class StepResult:
    ok: bool
    message: str
    errors: dict[str, str] = field(default_factory=dict)


def meter(ctx) -> UsageMeter:
    if ctx.usage is None:
        ctx.usage = UsageMeter()
    return ctx.usage


def cache(ctx) -> JsonCache:
    return JsonCache(ctx.workspace / "cache")


def clean(ctx, exc: Exception) -> str:
    return redact(str(exc), ctx.secret_values())[:300]


def accepted_sources(ctx, group_ids: set[str] | None = None) -> list[tuple[str, Path, str]]:
    """(source_path, absolute path, sha256) for accepted documents, optionally of some groups only."""
    run = ctx.core_run
    out = []
    for a in run.accepted:
        doc = run.parsed[a.source_path]
        if group_ids is None or doc.group_id in group_ids:
            out.append((a.source_path, Path(ctx.data_dir) / a.source_path, a.sha256))
    return out


def tier_for(group) -> str:
    tier = str(group.parsing.get("tier") or "")
    return {"agentic": "agentic", "agentic_plus": "agentic_plus", "fast": "fast"}.get(tier, "cost_effective")


def parse_estimate(ctx, sources: list[tuple[str, Path, str]]) -> dict:
    """Rough credits before a LlamaParse run (published per-page rates; cached pages are free)."""
    run = ctx.core_run
    rates = {"fast": 1, "cost_effective": 3, "agentic": 10, "agentic_plus": 45}
    pages = credits = 0
    for source_path, _, _ in sources:
        doc = run.parsed[source_path]
        n = len(doc.pages)
        pages += n
        credits += n * rates[tier_for(run.groups[doc.group_id])]
    return {"documents": len(sources), "pages": pages, "credits": credits}


def extract_estimate(ctx, sources) -> dict:
    pages = sum(len(ctx.core_run.parsed[s].pages) for s, _, _ in sources)
    return {"documents": len(sources), "pages": pages, "credits": pages * EXTRACT_CREDITS_PER_PAGE}


def run_llamaparse(ctx, sources, progress: Progress | None = None) -> StepResult:
    if not ctx.has_secret("llama_cloud"):
        return StepResult(False, "No LlamaCloud key in this session; LlamaParse was not run.")
    run = ctx.core_run
    accepted = {a.source_path for a in run.accepted}
    sources = [s for s in sources if s[0] in accepted]          # defence in depth: never send held docs
    tiers = {s: tier_for(run.groups[run.parsed[s].group_id]) for s, _, _ in sources}
    instructions = {s: list(run.groups[run.parsed[s].group_id].parsing.get("instructions") or [])
                    for s, _, _ in sources}
    done, errors = 0, {}
    for source in sources:
        try:
            result = parse_many([source], tiers, instructions, make_parser(ctx), cache(ctx), meter(ctx), progress)
        except CloudError as exc:
            errors[source[0]] = clean(ctx, exc)
            continue
        ctx.llamaparse_pages[source[0]] = result[source[0]].pages
        done += 1
    msg = f"LlamaParse finished for {done} of {len(sources)} documents."
    return StepResult(not errors, msg + (f" {len(errors)} failed." if errors else ""), errors)


def run_llamaextract(ctx, sources, progress: Progress | None = None) -> StepResult:
    if not ctx.has_secret("llama_cloud"):
        return StepResult(False, "No LlamaCloud key in this session; LlamaExtract was not run.")
    accepted = {a.source_path for a in ctx.core_run.accepted}
    sources = [s for s in sources if s[0] in accepted]
    done, errors = 0, {}
    for source in sources:
        try:
            result = extract_many([source], make_extractor(ctx), cache(ctx), meter(ctx), progress)
        except CloudError as exc:
            errors[source[0]] = clean(ctx, exc)
            continue
        ctx.llamaextract_metadata[source[0]] = result[source[0]]
        done += 1
    msg = f"LlamaExtract finished for {done} of {len(sources)} documents."
    return StepResult(not errors, msg + (f" {len(errors)} failed." if errors else ""), errors)


def run_llm_enrichment(ctx, limit: int | None = None, progress: Progress | None = None) -> StepResult:
    """Enrich the current run's children; failures keep extractive enrichment. Applies to ctx.core_run."""
    from nimbus.pipeline import apply_enrichment

    if not ctx.has_secret("llm"):
        return StepResult(False, "No LLM key in this session; extractive enrichment is kept.")
    run = ctx.core_run
    try:
        caller = make_caller(ctx)
    except Exception as exc:  # e.g. langchain-openai not installed
        return StepResult(False, f"Could not start the LLM client: {clean(ctx, exc)}")
    children, report = enrich_children(run.children, caller, cache(ctx), meter(ctx), throttle=make_throttle(ctx),
                                       limit=limit, progress=progress)
    apply_enrichment(run, children)
    ctx.llm_enrichment = report
    if ctx.core_out_dir is not None:          # keep children.json in step with what will be indexed
        from nimbus.pipeline import save_run

        save_run(run, ctx.core_out_dir)
    parts = [f"{report.enriched} enriched by the LLM", f"{report.cached} from cache",
             f"{len(report.rejected)} kept extractive after validation"]
    if report.remaining:
        parts.append(f"{report.remaining} not attempted")
    msg = "; ".join(parts) + "."
    if report.stopped_reason:
        msg += " " + report.stopped_reason
    return StepResult(not report.stopped_reason, msg,
                      {k: "; ".join(v) for k, v in report.rejected.items()})


def pending_cloud_inputs(ctx) -> dict:
    """What the next core build will use from cloud steps (for the build panel)."""
    run = ctx.core_run
    use_pages = {}
    if run is not None:
        for source_path, pages in ctx.llamaparse_pages.items():
            doc = run.parsed.get(source_path)
            if doc and ctx.parser_choice.get(doc.group_id) == "llamaparse":
                use_pages[source_path] = pages
    return {"cloud_pages": use_pages, "cloud_metadata": dict(ctx.llamaextract_metadata)}


# ----------------------------------------------------------------------------- M4: index and retrieval
def make_store(ctx, target: str):
    """'pinecone' builds a client from this session's key (kept in ctx.clients, dropped by Forget keys);
    'memory' is an exact in-process store with the same filter language."""
    from nimbus.indexing import InMemoryStore, PineconeStore

    if target == "memory":
        return InMemoryStore()
    if "pinecone" not in ctx.clients:
        ctx.clients["pinecone"] = PineconeStore(ctx.reveal("pinecone"))
    return ctx.clients["pinecone"]


def build_index(ctx, target: str, embedder, progress: Progress | None = None) -> StepResult:
    """Reload the saved records from disk, embed, upsert to this session's namespace and reconcile."""
    import time as _time

    from nimbus.adapters.base import CallRecord
    from nimbus.indexing import index_children
    from nimbus.pipeline import load_records

    if ctx.core_out_dir is None:
        return StepResult(False, "Build and save the core first; the index is built from the saved files.")
    if target == "pinecone" and not ctx.has_secret("pinecone"):
        return StepResult(False, "No Pinecone key in this session; use the in-memory index or add a key.")
    parents, children = load_records(ctx.core_out_dir)            # proves the hand-off uses the files
    held = {a.source_path for a in ctx.core_run.held} if ctx.core_run else set()
    started = _time.perf_counter()
    ctx.index_namespace, ctx.kb = None, None                      # a session build replaces a loaded KB
    try:
        store = make_store(ctx, target)
        store.delete_namespace(ctx.namespace)                     # a rebuild replaces, never mixes runs
        report = index_children(children, embedder, store, ctx.namespace, held, progress=progress)
    except Exception as exc:  # provider errors: redact and report, never crash the page
        meter(ctx).add(CallRecord("pinecone" if target == "pinecone" else "index", False,
                                  _time.perf_counter() - started, note=clean(ctx, exc)))
        return StepResult(False, f"Index build failed: {clean(ctx, exc)}")
    meter(ctx).add(CallRecord("pinecone" if target == "pinecone" else "index", report.reconciled,
                              _time.perf_counter() - started, report.upserted))
    ctx.vector_store, ctx.index_report, ctx.index_records = store, report, (parents, children)
    if report.reconciled:
        return StepResult(True, f"{report.count} vectors in namespace {report.namespace}; matches the "
                                f"{report.expected} saved children. Held documents: {report.held_hits} vectors.")
    detail = report.problems[:5] or [f"count {report.count} vs expected {report.expected}"]
    return StepResult(False, "Index built but not reconciled: " + "; ".join(detail))


def retriever(ctx, embedder, top_k: int = 5):
    from nimbus.retrieval import Retriever

    parents, children = ctx.index_records
    return Retriever(ctx.vector_store, embedder, children, parents, ctx.query_namespace, top_k)


def delete_namespace(ctx) -> StepResult:
    if ctx.vector_store is None:
        return StepResult(True, "Nothing to delete.")
    try:
        ctx.vector_store.delete_namespace(ctx.namespace)
    except Exception as exc:  # noqa: BLE001
        return StepResult(False, f"Could not delete the namespace: {clean(ctx, exc)}")
    ctx.vector_store = ctx.index_report = ctx.index_records = None
    return StepResult(True, f"Namespace {ctx.namespace} deleted.")


# ----------------------------------------------------------------------------- M5: cited answer, evaluation
def draft_answer(ctx, bundle):
    """A cited answer from the evidence bundle. Abstain / clarify need no model call; the LLM is used only
    with a key, and every sentence is validated against the passages it cites."""
    import time as _time

    from nimbus.adapters.base import CallRecord
    from nimbus.answer import AnswerResult, answer
    from nimbus.retrieval import CLARIFY, INSUFFICIENT

    if bundle.status in (CLARIFY, INSUFFICIENT) or not ctx.has_secret("llm"):
        return answer(bundle, None)
    started = _time.perf_counter()
    try:
        caller = make_caller(ctx)
        result = make_throttle(ctx).call(lambda: answer(bundle, caller), meter(ctx))   # 429 -> backoff
    except Exception as exc:  # provider or parser errors: redact, report, never crash the page
        meter(ctx).add(CallRecord("llm", False, _time.perf_counter() - started, note=clean(ctx, exc)))
        return AnswerResult("blocked", note=f"The answer could not be drafted: {clean(ctx, exc)}")
    meter(ctx).add(CallRecord("llm", True, _time.perf_counter() - started, 1, tokens_in=result.tokens[0],
                              tokens_out=result.tokens[1], note="cited answer"))
    return result


def save_evaluation(ctx, files: dict[str, str]) -> Path | None:
    """Write the results table and report next to the saved run (never into the data folder)."""
    if ctx.core_out_dir is None:
        return None
    out = Path(ctx.core_out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (out / name).write_text(text, encoding="utf-8")
    return out


def run_evaluation(ctx, embedder, top_k: int = 5, baseline: bool = True,
                   progress: Progress | None = None) -> StepResult:
    """All 50 sample questions against this session's index; results, report and table saved with the run."""
    import logging
    import time as _time

    from nimbus.evaluation import evaluate, gates, report_markdown, summary, to_csv, to_json

    if ctx.vector_store is None or ctx.index_records is None:
        return StepResult(False, "Build the index first (Index Builder).")
    from .kb import held_sources

    held = held_sources(ctx)
    started = _time.perf_counter()
    try:
        results = evaluate(Path(ctx.data_dir), retriever(ctx, embedder, top_k), held, top_k=top_k,
                           progress=progress, baseline=baseline)
    except Exception as exc:  # provider errors on a live index: redact, report
        return StepResult(False, f"Evaluation failed: {clean(ctx, exc)}")
    seconds = _time.perf_counter() - started
    previous = next((h["evidence_recall"] for h in reversed(ctx.eval_history) if h.get("accepted")), None)
    s = summary(results)
    gate_rows = gates(results, previous)
    info = {"store": ctx.index_report.store if ctx.index_report else "?", "embedder": embedder.name,
            "top_k": top_k, "run_id": ctx.core_run.run_id if ctx.core_run else "?",
            "namespace": ctx.query_namespace, "seconds": round(seconds, 1),
            "at": _time.strftime("%Y-%m-%d %H:%M:%S")}
    ctx.evaluation = {"results": results, "info": info, "studies": {}, "previous_recall": previous}
    ctx.eval_history.append({**info, **s, "accepted": all(g.ok for g in gate_rows)})
    saved = save_evaluation(ctx, {"retrieval_results.csv": to_csv(results, top_k),
                                  "retrieval_results.json": to_json(results, top_k, info),
                                  "eval_report.md": report_markdown(results, info, None, previous)})
    logging.getLogger("nimbus.evaluation").info("evaluation %s/%s passed, recall %.3f", s["passed"],
                                                s["questions"], s["evidence_recall"])
    where = f" Saved to {saved}." if saved else ""
    ok = all(g.ok for g in gate_rows)
    return StepResult(ok, f"{s['passed']}/{s['questions']} questions passed; release gates "
                          f"{'met' if ok else 'not met'} ({seconds:.1f}s).{where}")


def run_study(ctx, embedder, name: str, progress: Progress | None = None) -> StepResult:
    """Studies shown on the Evaluation screen; each result is added to eval_report.md."""
    from nimbus import studies
    from nimbus.evaluation import report_markdown

    if not ctx.evaluation:
        return StepResult(False, "Run the evaluation first.")
    from .kb import held_sources

    root, held = Path(ctx.data_dir), held_sources(ctx)
    if name == "chunking" and ctx.core_run is None:
        return StepResult(False, "The chunking study re-cuts the parents, which needs this session's own core build.")
    info = ctx.evaluation["info"]
    try:
        if name == "unfiltered":
            rows = studies.unfiltered_study(ctx.evaluation["results"])
        elif name == "top_k":
            rows = studies.top_k_sweep(root, retriever(ctx, embedder), held, progress=progress)
        elif name == "chunking":
            rows = studies.chunking_study(root, ctx.core_run, embedder, held, info["top_k"], progress=progress)
        elif name == "parity":
            from nimbus.indexing import InMemoryStore, index_children
            from nimbus.retrieval import Retriever

            parents, children = ctx.index_records
            offline = InMemoryStore()
            index_children(children, embedder, offline, ctx.namespace, held)
            rows = studies.parity(root, retriever(ctx, embedder), Retriever(offline, embedder, children, parents,
                                                                             ctx.namespace), info["top_k"],
                                  progress=progress)
        else:
            return StepResult(False, f"Unknown study {name}.")
    except Exception as exc:  # noqa: BLE001
        return StepResult(False, f"Study failed: {clean(ctx, exc)}")
    ctx.evaluation["studies"][name] = rows
    save_evaluation(ctx, {"eval_report.md": report_markdown(ctx.evaluation["results"], info,
                                                            ctx.evaluation["studies"],
                                                            ctx.evaluation.get("previous_recall"))})
    if name == "parity":
        same = sum(r["same ids"] for r in rows)
        return StepResult(same == len(rows), f"Live and offline top-k ids match on {same}/{len(rows)} questions.")
    return StepResult(True, f"Study '{name}' done ({len(rows)} rows); added to eval_report.md.")
