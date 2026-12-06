"""The build/use stages shown in the sidebar stepper and their current status.

Build screens are live from M2, their cloud steps from M3, and the index, Evidence Console and
Compare Editions from M4, and Evaluation, Run Monitor and Run Report from M5.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from .session import SessionContext


class Status(StrEnum):
    LOCKED = "locked"
    READY = "ready"
    RUNNING = "running"
    DONE = "done"
    STALE = "stale"
    FAILED = "failed"
    NOT_RUN = "not run"   # needs a key this session does not have


@dataclass(frozen=True)
class Stage:
    slug: str
    number: str          # label in the stepper
    title: str
    section: str         # navigation group
    icon: str            # material icon name
    summary: str
    milestone: str       # when the screen becomes live
    needs_key: str | None = None


STAGES: list[Stage] = [
    Stage("corpus", "1", "Corpus Explorer", "Build", ":material/folder_open:",
          "Discover the 30 PDFs from the manifest folders and inspect pages, labels and continuations.", "M2"),
    Stage("trust", "2", "Trust Gate", "Build", ":material/verified_user:",
          "Accept approved sources, quarantine draft and unverified ones, with evidence for every verdict.", "M1"),
    Stage("parser", "3–4", "Parser Lab", "Build", ":material/compare:",
          "Compare pypdf, LlamaParse and the reference on one SLA, then parse each group with its parser.", "M2",
          "llama_cloud"),
    Stage("cleaning", "5", "Cleaning Lab", "Build", ":material/cleaning_services:",
          "Build the search copy and prove negation, IDs, amounts and commands survive.", "M2"),
    Stage("chunking", "6", "Chunking Lab", "Build", ":material/splitscreen:",
          "Compare fixed, overlapping, recursive and semantic chunking; choose one.", "M2"),
    Stage("hierarchy", "7, 9", "Hierarchy", "Build", ":material/account_tree:",
          "Section parents that span pages; children with their own page ranges.", "M2"),
    Stage("metadata", "8", "Metadata", "Build", ":material/sell:",
          "Deterministic labels compared with LlamaExtract; missing values stay missing.", "M2", "llama_cloud"),
    Stage("enrichment", "10", "Enrichment", "Build", ":material/auto_awesome:",
          "Validated title, summary, keywords and questions; grounded in the passage.", "M2", "llm"),
    Stage("inspect", "11", "Inspect & Save", "Build", ":material/fact_check:",
          "Required inspections, integrity checks, and the saved JSON files.", "M2"),
    Stage("index", "12–15", "Index Builder", "Build", ":material/database:",
          "Reload from disk, embed with MiniLM 384, upsert to your namespace, reconcile counts.", "M4"),
    Stage("evidence", "", "Evidence Console", "Use", ":material/manage_search:",
          "Ask with customer context; see filters, ranked evidence, parents and why.", "M4"),
    Stage("compare", "", "Compare Editions", "Use", ":material/difference:",
          "Separate labelled searches for 2025 vs 2026 or v3.0 vs v3.1.", "M4"),
    Stage("evaluation", "", "Evaluation", "Use", ":material/rule:",
          "Run the 50 sample questions with rubric scoring and release gates.", "M5"),
    Stage("monitor", "", "Run Monitor", "Observe", ":material/monitoring:",
          "Stage timeline, external calls, rate limits, logs, data quality, run comparison.", "M5"),
    Stage("report", "", "Run Report", "Observe", ":material/summarize:",
          "Rubric audit, processing manifest and downloads.", "M5"),
]


def setup_status(ctx: SessionContext) -> Status:
    if ctx.corpus is not None and ctx.corpus.ok:
        return Status.DONE
    if ctx.corpus is not None:
        return Status.FAILED
    return Status.READY


# Stages whose local (no-key) work is done by the core build in M1.
CORE_STAGES = {"trust", "parser", "cleaning", "chunking", "hierarchy", "metadata", "enrichment", "inspect"}


def stage_status(stage: Stage, ctx: SessionContext) -> Status:
    """Discover is done once the folder check passes; the core build completes the local stages."""
    corpus_ok = ctx.corpus is not None and ctx.corpus.ok
    if stage.slug == "corpus":
        return Status.DONE if corpus_ok else (Status.FAILED if ctx.corpus else Status.LOCKED)
    if stage.slug in CORE_STAGES and corpus_ok:
        return Status.DONE if ctx.core_run is not None else Status.READY
    if stage.slug == "index" and corpus_ok and ctx.core_run is not None:
        report = ctx.index_report
        if report is None:
            return Status.READY
        return Status.DONE if report.reconciled else Status.FAILED
    if stage.slug in ("evidence", "compare") and ctx.vector_store is not None:
        return Status.READY
    if stage.slug == "evaluation" and ctx.vector_store is not None:
        if not ctx.evaluation:
            return Status.READY
        return Status.DONE if ctx.eval_history and ctx.eval_history[-1].get("accepted") else Status.FAILED
    if stage.slug in ("monitor", "report") and ctx.core_run is not None:
        return Status.READY
    if stage.needs_key and not ctx.has_secret(stage.needs_key) and corpus_ok:
        return Status.NOT_RUN
    return Status.LOCKED


def lock_reason(stage: Stage, ctx: SessionContext) -> str:
    status = stage_status(stage, ctx)
    if status == Status.NOT_RUN:
        from .session import KEY_LABELS
        label = KEY_LABELS.get(stage.needs_key or "", "cloud")
        return f"Needs a {label} key this session."
    if stage.slug in ("evidence", "compare", "evaluation") and ctx.vector_store is None:
        return ("Build the index (Index Builder), or load notebook 1's knowledge base on Session Setup."
                if ctx.core_run is not None else
                "Load notebook 1's knowledge base on Session Setup, or check the data folder and build.")
    if ctx.corpus is None or not ctx.corpus.ok:
        return "Check the data folder on Session Setup first."
    if stage.slug in ("evidence", "compare", "evaluation") and ctx.core_run is not None:
        return "Build the index first (Index Builder; in memory works without a key)."
    if status == Status.READY:
        return "Ready: build the core on the Trust Gate screen."
    return f"This screen is built in milestone {stage.milestone}."
