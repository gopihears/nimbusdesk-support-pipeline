"""Generate the two Colab notebooks:

* notebook/01_build_knowledge_base.ipynb: the graded pipeline (steps 1-11, vectors, index, checks, evaluation).
* notebook/02_query_ui.ipynb: starts the Streamlit UI on the knowledge base notebook 1 saved, for questions.

The notebook calls the same `nimbus/` package the Streamlit app uses, so the app and the notebook cannot
drift apart. Regenerate after changing a cell here:

    python tools/build_notebook.py                 # writes the notebook without outputs
    python tools/build_notebook.py --execute       # also runs notebook 1 top to bottom (offline) with outputs
    python tools/build_notebook.py --nb2-only      # refresh notebook 2 only; notebook 1's outputs are kept

Cloud steps (LlamaParse, LlamaExtract, OpenRouter enrichment, Pinecone) are off by default and print
"UNEXECUTED" so a run without keys is an honest local baseline. Keys are typed with getpass, used for one
call and deleted: they are never stored in the notebook, its outputs or any saved file.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NB1 = ROOT / "notebook" / "01_build_knowledge_base.ipynb"
NB2 = ROOT / "notebook" / "02_query_ui.ipynb"

CELLS: list[tuple[str, str]] = []
CELLS2: list[tuple[str, str]] = []
TARGET = [CELLS]


def md(text: str) -> None:
    TARGET[0].append(("md", text.strip("\n")))


def code(text: str) -> None:
    TARGET[0].append(("code", text.strip("\n")))


# =============================================================================== 0. framing
md(r"""
# NimbusDesk Support Knowledge Pipeline

**Business framing.** NimbusDesk support agents answer account-recovery, SSO, service-level, service-credit
and SyncBridge connector questions from policy PDFs and technical guides. The collection holds
similar-looking documents with different rules: historical and current editions, plan- and region-specific
terms, a guide valid only for one product version, tables and clauses that continue onto the next page,
and imported memos that are not policy (one carries an instruction attack).

A plausible passage from the wrong edition, plan, region or product version is a **failed** result: it
leads to outdated advice, a promised target or credit the customer is not entitled to, or a wrong
diagnostic procedure. So this pipeline is built around three rules:

1. **Trust before use.** A local trust gate runs before any cloud call, enrichment, embedding or upsert.
   Rejected documents go to `quarantine.json` with their evidence and never reach the index.
2. **Scope comes from the customer's context, never from similarity.** Every search sends an exact
   metadata filter (printed below). Similarity only ranks passages inside that filter.
3. **Evidence, not answers.** The output is ranked child passages with source file, version, page range
   and parent context. Missing context is asked for; a scope the corpus lacks is reported as a gap; nothing
   is substituted.

**Two notebooks.** This one builds and checks the knowledge base and saves it (records, index description,
results). `02_query_ui.ipynb` then starts the Streamlit UI on that saved knowledge base: type a question
with the customer's context and get the filtered, cited evidence, without rebuilding anything.

**How this notebook relates to the app.** All logic lives in the `nimbus/` package of
`nimbusdesk-studio`, shared with the Streamlit app. Each cell below calls one step and prints its
evidence. The 30-PDF pack is read from its four folders (`access_policies/`, `service_agreements/`,
`support_guides/`, `internal_memos/`) and is never written to.

**Cloud steps.** LlamaParse, LlamaExtract, OpenRouter enrichment and Pinecone run when their key is in
Colab **Secrets** (🔑 in the left bar: `LLAMA_CLOUD_API_KEY`, `OPENROUTER_API_KEY`, `PINECONE_API_KEY`, with
notebook access on). A key is read from Secrets only inside the cell that calls the service and deleted
right after; it is never printed, written to a file or kept in a variable. Without keys the steps print
**UNEXECUTED** and the notebook is a local baseline (in-memory index, same filters and records).
""")

code(r"""
# ---- Run settings -------------------------------------------------------------------------------
# Keys come from Colab Secrets (names below) or, if a secret is missing, from a getpass prompt. get_key()
# is called only inside the cell that uses the service; the caller deletes the key right after.
SECRET_NAMES = {"llamacloud": "LLAMA_CLOUD_API_KEY", "llm": "OPENROUTER_API_KEY", "pinecone": "PINECONE_API_KEY"}

def _has_secret(kind):
    try:
        from google.colab import userdata
        return bool(userdata.get(SECRET_NAMES[kind]))      # value is checked, not kept
    except Exception:
        return False

def get_key(kind, prompt):
    try:
        from google.colab import userdata
        key = userdata.get(SECRET_NAMES[kind])
        if key:
            return key
    except Exception:
        pass
    from getpass import getpass
    return getpass(prompt)

# A cloud step runs when its key is available. Set a value to False to skip that step (saves credits).
RUN_CLOUD = {
    "llamaparse": _has_secret("llamacloud"),     # step 3: parse one SLA with LlamaParse (a few credits)
    "llamaextract": _has_secret("llamacloud"),   # step 7: schema-based metadata for two PDFs
    "llm_enrichment": _has_secret("llm"),        # step 10: OpenRouter enrichment for 8 children
    "pinecone": _has_secret("pinecone"),         # steps 13-15: upsert to Pinecone and retrieve from it
}
print({k: ("will run" if v else "UNEXECUTED (no key)") for k, v in RUN_CLOUD.items()})
TOP_K = 5
LLM_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"   # via OpenRouter (OpenAI-compatible API)
LLM_BASE_URL = "https://openrouter.ai/api/v1"
""")

code(r"""
# ---- Locate the code and the data ---------------------------------------------------------------
import os, sys, json, subprocess, warnings
from pathlib import Path

# Quiet progress bars and library warnings so the outputs show the pipeline's evidence only.
os.environ.update(TQDM_DISABLE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_VERBOSITY="error",
                  TOKENIZERS_PARALLELISM="false")
warnings.filterwarnings("ignore")

IN_COLAB = "google.colab" in sys.modules
DRIVE_PROJECT = Path("/content/drive/MyDrive/Colab Notebooks/nimbusdesk_data/Mini_Project")   # code + outputs
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    colab_nb = Path("/content/drive/MyDrive/Colab Notebooks")
    DRIVE_PROJECT = next((p for p in (colab_nb / "nimbusdesk_data" / "Mini_Project",
                                      colab_nb / "nimbus_data" / "Mini_Project") if p.is_dir()), DRIVE_PROJECT)

# Repo: the nimbusdesk-studio folder (this notebook sits in its notebook/ sub-folder). In Colab it comes
# from Drive: the folder itself, or nimbusdesk-studio.zip unpacked to local disk.
REPO = Path(os.environ.get("NIMBUS_REPO", "")) if os.environ.get("NIMBUS_REPO") else (
    Path.cwd().parent if (Path.cwd().parent / "nimbus").is_dir() else Path.cwd())
if IN_COLAB and not (REPO / "nimbus").is_dir():
    REPO = DRIVE_PROJECT / "nimbusdesk-studio"
    if not (REPO / "nimbus").is_dir():
        import zipfile
        REPO = Path("/content/nimbusdesk-studio")
        zipfile.ZipFile(DRIVE_PROJECT / "nimbusdesk-studio.zip").extractall(REPO)
sys.path.insert(0, str(REPO))
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO / "requirements.txt")], check=True)

from nimbus import config
# Data: the folder that holds manifest.json and the four document-type folders.
# In Colab: the first pack folder that also holds the answer key (needed for the evaluation section).
def _pack(candidates):
    have = [c for c in candidates if (c / "manifest.json").is_file()]
    return next((c for c in have if (c / "instructor_answer_key.json").is_file()), have[0] if have else None)
ROOT = Path(os.environ.get("DATA_DIR") or os.environ.get("NIMBUS_DATA_DIR")
            or (IN_COLAB and _pack([DRIVE_PROJECT / "nimbusdesk_data", DRIVE_PROJECT.parent,
                                    DRIVE_PROJECT / "data_mini_project"]))
            or config.COLAB_DATA_DIR)
# Outputs go next to the code, never into the data folder.
# In Colab the knowledge base goes to Drive (Mini_Project/nimbus_kb), where notebook 2 picks it up.
OUT_DIR = Path(os.environ.get("NIMBUS_OUT_DIR")
               or (DRIVE_PROJECT / "nimbus_kb" if IN_COLAB else REPO / "submission"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
assert OUT_DIR.resolve() != ROOT.resolve(), "outputs must not be written into the data folder"
print("repo   :", REPO.name)
print("data   :", ROOT.name, "| exists:", (ROOT / "manifest.json").is_file())
print("outputs:", OUT_DIR.relative_to(REPO) if OUT_DIR.is_relative_to(REPO) else OUT_DIR.name)
""")

code(r"""
# ---- One session: its own Pinecone namespace; no keys are stored in it ---------------------------
import hashlib, time
from app_support.session import SessionContext

ctx = SessionContext(data_dir=str(ROOT), runs_root=OUT_DIR / ".session")
# Record the input PDFs' SHA-256 now; the last cell proves they are unchanged.
INPUT_SHA = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(ROOT.glob("*/*.pdf"))}
print("PDFs fingerprinted:", len(INPUT_SHA))
""")

# =============================================================================== step 1
md(r"""
## Step 1 · Discover and inspect the documents

The rules-only manifest (`manifest.json`) names four folders, the document type of each, the parser and the
parent unit. Discovery reads PDFs **directly inside those folders**; there is no hard-coded file list. A
flattened copy, loose PDFs at the root or a missing folder is rejected before anything else runs.
""")

code(r"""
from nimbus.discovery import validate_corpus, load_manifest

corpus = validate_corpus(ROOT)
ctx.corpus = corpus
print("folder check ok:", corpus.ok, "| PDFs:", corpus.total_pdfs)
for g in corpus.groups:
    print(f"  {g.folder + '/':22s} type={g.document_type:14s} {g.pdf_count}/{g.expected} PDFs  "
          f"parser={g.parser:10s} parent_unit={g.parent_unit}")
for issue in corpus.issues:
    print(f"  [{issue.severity}] {issue.message}")
print("QA files found (used only for checking, never ingested):", corpus.qa_files)
print("\nEvery record keeps its folder in source_path, e.g.:", [d.source_path for d in corpus.pdfs[:3]])
""")

code(r"""
# Inspect headings, tables, labels and continuations before choosing a parser.
from nimbus.parsing import PyPdfParser, read_pdf_pages
from nimbus.models import ParsedDocument
from nimbus.inspection import profile_document, heading_pattern

manifest = load_manifest(ROOT)
groups = {g.group_id: g for g in manifest.groups}

def parse_local(source_path):
    d = next(x for x in corpus.pdfs if x.source_path == source_path)
    return ParsedDocument(source_path=d.source_path, group_id=d.group_id, document_type=d.document_type,
                          sha256=d.sha256, parser="pypdf", pages=read_pdf_pages(ROOT / d.source_path))

for sp in ("service_agreements/standard-sla-apac-2026.pdf", "support_guides/syncbridge-e03-guide-v2.1.pdf"):
    doc = parse_local(sp)
    prof = profile_document(doc, heading_pattern(groups[doc.group_id].parsing))
    print(f"\n== {sp}  ({len(doc.pages)} pages)")
    print("labels      :", prof.labels.model_dump(exclude_none=True, exclude={"review_notes"}))
    print("headings    :", [f"{n} {t} (p{p})" for n, t, p in prof.headings])
    print("tables      :", [f"p{t.page}: {t.header[:60]!r} +{len(t.rows)} rows" for t in prof.tables])
    print("continuation:", prof.continuations or "none")
    print("running header lines (kept in original_text, removed from search_text):", prof.header_lines[:2])
""")

# =============================================================================== step 2
md(r"""
## Step 2 · Detect and quarantine problematic documents

The trust gate runs on the **local** pypdf text before any cloud call, enrichment, embedding or upsert. It
reads the printed Status label, self-declared non-authority, draft versions, look-alike labels and
instruction patterns. Source text is data, never instructions to this pipeline.

**Why not a phrase blocklist?** A blocklist flags the approved security-awareness memo because it
*quotes* attack phrases to teach agents, and it misses an unapproved memo whose wording is neutral. The
table below shows both failure modes next to the gate's decision. A clean scan alone never establishes
approval: a document needs an approved Status label.
""")

code(r"""
from nimbus.embedding import default_embedder
from nimbus.pipeline import run_core

embedder = default_embedder()
print("embedding model:", embedder.name, "| dimension:", embedder.dimension)
run = run_core(ROOT, corpus, embedder)      # parse -> trust gate -> clean -> chunk -> parents/children
ctx.core_run = run
from app_support.kb import kb_namespace, write_kb_manifest
RUN_ID = run.run_id
NAMESPACE = kb_namespace(RUN_ID)            # stable per build, so notebook 2 can query the same vectors
ctx.index_namespace = NAMESPACE
print("run id:", RUN_ID, "| index namespace:", NAMESPACE)
s = CORE_SUMMARY = run.summary()     # CORE_SUMMARY is kept for the acceptance checks
print(f"documents {s['documents']}: accepted {s['accepted']}, quarantined {s['quarantined']}, "
      f"needs review {s['needs_review']}")
""")

code(r"""
naive = {a.source_path for a in run.assessments if a.naive_blocklist_hits}
print(f"{'document':58s} {'gate':12s} {'blocklist':10s} reason")
for a in sorted(run.assessments, key=lambda a: (a.verdict != "quarantined", a.source_path)):
    if a.verdict != "accepted" or a.source_path in naive:
        print(f"{a.source_path:58s} {a.verdict:12s} {'flagged' if a.source_path in naive else '-':10s} "
              f"{(a.reasons or [''])[0][:90]}")
held = {a.source_path for a in run.held}
print("\nblocklist false positives (approved, but flagged):", sorted(naive - held))
print("blocklist misses (held by the gate, not flagged):  ", sorted(held - naive))
for a in run.held:
    ev = [x for x in a.signals if x.effect != "supports_accept"][:2]
    print(f"\nQUARANTINED {a.source_path}\n  evidence:", [f"p{x.page}: {x.quote[:80]!r} ({x.effect})" for x in ev])
""")

# =============================================================================== step 3
md(r"""
## Step 3 · Compare PDF parsers

The table-bearing APAC Standard SLA is parsed with pypdf (local) and LlamaParse (cloud). Both are checked
against the reference originals for row associations, negation, headings, page boundaries and exact
identifiers. The reference is used **only** for checking, never as input.
""")

code(r"""
from nimbus.fidelity import load_reference
from nimbus.inspection import probe_tokens, table_row_integrity, body_text, column_marks

SLA = "service_agreements/standard-sla-apac-2026.pdf"
reference = load_reference(ROOT)
ref_text = body_text(reference[SLA])
pypdf_doc = parse_local(SLA)
pypdf_text = body_text(pypdf_doc.pages)

lp_text = None
if RUN_CLOUD["llamaparse"]:
    from nimbus.adapters.llamacloud import LlamaParseClient
    _key = get_key("llamacloud", "LlamaCloud API key (used for this call only): ")
    try:
        lp = LlamaParseClient(_key).parse(ROOT / SLA, "cost_effective", [])
    finally:
        del _key
    lp_text = body_text(lp.pages)
    ctx.llamaparse_pages[SLA] = lp.pages            # recorded so run_report.md shows the step ran
    print(f"LlamaParse: {len(lp.pages)} pages, credits {lp.credits}")
else:
    print("UNEXECUTED: LlamaParse (no key this run). The pypdf side is checked against the reference below.")

print(f"\n{'token':14s} {'reference':>9s} {'pypdf':>6s} {'llamaparse':>10s}")
lp_probe = {r.token: r.parsed for r in probe_tokens(lp_text, ref_text)} if lp_text else {}
for r in probe_tokens(pypdf_text, ref_text):
    if r.present:
        print(f"{r.token:14s} {r.reference:9d} {r.parsed:6d} {str(lp_probe.get(r.token, '-')):>10s}")
rows = table_row_integrity(pypdf_doc)
print("\npypdf table rows kept on one line:", sum(r.one_line for r in rows), "/", len(rows))
for r in rows[:4]:
    print(f"  p{r.page} {'ok ' if r.one_line else 'CUT'} {r.row[:90]}")
ref_bars, pypdf_bars = column_marks(pypdf_text, ref_text)
print(f"P-rows with ' | ' cell separators: reference {ref_bars}, pypdf {pypdf_bars}. pypdf keeps each row on one "
      "line, in order, but joins cells with spaces; target and coverage stay together for retrieval.")
""")

code(r"""
# Side by side: the response table as each parser returns it.
import textwrap
def window(text, anchor="P1", width=700):
    i = text.find(anchor)
    return text[max(0, i - 80): i + width] if i >= 0 else text[:width]
left = window(pypdf_text).splitlines()
right = (window(lp_text) if lp_text else "UNEXECUTED (no LlamaParse key)").splitlines()
for i in range(max(len(left), len(right))):
    l = left[i] if i < len(left) else ""
    r = right[i] if i < len(right) else ""
    print(f"{l[:62]:62s} | {r[:62]}")
print("\nParser per group (from the manifest; LlamaParse text is used only for accepted documents with the same "
      "page count, otherwise pypdf is kept):", s["parser_by_document"])
""")

md(r"""
**Decision.** pypdf keeps every probed identifier, negation and table row on one line for this pack, so the
local baseline uses it for all groups. Where the manifest chooses LlamaParse (SLAs and guides), LlamaParse
text replaces pypdf only for accepted documents whose page count matches, so page addresses stay exact;
otherwise pypdf is kept and the reason is recorded in `parser_notes`. Model-based parsing is not assumed to
be better: it is compared token by token above.
""")

# =============================================================================== step 4
md(r"""
## Step 4 · Clean a separate search copy

`original_text` is the verbatim passage; `search_text` is a conservatively normalised copy used only for
embeddings. Abbreviations such as `hrs` → `hours` are expanded outside quoted commands; negations, amounts,
percentages, versions, IDs, error codes and command flags are protected and checked after cleaning.
""")

code(r"""
from nimbus.inspection import cleaning_example, negation_children

# A command line is protected as a whole (its "--hrs" flag must not change); prose lines are normalised.
sample = ("The recovery waiting period is 4 hrs after identity verification.\n"
          "Agents CAN'T shorten it and must NOT promise a refund of $12.00; approx. 2 business days.\n"
          "Run `syncbridge diag --code E03 --hrs 4` for E03 (not E30) on v2.1.\n"
          "Escalate with ORG-000184 and JOB-000907; 99.95% availability.")
ex = cleaning_example(sample)
print("original_text:", ex.original)
print("search_text  :", ex.search)
print("rules applied:", ex.applied)
print("protected tokens before == after:", ex.tokens_before == ex.tokens_after)
print("problems     :", ex.problems or "none")
""")

code(r"""
# Negation check on real children: NOT / CAN'T survive into search_text, counted per child.
for row in negation_children(run.children, limit=6):
    print(f"{row['source_path']:50s} p{row['page']}  original {row['in original']} / search {row['in search']}  "
          f"{row['sample'][:90]}")
print("\nfidelity problems across all children (protected tokens lost by cleaning):", s["fidelity_issues"])
""")

# =============================================================================== step 5
md(r"""
## Step 5 · Compare four chunking methods

Fixed-length, overlapping, recursive and semantic splitting are applied to the **same** accepted passage.
The semantic method (used for the records) splits at sentence and line boundaries by embedding similarity,
never cuts a table row, keeps a table's header with its rows (repeating it on a split part's
`search_text`), joins a heading to the text that follows and keeps an exclusion with the rule it qualifies.
""")

code(r"""
from nimbus.inspection import compare_chunking

def first_parent(source_path, number):
    return next(p for p in run.parents if p.source_path == source_path and p.section_number == number)

parent = first_parent(SLA, "4.2") if any(p.section_number == "4.2" for p in run.parents if p.source_path == SLA) \
    else next(p for p in run.parents if p.source_path == SLA and p.page_end > p.page)
seg = parent.segments[0]
results = compare_chunking(run.layout(parent.source_path), seg.start, seg.end, embedder,
                           heading_pattern(groups[run.parsed[SLA].group_id].parsing), size=600, overlap=100)
print(f"passage: {parent.source_file} · {parent.section} · p{parent.page}-{parent.page_end}\n")
print(f"{'method':12s} {'settings':28s} {'chunks':>6s} {'avg tok':>7s} {'max tok':>7s} {'cut lines':>9s} "
      f"{'rows w/o header':>15s} {'exclusion split':>15s}")
for r in results:
    print(f"{r.method:12s} {r.settings:28s} {r.count:6d} {r.avg_tokens:7.0f} {r.max_tokens:7d} {r.mid_line_cuts:9d} "
          f"{r.rows_without_header:15d} {r.exclusions_separated:15d}{'   <- used' if r.used else ''}")
# Where each method cuts: the last words before every boundary. A cut inside a line splits a sentence or row.
text = run.layout(parent.source_path).text
for r in results:
    print(f"\n[{r.method}] {r.count} chunks; each chunk ends with:")
    for a, b in r.spans[:-1]:
        mid_line = text[b - 1:b] != "\n" and text[b:b + 1] not in ("\n", "")
        print(f"   ...{' '.join(text[max(a, b - 60):b].split())!r}{'   <- cuts mid-line' if mid_line else ''}")
""")

md(r"""
**Choice: semantic** (max 128 MiniLM tokens, minimum 48, no overlap). It is the only method with zero cut
table rows, zero rows separated from their header and zero exclusions split from their rule on this
passage. The character-based methods cut rows mid-line. The settings are recorded in
`processing_manifest.json` (`child_chunking`). The evaluation section repeats this comparison on all 50
questions (chunking study).
""")

# =============================================================================== step 6
md(r"""
## Step 6 · Parents that preserve context across pages

Parents are **sections** (memos: the whole document), and a section may span pages. Each parent keeps
`page`/`page_end` and the exact segments it covers; repeated running headers are excluded from page ranges.
APAC SLA §4.2 and SyncBridge §3.1 continue onto page 2.
""")

code(r"""
cross = [p for p in run.parents if p.page_end > p.page]
print("parents spanning pages:", len(cross), "of", len(run.parents))
for sp, number in ((SLA, "4.2"), ("support_guides/syncbridge-e03-guide-v2.1.pdf", "3.1")):
    p = next((x for x in run.parents if x.source_path == sp and x.section_number == number), None)
    if p is None:
        print("not found:", sp, number); continue
    print(f"\n{p.parent_id}  {p.source_file} · {p.section} · pages {p.page}-{p.page_end} · {len(p.child_ids)} children")
    print(textwrap.indent(p.original_text[:900], "  "))
""")

# =============================================================================== step 7
md(r"""
## Step 7 · Extract document metadata

Deterministic extraction reads the **printed labels** (Version, Effective year, Region, Plan, Document type,
Status, Product, error code). Schema-based LlamaExtract uses the same field definitions and only fills gaps;
disagreements are flagged for review. Document version `2.1` is kept distinct from product version `v2.1`.
Missing fields stay `null` with a review note; nothing is guessed from file names, and unknown scope is not
defaulted to Global / All plans.
""")

code(r"""
from nimbus.adapters.llamacloud import metadata_schema
print("shared field schema:", list(metadata_schema()["properties"]))
print(f"\n{'document':62s} {'type':14s} {'version':8s} {'year':5s} {'region':7s} {'plan':10s} {'product':11s} "
      f"{'prod ver':8s} notes")
for a in run.accepted:
    m = run.metadata[a.source_path]
    print(f"{a.source_path:62s} {str(m.document_type):14s} {str(m.document_version):8s} {str(m.effective_year):5s} "
          f"{str(m.region):7s} {str(m.plan):10s} {str(m.product):11s} {str(m.product_version):8s} "
          f"{'; '.join(m.review_notes)[:60]}")
""")

code(r"""
extracted = {}
if RUN_CLOUD["llamaextract"]:
    from nimbus.adapters.llamacloud import LlamaExtractClient, to_metadata
    _key = get_key("llamacloud", "LlamaCloud API key (used for this call only): ")
    try:
        client = LlamaExtractClient(_key)
        for sp in (SLA, "support_guides/syncbridge-e03-guide-v2.1.pdf"):     # small sample: credits
            values, credits = client.extract(ROOT / sp, metadata_schema())
            extracted[sp] = to_metadata(values)
            ctx.llamaextract_metadata[sp] = extracted[sp]
    finally:
        del _key, client
    for sp, meta in extracted.items():
        det = run.metadata[sp]
        diff = {f: (getattr(det, f), getattr(meta, f)) for f in ("document_type", "document_version", "effective_year",
                "region", "plan", "product", "product_version") if getattr(det, f) != getattr(meta, f)}
        print(sp, "-> disagreements (deterministic, LlamaExtract):", diff or "none")
else:
    print("UNEXECUTED: LlamaExtract (no key this run). Records use the deterministic printed labels only.")
""")

# =============================================================================== steps 8-9
md(r"""
## Steps 8-9 · Child dictionaries that inherit context without overwriting text

Each child has a stable `chunk_id`, its `parent_id`, `original_text`, `search_text`, `source_file` and its
**own** page range: a child on one page keeps a one-page range even when its parent spans two. Document and
parent metadata are added beside the text, never into it. `section` names the parent's section; it does not
claim that every clause of the parent is in this child.
""")

code(r"""
cross_ids = {p.parent_id for p in cross}
child_on_one_page = next(c for c in run.children if c.parent_id in cross_ids and c.page == c.page_end)
p = next(x for x in run.parents if x.parent_id == child_on_one_page.parent_id)
print(f"parent {p.parent_id}: pages {p.page}-{p.page_end}")
print(f"child  {child_on_one_page.chunk_id}: pages {child_on_one_page.page}-{child_on_one_page.page_end} "
      "(its own span, not the parent's)")
print("\nchild record (enrichment and metadata shown separately from the text):")
rec = child_on_one_page.model_dump(mode="json")
for k in ("chunk_id", "parent_id", "source_path", "source_file", "section", "page", "page_end", "chunk_method",
          "token_count"):
    print(f"  {k:14s} {rec[k]}")
print("  metadata      ", {k: v for k, v in rec["metadata"].items() if v not in (None, [])})
print("  original_text ", rec["original_text"][:200].replace("\n", " "), "...")
from nimbus.layout import normalise_line
def only_header(c):
    lines = [normalise_line(x) for x in c.original_text.splitlines() if x.strip()]
    return bool(lines) and all(x in run.layout(c.source_path).headers for x in lines)
dupes = sum(only_header(c) for c in run.children)
print("\nchildren that are only a repeated page header:", dupes)
""")

# =============================================================================== step 10
md(r"""
## Step 10 · Grounded enrichment

A visible Pydantic schema (`title: str`, `summary: str`, `keywords: list[str]`, `questions: list[str]`).
The default is **extractive** (sentences taken from the passage). Optional LLM enrichment through LangChain
`ChatOpenAI` → OpenRouter is validated: any number, ID, version or entitlement not in the passage, or a
dropped exclusion, rejects the result and the extractive version is kept. Enrichment is a search aid stored
apart from `original_text`; it is never shown as evidence.
""")

code(r"""
from nimbus.models import ChildEnrichment
from nimbus.adapters.llm import EnrichmentItem, llm_problems
print("schema:", json.dumps(ChildEnrichment.model_json_schema()["properties"], indent=1)[:600])
c = next(x for x in run.children if x.source_path == "access_policies/access-policy-2026.pdf"
         and x.section.startswith("2.1"))
print("\npassage:", c.original_text[:220].replace("\n", " "), "...")
print("extractive enrichment for", c.chunk_id, "->", c.enrichment.model_dump())
bad = c.enrichment.model_copy(update={"summary": c.enrichment.summary + " Customers always get a 50% cash refund."})
print("validation of a made-up entitlement:", llm_problems(c, bad))
""")

code(r"""
if RUN_CLOUD["llm_enrichment"]:
    from nimbus.adapters.base import JsonCache, Throttle, UsageMeter
    from nimbus.adapters.llm import LangChainCaller, enrich_children
    _key = get_key("llm", "OpenRouter API key (used for this call only): ")
    try:
        caller = LangChainCaller(_key, LLM_BASE_URL, LLM_MODEL)
        enriched, report = enrich_children(run.children[:8], caller, JsonCache(OUT_DIR / ".session" / "cache"),
                                           UsageMeter(), Throttle(), limit=8)
    finally:
        del _key, caller
    print(f"LLM enriched {report.enriched}, cached {report.cached}, rejected {len(report.rejected)} "
          f"(kept extractive): {report.rejected}")
    for e in enriched[:3]:
        print(e.chunk_id, e.enrichment.mode, "->", e.enrichment.summary[:150])
else:
    print("UNEXECUTED: LLM enrichment (no key this run). All children keep validated extractive enrichment:",
          s["enrichment_modes"])
""")

# =============================================================================== step 11
md(r"""
## Step 11 · Inspect and save before indexing

Three accepted children are inspected: one with an exclusion, one with a table-derived fact and one with a
cross-page relationship. Then every child must resolve to a saved parent and source pages, and no
quarantined content may appear in accepted records. Files are saved next to the code, not in the data
folder.
""")

code(r"""
from nimbus.inspection import required_inspections
for i in required_inspections(run.children, run.parents):
    c = i.child
    print(f"--- {i.kind}: {c.chunk_id} (parent {c.parent_id}) · {c.source_file} p{c.page}-{c.page_end}")
    print("why        :", i.why)
    print("original   :", c.original_text[:300].replace("\n", " | "))
    print("search     :", c.search_text[:300].replace("\n", " | "))
    print("metadata   :", c.metadata.model_dump(exclude_none=True, exclude={"review_notes"}))
    print("parent span:", f"{i.parent.section} p{i.parent.page}-{i.parent.page_end}\n")
""")

code(r"""
from nimbus.quality import run_quality_checks
from nimbus.pipeline import save_run, processing_manifest

for q in run_quality_checks(run):
    print(f"{'PASS' if q.ok else 'FAIL'}  {q.name}: {q.detail}")
parent_ids = {p.parent_id for p in run.parents}
assert all(c.parent_id in parent_ids for c in run.children), "a child has no saved parent"
held_text = {a.source_path for a in run.held}
assert not any(c.source_path in held_text for c in run.children), "quarantined content in accepted records"

save_run(run, OUT_DIR)
ctx.core_out_dir = OUT_DIR
# Add the actual index name and this run's namespace to the rules-only manifest (no keys, no outcomes).
pm = processing_manifest(run)
pm["index"].update({"namespace": NAMESPACE,
                    "store_used": "pinecone" if RUN_CLOUD["pinecone"] else "in-memory (Pinecone UNEXECUTED)"})
pm["embedding"]["query_preprocessing"] = "same model; the question text is embedded as typed"
(OUT_DIR / "processing_manifest.json").write_text(json.dumps(pm, indent=2, ensure_ascii=False), encoding="utf-8")
for name in ("parents.json", "children.json", "quarantine.json", "processing_manifest.json"):
    print(f"saved {name:26s} {(OUT_DIR / name).stat().st_size / 1024:8,.0f} KB")
print("quarantine.json:", [q["source_file"] for q in json.loads((OUT_DIR / "quarantine.json").read_text("utf-8"))])
""")

# =============================================================================== vectors
md(r"""
## Build the vector collection (from the saved files)

The in-memory build objects are **deleted** and `children.json` / `parents.json` are reloaded from disk,
so this stage proves the hand-off works on its own.

* **Embed:** `search_text` with `sentence-transformers/paraphrase-MiniLM-L6-v2` (384 dimensions). Queries use
  the same model.
* **Package:** `{id, values, metadata}` with `chunk_id` as the id; flat metadata, lists of strings kept as
  lists, nulls omitted. Dimensions, non-empty text and duplicates are validated before upload.
* **Upsert:** index `nimbusdesk-support-knowledge-384`, cosine, this session's namespace; batches of 100;
  the vector count must equal the accepted unique child ids, with zero vectors from held documents.
""")

code(r"""
held_sources = {a.source_path for a in run.held}          # identity only, kept for the leakage check
del run, ctx.core_run                                      # clear the build objects
from nimbus.pipeline import load_records
parents, children = load_records(OUT_DIR)
print("reloaded from disk:", len(parents), "parents,", len(children), "children")

from nimbus.indexing import build_vectors, validate_vectors, vector_metadata, FILTER_FIELDS
vectors = build_vectors(children[:2], embedder)
v = vectors[0]
print("vector keys in order:", list(v))
print("id:", v["id"], "| dimensions:", len(v["values"]))
print("metadata fields:", sorted(v["metadata"]))
print("hard filter fields (exact match):", FILTER_FIELDS)
print("validation problems:", validate_vectors(vectors) or "none")
""")

code(r"""
from nimbus.indexing import InMemoryStore, index_children
if RUN_CLOUD["pinecone"]:
    from nimbus.indexing import PineconeStore
    _key = get_key("pinecone", "Pinecone API key (used for this session's client only): ")
    try:
        store = PineconeStore(_key)
    finally:
        del _key
    store.delete_namespace(NAMESPACE)      # a rebuild replaces this knowledge base's vectors, never mixes runs
else:
    print("UNEXECUTED: Pinecone upsert (no key this run). Using the in-memory store: same vectors, same filters.")
    store = InMemoryStore()
index_report = index_children(children, embedder, store, NAMESPACE, held_sources)
ctx.vector_store, ctx.index_report, ctx.index_records = store, index_report, (parents, children)
print(f"store {index_report.store}: {index_report.count} vectors / {index_report.expected} unique child ids · "
      f"{index_report.batches} batches · {index_report.held_hits} vectors from held documents · "
      f"reconciled {index_report.reconciled}")
assert index_report.reconciled and index_report.held_hits == 0
kb_file = write_kb_manifest(OUT_DIR, run_id=RUN_ID, report=index_report, embedder_name=embedder.name,
                            held=held_sources)
print("hand-off for notebook 2:", kb_file.name, json.loads(kb_file.read_text("utf-8")))
""")

# =============================================================================== retrieval
md(r"""
## Retrieve evidence for a support request

`retrieve(question, context)`:

* **A. Decide what can apply.** Context fields pick the document family and the exact filter; wording only
  routes the family when context is silent. A two-year comparison runs one labelled search per year. The
  Global / All plans SyncBridge guide is allowed for its product and version only.
* **B. Retrieve children** inside the filter (dense MiniLM ranks fused with BM25 over the same filtered
  children; `top_k` = 5).
* **C. Resolve parents** by `parent_id`, deduplicated, with continuation pages, and verify every hit carries
  the requested labels.
* **D. Return evidence, clarify or report a gap.** Nothing is relaxed or substituted.
""")

code(r"""
from nimbus.retrieval import Retriever
retriever = Retriever(store, embedder, children, parents, NAMESPACE, TOP_K)
SAMPLES = {q["id"]: q for q in json.loads((ROOT / "sample_questions.json").read_text("utf-8"))["questions"]}

def show(bundle, parents_shown=2, chars=350):
    # Ranked children (order = fused dense + BM25 rank; score = vector similarity), then parent context
    # with sections that continue across a page break listed first.
    print(f"Q: {bundle.question}\ncontext: {bundle.context}\nstatus: {bundle.status.upper()}")
    for w in bundle.warnings: print("note:", w)
    if bundle.missing: print("missing context:", bundle.missing, "| options:", bundle.options[:4])
    for srch in bundle.searches:
        print(f"\n[{srch.label}] filter = {json.dumps(srch.flt)}")
        if srch.note: print("  ", srch.note)
        for h in srch.hits:
            m = h.metadata
            print(f"  #{h.rank} score {h.score:.3f} · {m['source_file']} v{m.get('document_version')} · "
                  f"p{m['page']}-{m['page_end']} · parent {m['parent_id']} · chunk {h.chunk_id} · "
                  f"applicable {h.applicable}")
            print("     ", (h.child.original_text if h.child else m["original_text"])[:chars].replace("\n", " | "))
        for pv in sorted(srch.parents, key=lambda pv: not pv.continuation)[:parents_shown]:
            p = pv.parent
            print(f"  PARENT {p.parent_id} · {p.section} · p{p.page}-{p.page_end}"
                  f"{' (continues across pages)' if pv.continuation else ''}")
            print("     ", p.original_text[:chars * 2].replace("\n", " | "))

def ask(qid, **over):
    q = SAMPLES[qid]
    return retriever.retrieve(q["question"], {**q["context"], **over}, baseline=True)
""")

md("### Unfiltered baseline vs a year filter (Q01: APAC Standard recovery, 2026)")
code(r"""
b = ask("Q01")
print("UNFILTERED BASELINE (similarity alone; shown only to explain why filters matter):")
for h in b.baseline[:TOP_K]:
    m = h.metadata
    print(f"  #{h.rank} {h.score:.3f} {m['source_file']} year={m.get('effective_year')} region={m.get('region')} "
          f"plan={m.get('plan')} {'<- out of scope' if h.mismatches else ''}")
print()
show(b)
""")

md("### Plan + region filter, table-derived result (Q04: EMEA Enterprise response table)")
code('show(ask("Q04"))')

md("### Product + version filter, cross-page procedure (Q09: SyncBridge v2.1, E03)")
code('show(ask("Q09"), parents_shown=1, chars=500)')

md("### Two-version comparison (Q02: 2025 vs 2026 recovery rules, one labelled search per year)")
code('show(ask("Q02"), parents_shown=0)')

md("### Cross-page clause with parent expansion (Q06: APAC SLA claim conditions continue on page 2)")
code('show(ask("Q06"), parents_shown=1, chars=500)')

md("### Report a gap: E30, and E03 on SyncBridge v2.0 (Q10, Q11)")
code(r"""
for qid in ("Q10", "Q11"):
    b = ask(qid)
    print(f"{qid}: {b.status} | hits returned: {len(b.hits)}")
    for w in b.warnings: print("   ", w)
    print()
""")

md("### Ask for missing context: P1 response time with no plan or region (Q13)")
code(r"""
b = ask("Q13")
print(b.status, "| missing:", b.missing)
print("scopes the corpus offers:", b.options)
""")

# =============================================================================== evaluation
md(r"""
## Evaluation: Q1-Q13 and all 50 sample questions

All questions are retrieved first; only then does `nimbus/evaluation.py` (the only module that reads
`instructor_answer_key.json`) score them. A supported case passes when the required source pages appear in
the top-k children or their expanded parents, the expected quotes appear in the shown `original_text`,
every hit is applicable, and comparisons keep separate groups. Unsupported cases must return the stated gap
or clarification. A file name alone is never counted as evidence.
""")

code(r"""
from nimbus.evaluation import evaluate, summary, gates, export_rows, to_csv, to_json, report_markdown, by_tag
t0 = time.time()
results = evaluate(ROOT, retriever, held_sources, top_k=TOP_K, baseline=True)
info = {"store": index_report.store, "embedder": embedder.name, "top_k": TOP_K, "namespace": NAMESPACE,
        "run_id": RUN_ID,
        "seconds": round(time.time() - t0, 1), "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cloud_steps": {k: ("executed" if v else "UNEXECUTED") for k, v in RUN_CLOUD.items()}}
sm = summary(results)
print({k: sm[k] for k in ("questions", "passed", "behaviour_ok", "evidence_recall", "quote_recall",
                          "applicability_precision", "quarantine_leakage", "brief_passed", "mrr")})
for g in gates(results, None):
    print(f"{'MET ' if g.ok else 'MISS'} {g.name}: {g.actual} (target {g.target})")
""")

code(r"""
# Results table for the brief's cases Q1-Q13 (14 pack questions: brief Q10 is asked twice, so brief Q13 is
# pack Q14): explicit context, actual filters, sources/pages, ids, pass/fail, explanation.
import pandas as pd
rows = [r for r in export_rows(results, TOP_K) if r["brief_id"]]
table = pd.DataFrame([{
    "brief": r["brief_id"], "id": r["question_id"], "context": r["context"],
    "expected": r["expected_behavior"], "returned": r["actual_status"],
    "pass": "PASS" if r["pass"] else "FAIL", "filters": r["filters"][:120],
    "sources/pages": r["pages"][:120], "chunk_ids": r["chunk_ids"][:60], "parent_ids": r["parent_ids"][:60],
    "explanation": r["explanation"][:160]} for r in rows])
pd.set_option("display.max_colwidth", 160)
table
""")

code(r"""
failed = [r for r in results if not r.passed]
print(f"{len(failed)} of {len(results)} questions did not fully pass (reported honestly, reasons below):")
for r in failed:
    print(f"  {r.question_id} expected {r.expected_behavior}, returned {r.actual_status}: {r.explanation[:200]}")
print("\nmetrics by tag (first 12):")
pd.DataFrame(by_tag(results)).head(12)
""")

md(r"""
### Studies: unfiltered vs filtered, top_k sweep, chunking methods

* **Unfiltered vs filtered:** how often similarity alone would put another edition, plan, region or
  product into the top-k.
* **top_k 3 / 5 / 10:** recall and applicability as the cut-off changes.
* **Chunking:** the same parents, labels, filters and questions with fixed, overlapping and recursive
  children instead of semantic ones. The re-cut needs page geometry, which is not saved, so the core is
  rebuilt for this study only.
""")

code(r"""
from nimbus import studies
study = {"unfiltered": studies.unfiltered_study(results),
         "top_k": studies.top_k_sweep(ROOT, retriever, held_sources)}
core_for_study = run_core(ROOT, corpus, embedder)
study["chunking"] = studies.chunking_study(ROOT, core_for_study, embedder, held_sources, TOP_K)
if RUN_CLOUD["pinecone"]:
    # Parity: the same 50 questions against Pinecone and against an exact in-memory copy of the same vectors.
    offline_store = InMemoryStore()
    index_children(children, embedder, offline_store, NAMESPACE, held_sources)
    offline = Retriever(offline_store, embedder, children, parents, NAMESPACE, TOP_K)
    study["parity"] = studies.parity(ROOT, retriever, offline, TOP_K)
else:
    print("UNEXECUTED: Pinecone vs in-memory parity (no Pinecone key this run).")
for name, rows in study.items():
    print(f"\n== {name}")
    print(pd.DataFrame(rows).to_string(index=False))
""")

md(r"""
### Cited answers for the brief's cases

With an OpenRouter key, each brief case gets a short answer written only from the shown passages. Every
sentence must cite a passage; a sentence whose numbers or IDs are not in its cited passages, or that adds
a promise they do not make, is blocked and not shown. Gaps and clarifications are answered without a model.
""")

code(r"""
from nimbus.answer import answer
from nimbus.retrieval import CLARIFY, INSUFFICIENT
from nimbus.adapters.base import Throttle, UsageMeter
caller = None
if RUN_CLOUD["llm_enrichment"]:
    from nimbus.adapters.llm import LangChainCaller
    _key = get_key("llm", "OpenRouter API key (used for these answers only): ")
    try:
        caller = LangChainCaller(_key, LLM_BASE_URL, LLM_MODEL)
    finally:
        del _key
else:
    print("UNEXECUTED: LLM cited answers (no OpenRouter key). Gaps and clarifications still answer below.")
throttle, answer_meter, answer_rows = Throttle(), UsageMeter(), []
for r in [r for r in results if r.brief_id]:
    bundle = retriever.retrieve(r.question, r.context, top_k=TOP_K)
    use_model = caller is not None and bundle.status not in (CLARIFY, INSUFFICIENT)
    try:
        res = throttle.call(lambda: answer(bundle, caller), answer_meter) if use_model else answer(bundle, None)
    except Exception as exc:
        print(f"{r.brief_id}: answer failed ({type(exc).__name__})")
        continue
    answer_rows.append({"brief": r.brief_id, "status": res.status, "sentences shown": len(res.shown),
                        "blocked": len(res.blocked)})
    print(f"\n{r.brief_id} [{bundle.status} -> {res.status}] {r.question}")
    for sent in res.shown:          # not `s`: that name holds the run summary used by the acceptance checks
        print("  ·", sent.text, "[" + ", ".join(sent.citations) + "]")
    for sent in res.blocked:
        print("  ✕ blocked:", "; ".join(sent.problems))
    if res.note:
        print("  note:", res.note)
caller = None
print()
print(pd.DataFrame(answer_rows).to_string(index=False))
""")

code(r"""
# Save the results table, the evaluation report and the run report next to the other outputs.
(OUT_DIR / "retrieval_results.csv").write_text(to_csv(results, TOP_K), encoding="utf-8")
(OUT_DIR / "retrieval_results.json").write_text(to_json(results, TOP_K, info), encoding="utf-8")
(OUT_DIR / "eval_report.md").write_text(report_markdown(results, info, study, None), encoding="utf-8")

# A readable results table for the brief's cases Q1-Q13 (the CSV/JSON above hold all 50 with every column),
# and the questions file it refers to, copied from the pack (read only) so the submission is self-contained.
import shutil
shutil.copyfile(ROOT / "sample_questions.json", OUT_DIR / "sample_questions.json")
def cell(x):
    return str(x).replace("|", "\\|").replace("\n", " ")
lines = ["# Results table: Q1-Q13", "",
         f"Store {info['store']} · embedder {info['embedder']} · top_k {TOP_K} · cloud steps {info['cloud_steps']}", "",
         "| Brief | Pack ID | Question | Context | Expected | Returned | Pass | Filters sent | Source files / pages "
         "| Chunk IDs | Parent IDs | Why |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in export_rows(results, TOP_K):
    if r["brief_id"]:
        lines.append(f"| {r['brief_id']} | {r['question_id']} | {cell(r['question'])} | `{cell(r['context'])}` | "
                     f"{r['expected_behavior']} | {r['actual_status']} | "
                     f"{'PASS' if r['pass'] else 'FAIL'} | `{cell(r['filters'])}` | {cell(r['pages'])} | "
                     f"{cell(r['chunk_ids'])} | {cell(r['parent_ids'])} | {cell(r['explanation'])} |")
(OUT_DIR / "results_table_Q1_Q13.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
# The study rebuild is deterministic: same inputs, same records. Check that, then let it carry the saved
# build's run id so run_report.md names the knowledge base that was indexed.
assert sorted(c.chunk_id for c in core_for_study.children) == sorted(c.chunk_id for c in children)
core_for_study.run_id = RUN_ID
ctx.core_run = core_for_study
ctx.evaluation = {"results": results, "info": info, "studies": study, "previous_recall": None}
from app_support.run_report import save_run_report, scan_for_keys
save_run_report(ctx)
for name in sorted(p.name for p in OUT_DIR.iterdir() if p.is_file()):
    print(f"{name:28s} {(OUT_DIR / name).stat().st_size / 1024:8,.0f} KB")
""")

# =============================================================================== acceptance
md("## Acceptance checks")
code(r"""
checks = {
    "original PDFs unchanged (SHA-256)": all(hashlib.sha256((ROOT / k).read_bytes()).hexdigest() == v
                                             for k, v in INPUT_SHA.items()),
    "27 accepted / 3 quarantined": (CORE_SUMMARY["accepted"], CORE_SUMMARY["quarantined"]) == (27, 3),
    "vector count == accepted unique child ids": index_report.count == index_report.expected,
    "zero vectors from quarantined documents": index_report.held_hits == 0,
    "every child resolves to a saved parent": all(c.parent_id in {p.parent_id for p in parents} for c in children),
    "quarantine leakage 0 in retrieval": sm["quarantine_leakage"] == 0,
    "brief Q10 reports a coverage gap": all(r.behaviour_ok for r in results if r.brief_id == "Q10"),
    "brief Q12 handles missing context": all(r.behaviour_ok for r in results if r.brief_id == "Q12"),
    "all 13 brief cases in the results table": {r.brief_id for r in results if r.brief_id}
                                               == {f"Q{i}" for i in range(1, 14)},
    "all release gates met": all(g.ok for g in gates(results, None)),
    "no key in any saved file": not scan_for_keys(ctx, OUT_DIR),
    "nothing written into the data folder": not any(p.stat().st_mtime > ctx.created_at
                                                    for p in ROOT.glob("*.json")),
}
for name, ok in checks.items():
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
print("\ncloud steps:", info["cloud_steps"])
""")

md(r"""
**What this run proves and what it does not.** With every `RUN_CLOUD` switch off, this is the brief's
*local baseline*: discovery, trust gate, pypdf parsing, cleaning, the four-way chunking comparison, parents
and children, deterministic metadata, extractive enrichment, saved and reloaded records, MiniLM embeddings
and an in-memory index with the same filters, then filtered retrieval and the full evaluation.
LlamaParse, LlamaExtract, LLM enrichment and the Pinecone upsert are marked **UNEXECUTED** above; switch
them on with keys to complete the cloud run.

**Next:** open `02_query_ui.ipynb`. It starts the Streamlit UI on this knowledge base (`knowledge_base.json`
in the output folder): load it on Session Setup, then ask questions in Evidence Console.
""")


# =============================================================================== notebook 2: query UI
TARGET[0] = CELLS2

md(r"""
# NimbusDesk · query the knowledge base

This notebook starts the Streamlit UI on the knowledge base that `01_build_knowledge_base.ipynb` saved
(`knowledge_base.json`, `parents.json`, `children.json`, `quarantine.json`). Nothing is parsed or rebuilt:
you type a support question with the customer's context and get the filtered, cited evidence.

**What you do**

1. Run the cells in order. The last one prints an `https://….trycloudflare.com` link.
2. In the app, **Session Setup → 4 · Query a saved knowledge base** is pre-filled with notebook 1's folder.
   Choose *Notebook 1's Pinecone index* (type your Pinecone key in section 2) or *Rebuild in memory* (no key),
   then **Load knowledge base**.
3. Click **Ask a question → Evidence Console**. Pick the customer's year / region / plan or product /
   version (or start from a sample question), then **Retrieve**. The exact filter is shown; missing context is
   asked for; a scope the pack does not cover is reported as a gap, never substituted.
4. Optional: add an OpenRouter key for a short cited answer under the evidence, checked sentence by sentence
   against the shown passages. **Compare Editions** shows two years or versions side by side; **Evaluation**
   reruns the 50 sample questions against this index.

**Keys are never entered in this notebook.** You type them into the app; they stay in that browser tab's
memory and are wiped by *Forget keys*. The optional passphrase below protects the public link.
""")

code(r"""
# 1 · Mount Drive and find the data folder, the code and notebook 1's knowledge base
from google.colab import drive
drive.mount("/content/drive", force_remount=True)

import json, pathlib
colab_nb = pathlib.Path("/content/drive/MyDrive/Colab Notebooks")
DRIVE_PROJECT = next(p for p in (colab_nb / "nimbusdesk_data" / "Mini_Project",
                                 colab_nb / "nimbus_data" / "Mini_Project") if p.is_dir())
# The pack: manifest.json + the four document folders (read only); prefer the copy with the answer key.
packs = [p for p in (DRIVE_PROJECT / "nimbusdesk_data", DRIVE_PROJECT.parent, DRIVE_PROJECT / "data_mini_project")
         if (p / "manifest.json").is_file()]
DATA_DIR = next((p for p in packs if (p / "instructor_answer_key.json").is_file()), packs[0])
KB_DIR = DRIVE_PROJECT / "nimbus_kb"                  # written by notebook 1
APP_SRC = DRIVE_PROJECT / "nimbusdesk-studio"         # the code folder, or nimbusdesk-studio.zip next to it
print("project:", DRIVE_PROJECT, "| data:", DATA_DIR.relative_to(colab_nb))

assert (DATA_DIR / "manifest.json").is_file(), f"Data folder not found: {DATA_DIR}"
for name in ("knowledge_base.json", "parents.json", "children.json", "quarantine.json"):
    assert (KB_DIR / name).is_file(), f"{name} missing in {KB_DIR}: run 01_build_knowledge_base.ipynb first"
kb = json.loads((KB_DIR / "knowledge_base.json").read_text())
print(f"knowledge base built {kb['built_at']} · {kb['children']} children · store {kb['store']} · "
      f"namespace {kb['namespace']} · reconciled {kb['reconciled']}")
""")

code(r"""
# 2 · Copy the app code to local disk (faster than running from Drive) and install it
import shutil, subprocess, sys
APP_DIR = pathlib.Path("/content/app")
shutil.rmtree(APP_DIR, ignore_errors=True)
if not APP_SRC.is_dir():
    import zipfile
    zipfile.ZipFile(DRIVE_PROJECT / "nimbusdesk-studio.zip").extractall(APP_DIR)
else:
    shutil.copytree(APP_SRC, APP_DIR, ignore=shutil.ignore_patterns(".venv", ".git", "__pycache__", "submission",
                                                                     "nimbus_runs"))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(APP_DIR / "requirements.txt")], check=True)
print("app ready:", sorted(p.name for p in APP_DIR.iterdir())[:12])
""")

code(r"""
# 3 · Optional passphrase for the public link (recommended). Only its SHA-256 is passed to the app.
import getpass, hashlib
phrase = getpass.getpass("App passphrase (blank for none): ")
PASS_HASH = hashlib.sha256(phrase.encode()).hexdigest() if phrase else ""
del phrase
print("passphrase gate:", "on" if PASS_HASH else "off")
""")

code(r"""
# 4 · Start the UI on the knowledge base and open a Cloudflare quick tunnel
import os, re, time, urllib.request
subprocess.run("pkill -f 'streamlit run' ; pkill -f cloudflared", shell=True)
env = dict(os.environ, DATA_DIR=str(DATA_DIR), NIMBUS_KB_DIR=str(KB_DIR), NIMBUS_RUNS_DIR="/content/nimbus_runs")
if PASS_HASH:
    env["NIMBUS_PASSPHRASE_SHA256"] = PASS_HASH
log = open("/content/streamlit.log", "w")
subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", "8501",
                  "--server.headless", "true", "--browser.gatherUsageStats", "false"],
                 cwd=APP_DIR, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
for _ in range(90):
    try:
        if urllib.request.urlopen("http://localhost:8501/_stcore/health", timeout=2).read() == b"ok":
            break
    except Exception:
        time.sleep(1)
else:
    raise RuntimeError("Streamlit did not start; see /content/streamlit.log")

cf = pathlib.Path("/content/cloudflared")
if not cf.exists():
    urllib.request.urlretrieve(
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", cf)
    cf.chmod(0o755)
tlog = open("/content/tunnel.log", "w")
subprocess.Popen([str(cf), "tunnel", "--no-autoupdate", "--url", "http://localhost:8501"],
                 stdout=tlog, stderr=subprocess.STDOUT, start_new_session=True)
url = None
for _ in range(60):
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", pathlib.Path("/content/tunnel.log").read_text())
    if m:
        url = m.group(0)
        break
    time.sleep(1)
print("Open the NimbusDesk query UI:", url or "tunnel not ready; see /content/tunnel.log")
print("Then: Session Setup → 4 · Query a saved knowledge base → Load knowledge base → Evidence Console")
""")

code(r"""
# 5 · Keep-alive and recent app log (stop this cell any time; the app keeps running)
try:
    while True:
        print(subprocess.run(["tail", "-n", "5", "/content/streamlit.log"], capture_output=True, text=True).stdout)
        time.sleep(60)
except KeyboardInterrupt:
    print("Stopped tailing. The app is still running.")
""")

code(r"""
# 6 · Optional: copy what this UI session saved (evaluation results, run report) to Drive.
#     Goes next to the knowledge base, never into the data folder. Run Report has already scanned these
#     files for keys; the copy is refused if that scan found one.
import time
runs = sorted(pathlib.Path("/content/nimbus_runs").glob("*/outputs/*"), key=lambda p: p.stat().st_mtime)
assert runs, "Nothing saved yet: run Evaluation (or Inspect & Save) in the app first."
latest = runs[-1]
report = latest / "run_report.md"
assert not (report.is_file() and "KEY FOUND" in report.read_text("utf-8")), "Run Report found a key; not copied."
dest = KB_DIR / "query_runs" / time.strftime("%Y%m%d-%H%M%S")
shutil.copytree(latest, dest)
print("copied", sorted(p.name for p in dest.iterdir()), "to", dest)
""")

TARGET[0] = CELLS


def build(cells: list[tuple[str, str]]) -> nbformat.NotebookNode:
    nb = new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.metadata["colab"] = {"provenance": [], "toc_visible": True}
    nb.cells = [new_markdown_cell(t) if kind == "md" else new_code_cell(t) for kind, t in cells]
    return nb


def main() -> None:
    NB1.parent.mkdir(parents=True, exist_ok=True)
    nb1, nb2 = build(CELLS), build(CELLS2)
    if "--nb2-only" in sys.argv:   # refresh notebook 2 without touching notebook 1's executed outputs
        nbformat.write(nb2, NB2)
        print(f"wrote {NB2.relative_to(ROOT)} ({len(nb2.cells)} cells)")
        return
    if "--execute" in sys.argv:
        from nbclient import NotebookClient

        NotebookClient(nb1, timeout=3600, kernel_name="python3",
                       resources={"metadata": {"path": str(NB1.parent)}}).execute()
    nbformat.write(nb1, NB1)
    nbformat.write(nb2, NB2)   # Colab only (mounts Drive, opens a tunnel): never executed here
    for path, nb in ((NB1, nb1), (NB2, nb2)):
        print(f"wrote {path.relative_to(ROOT)} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
