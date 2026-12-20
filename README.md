# NimbusDesk Studio

> **Public code-only edition.** This repository holds the code, tests, notebooks (without outputs) and
> design docs. Run outputs (`submission/`), the per-question evaluation logs (`docs/eval_log_50.md`,
> `docs/ui_query_test_50.md`) and
> notebook outputs are not included because they reproduce the course's document pack and answer key.
> Run notebook 1 against your own copy of the pack to produce them.

**Hosted app: https://nimbusdesk-studio.streamlit.app** (public, query only; see [Hosted app](#hosted-app))

A Streamlit app for the NimbusDesk Support Knowledge Pipeline. The full pipeline runs inside Google Colab, reads the 30-PDF pack from your mounted Drive, and is opened through a Cloudflare quick tunnel.

**Status: M0–M6 built.** Every screen is live: the build stages (trust gate, parsing, cleaning, chunking, hierarchy, metadata, enrichment, inspect & save, index), the agent's view (Evidence Console with an optional cited answer, Compare Editions), and the observe stages (Evaluation, Run Monitor, Run Report). Cloud steps run only with this session's keys; without them the app works offline and labels those steps "not run".

## Run it in Colab: two notebooks

1. On Drive, keep the pack with its folders intact and put the code zip and the two notebooks next to it:
   ```
   Colab Notebooks/nimbusdesk_data/Mini_Project/       (nimbus_data/Mini_Project also works)
     nimbusdesk_data/        manifest.json, sample_questions.json, instructor_answer_key.json,
                             access_policies/ service_agreements/ support_guides/ internal_memos/
     nimbusdesk-studio.zip   this repo (or the unzipped nimbusdesk-studio/ folder)
     01_build_knowledge_base.ipynb   02_query_ui.ipynb
   ```
   The notebooks pick the pack folder that has the answer key (`Mini_Project/nimbusdesk_data`, else the parent, else `data_mini_project`). The four folders must stay separate; a flattened copy is rejected. Nothing ever writes into the pack.
   Keys: add `PINECONE_API_KEY`, `OPENROUTER_API_KEY` and `LLAMA_CLOUD_API_KEY` to Colab **Secrets** and allow notebook access. A cloud step runs only when its secret is present.
2. **`notebook/01_build_knowledge_base.ipynb`** (the graded notebook): business framing, steps 1–11 of the brief (discovery, trust gate, parser comparison, cleaning, chunking comparison, cross-page parents, metadata, enrichment, saved-file reload), then embeddings, the index (Pinecone, or in-memory without a key), reconciliation, the 50-question evaluation, the studies and the acceptance checks. It saves everything to `Mini_Project/nimbus_kb/`. A cloud step runs when its key is in Colab Secrets (read inside that cell, then deleted; `getpass` if the secret is missing); without a key it prints `UNEXECUTED`. With Pinecone and OpenRouter keys it also runs the live 50-question evaluation, the Pinecone vs in-memory parity check and cited answers for the brief cases.
3. **`notebook/02_query_ui.ipynb`**: starts the Streamlit app on `nimbus_kb/` and prints a `https://….trycloudflare.com` link. In the app: **Session Setup → 4 · Query a saved knowledge base → Load knowledge base**, then **Evidence Console**. Choose *Notebook 1's Pinecone index* (your Pinecone key, read only) or *Rebuild in memory* (no key). Nothing is parsed or re-chunked. Cell 6 copies what the UI session saved to `nimbus_kb/query_runs/`.

The app can also run the whole build itself (Session Setup → Trust Gate → … → Index Builder) for a session that starts from the PDFs.

The executed notebook 1 and its outputs from an offline run (MiniLM, in-memory index) are in `notebook/` and `submission/`.

## Hosted app

https://nimbusdesk-studio.streamlit.app runs on Streamlit Community Cloud from `hosted/streamlit_app.py`, on the knowledge base saved in `submission/`. It is deployed from a private repository that includes that folder; this public edition does not, so `hosted/` cannot answer questions until you add a knowledge base built with notebook 1.

1. **Session Setup → 4 · Query a saved knowledge base → Load knowledge base** (already pointed at the right folder, no key needed).
2. **Ask a question → Evidence Console**.

- The link is public: anyone who has it can read the document passages the app returns.
- It is for querying. The PDF pack and the answer key are not deployed, so the build stages and Evaluation need Colab or a local run.
- The app sleeps after a period without visitors; the next visitor wakes it with a button and waits while it starts.
- A push to `main` of the private repository redeploys it. `hosted/requirements.txt` installs CPU-only torch; Colab keeps using the root `requirements.txt`.

## API keys

You enter keys in the app, never in the notebook or a file. Each browser tab gets its own session:

- Keys are held only in that tab's server-side session state, as `SecretStr`.
- They are never written to disk, logs, environment variables, caches, URLs or outputs. Log lines and provider errors are redacted, and Run Report scans every saved file for this session's keys and provider-format keys.
- **Forget keys** wipes them, drops API clients, deletes the session workspace and gives you a new session id and Pinecone namespace (`nimbus-<8 chars>`).
- Set a passphrase in notebook 2, cell 3, so only you can open the public tunnel link.
- Notebook 1 asks for a key with `getpass` only for a cloud step you turned on, and deletes it after the call. `knowledge_base.json` (the hand-off to notebook 2) holds the index name, namespace, model and counts, never a key.

| Key | Needed for |
|---|---|
| Pinecone | index build and live retrieval (the in-memory index works without it) |
| LlamaCloud | LlamaParse and LlamaExtract |
| OpenRouter (LLM) | enrichment and cited answers (optional; falls back to extractive summaries; gaps and clarifications answer without a model) |

## What retrieval guarantees

- Scope comes from the customer's context, never from similarity: every search sends an exact filter (shown verbatim) on document type, approval and year / region / plan or product / version / error code.
- A scope the corpus lacks is reported (`insufficient_evidence`), missing context is asked for (`clarification_required`), and a value an approved source says it does not provide is reported as `partial_evidence`. Nothing is substituted.
- Inside the filter, dense (MiniLM) and BM25 rankings are fused; multi-part questions keep one passage per part. Parents are expanded, including sections that continue across pages.
- The optional cited answer is written only from the shown passages; any sentence whose numbers or IDs are not in its cited passages, or that adds a promise they do not make, is blocked.

## Evaluation (50 sample questions)

The Evaluation screen retrieves all 50 questions first; only then does `nimbus/evaluation.py` (the only module that reads the answer key) score them. Release gates (plan §6.6): brief cases 13/13, applicability 100 %, quarantine leakage 0, behaviour ≥ 48/50, evidence recall@5 with parents ≥ 90 %.

Offline results on the real pack (in-memory index):

| Embedder | Passed | Behaviour | Evidence recall | Applicability | Brief Q1–Q13 |
|---|---|---|---|---|---|
| MiniLM-L6-v2 | 45/50 | 50/50 | 95.6 % | 100 % | 14/14 pack ids |
| hash test embedder | 46/50 | 50/50 | 95.6 % | 100 % | 14/14 pack ids |
| MiniLM-L6-v2, live Pinecone (Colab, before the 2026-12-06 change) | 44/50 | 50/50 | 93.3 % | 100 % | 14/14 pack ids |

At top_k 10 MiniLM passes 50/50. Remaining failures at top_k 5 are explained in `eval_report.md` and `CHANGELOG_EVAL.md`; `docs/eval_log_50.md` (from `tools/eval_log.py`) logs all 50 questions with their filters and hits and, for each failure, where the expected quote sits and how each ranker placed it. Every retrieval change made after seeing a failure is logged in `CHANGELOG_EVAL.md`. The live run (Pinecone index, parity, LlamaParse, LlamaExtract, cited answers) is recorded in `REVIEWS.md`.

Outputs written next to the run (never into the data folder): `parents.json`, `children.json`, `quarantine.json`, `trust_report.json`, `processing_manifest.json`, `run_summary.json`, `retrieval_results.csv/.json`, `eval_report.md`, `run_report.md` (rubric audit, definition of done, release gates and a key scan of every saved file). Notebook 1 adds `knowledge_base.json` and `results_table_Q1_Q13.md`.

Each vector carries the brief's minimum metadata: `chunk_id`, `parent_id`, `document_id`, `source_path`, `section`, `page`/`page_end`, `parser_used`, `chunk_method`, `document_type`, `approval_status`, `document_version`, the scope labels used as filters (`effective_year`, `region`, `plan`, `product`, `product_version`, `error_code`, when printed), `title`, `summary`, `keywords`, `questions`, `search_text` and `original_text`.

## Develop locally

```
python -m venv .venv
.venv/Scripts/pip install -r requirements-dev.txt   # Windows; add requirements.txt for the real embedding model
DATA_DIR=<path to pack> .venv/Scripts/streamlit run app.py
.venv/Scripts/python -m pytest -q        # unit, security, retrieval, evaluation-gate and AppTest screen tests
.venv/Scripts/ruff check .
.venv/Scripts/python -m mypy             # static types (config in pyproject.toml)
.venv/Scripts/python -m playwright install chromium   # once
.venv/Scripts/python -m pytest -m e2e    # Playwright end-to-end in headless Chromium
```

The end-to-end tests start the real app (`streamlit run app.py`) on a free localhost port and drive it in headless Chromium. Five run anywhere, offline and without keys: every stage is in the sidebar, locked stages explain themselves, a flattened folder is rejected, keys are password fields that are never echoed into the page, URL or inputs and are wiped by **Forget keys** (which also issues a new namespace), and the passphrase gate. The sixth (`corpus` marker) walks the whole journey on the real pack: Session Setup → Trust Gate (27 accepted / 3 quarantined) → in-memory Index Builder → Evidence Console → Evaluation (all five gates met) → Run Monitor → Run Report (no key in any saved file). A seventh builds a small knowledge base the way notebook 1 does, starts the app with `NIMBUS_KB_DIR` the way notebook 2 does, loads it from Session Setup and queries it in Evidence Console (no context → clarification; EMEA Enterprise 2026 → the right SLA with parent context, never the quarantined pilot draft). `pytest -m "e2e and not corpus"` runs everything except the full-pack journey.

`pytest -m corpus` also runs against the real pack: set `NIMBUS_DATA_DIR` to the folder that holds `manifest.json`. Without torch the app uses a tokenizer-only stand-in for MiniLM and says so on screen; the gate tests run with both.

## Layout

```
app.py                 navigation shell, theme, optional passphrase gate
views/                 screens (layout only)
hosted/                entry point and requirements for Streamlit Community Cloud
app_support/           session and keys, cloud actions, key checks, redaction and logging, stage registry, UI parts
nimbus/                pipeline: discovery, trust gate, parsing, cleaning, chunking, hierarchy, metadata,
                       enrichment, indexing, retrieval, answer, evaluation, studies; adapters/ for cloud SDKs
tests/                 pytest suite, including Streamlit AppTest
notebook/              01_build_knowledge_base.ipynb (graded pipeline) and 02_query_ui.ipynb (UI on the saved KB)
tools/build_notebook.py  generates both notebooks; --execute runs notebook 1 offline
tools/eval_log.py      per-question log of all 50 questions with failure diagnosis (writes docs/eval_log_50.md)
submission/            outputs of the executed notebook 1 (no keys)
CONTRIBUTING.md        dev setup, tests, checks, rules for evaluation changes and secrets
REVIEWS.md             review gates G0–G5: computed evidence and sign-off records
ARCHITECTURE.md        as-built architecture with flowcharts
CHANGELOG_EVAL.md      retrieval changes made after seeing evaluation results, with reasons
```

The design is in `../STREAMLIT_APP_PLAN.md` and `../NimbusDesk_Architecture.html`; `ARCHITECTURE.md` records what was built and where it differs.
