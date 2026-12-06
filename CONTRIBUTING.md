# Contributing

How to set up, change and check NimbusDesk Studio. The design is in `../STREAMLIT_APP_PLAN.md`; what was
built is in `ARCHITECTURE.md`.

## Set up

```
python -m venv .venv
.venv/Scripts/pip install -r requirements-dev.txt          # Windows; bin/ on macOS and Linux
.venv/Scripts/python -m playwright install chromium        # once, for the end-to-end tests
```

`requirements-dev.txt` does not install torch: tests use a stand-in embedder. Add `requirements.txt` for
the real MiniLM model. Point the app at a pack with `DATA_DIR=<folder holding manifest.json>`.

## Where code goes

| Folder | What belongs there | Rule |
|---|---|---|
| `nimbus/` | the pipeline: discovery, trust gate, parsing, cleaning, chunking, hierarchy, metadata, enrichment, indexing, retrieval, answer, evaluation, studies | No Streamlit imports; never receives a raw key |
| `nimbus/adapters/` | LlamaParse, LlamaExtract, the LLM | Clients are built per action from a key passed in |
| `app_support/` | session and keys, cloud actions, knowledge-base loading, run report, stage registry, UI parts | The only place a key is revealed, to build one client |
| `views/` | one screen per file, layout only | Calls `app_support`/`nimbus`; no pipeline logic |
| `tools/build_notebook.py` | the two Colab notebooks, cell by cell | Edit cells here, never the `.ipynb` by hand |

## Checks before every commit

```
.venv/Scripts/python -m pytest -q                 # unit, security, retrieval, evaluation gates, AppTest screens
.venv/Scripts/ruff check .
.venv/Scripts/python -m mypy                      # config in pyproject.toml
.venv/Scripts/python -m pytest -m "e2e and not corpus"   # Playwright, offline, no keys
```

With the real pack (set `NIMBUS_DATA_DIR`):

```
.venv/Scripts/python -m pytest -m corpus          # release gates on all 50 questions
.venv/Scripts/python -m pytest -m e2e             # includes the full journey on the pack
```

Markers (`pyproject.toml`): `e2e` and `live` are skipped by default; `corpus` needs the real pack; `live`
needs real keys in the environment of a developer's own shell and is never run in CI or committed.

## Regenerate the notebooks

```
.venv/Scripts/python tools/build_notebook.py --execute    # notebook 1 run offline, outputs into submission/
.venv/Scripts/python tools/build_notebook.py --nb2-only   # refresh notebook 2 only
```

Run `--execute` with `DATA_DIR` pointing at the pack (the folder that holds `instructor_answer_key.json`).
Commit the executed notebook 1 and the refreshed `submission/` together, and check
`submission/run_report.md` says "no session key or provider-format key in any saved file".

## Changing retrieval after seeing evaluation results

The answer key is opened only by `nimbus/evaluation.py`, after retrieval. Retrieval code must not contain
question ids, file names or expected answers (a static test enforces this). Any change made after looking
at a failure goes in `CHANGELOG_EVAL.md`: the change, the failure that prompted it, why it is general, and
the metrics before and after. A drop in any release-gate metric blocks the change until it is explained.

## Secrets

- Keys are typed into the app (Session Setup) or into a notebook `getpass` prompt, held as `SecretStr`
  for that session, and deleted after use. Never put a key in code, a notebook cell, an environment file,
  a test, a commit, Drive, a URL or a log line.
- Tests use made-up keys built at run time (`"pcsk_" + "Ab3" * 12`) so no key-shaped string is committed.
- `.gitignore` excludes `.env`, `secrets.toml`, run folders and `submission/.session/`.
- Run Report scans every saved file for this session's keys and provider-format keys; a hit blocks
  notebook 2's copy to Drive.
- The data folder is read only: nothing writes into it.

## Reviews

`REVIEWS.md` records the review gates (G0–G5), the evidence each was checked against, and the sign-offs.
A reviewer adds their name and date there; nobody signs on someone else's behalf.
