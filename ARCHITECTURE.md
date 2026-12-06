# NimbusDesk Studio: as-built architecture

This describes the code as built (M0–M6). The design it follows is `../STREAMLIT_APP_PLAN.md`; the
last section lists where the build differs from that plan.

## 1. Layers

```mermaid
flowchart TB
  subgraph UI["views/ (Streamlit screens, layout only)"]
    S1[Session Setup] --> B[Build screens 1-11] --> IX[Index Builder]
    IX --> EV[Evidence Console] & CMP[Compare Editions] & EVAL[Evaluation]
    EVAL --> MON[Run Monitor] & REP[Run Report]
  end
  subgraph APP["app_support/ (session, keys, cloud actions)"]
    CTX[SessionContext<br/>SecretStr keys · namespace · workspace]
    CLOUD[cloud.py<br/>clients built per action · redacted errors · usage meter]
    RED[redaction.py<br/>log filter · ring buffer · saved-file key scan]
  end
  subgraph CORE["nimbus/ (pure pipeline, no Streamlit)"]
    P[pipeline.run_core] --> IDX[indexing] --> R[retrieval.Retriever]
    R --> A[answer] & E[evaluation] --> ST[studies]
    AD[adapters/ LlamaParse · LlamaExtract · LangChain ChatOpenAI]
  end
  UI --> APP --> CORE
```

`nimbus/` never imports Streamlit and never sees a raw key: `app_support/cloud.py` reads a key with
`ctx.reveal()` only to construct a client for one action.

## 2. Build pipeline

```mermaid
flowchart LR
  D[manifest.json<br/>4 folders · 30 PDFs] --> PP[pypdf parse] --> TG{Trust gate<br/>on local text}
  TG -- quarantined / needs review --> Q[quarantine.json<br/>never sent, never indexed]
  TG -- accepted --> LP[LlamaParse pages<br/>optional, same page count only]
  LP --> CL[clean search copy<br/>original kept verbatim]
  CL --> MD[printed labels<br/>+ LlamaExtract fills gaps only]
  MD --> H[section parents<br/>across pages] --> C[semantic children<br/>own page span]
  C --> EN[enrichment<br/>extractive or LLM, validated]
  EN --> SV[(parents.json · children.json<br/>run folder, not the data folder)]
  SV -- reloaded from disk --> EM[MiniLM 384 embed] --> UP[upsert 100/batch<br/>session namespace] --> RC{count reconciles?<br/>0 held vectors?}
```

## 3. Retrieval chain

```mermaid
flowchart TB
  Q[question + customer context] --> RT[route<br/>context fields > wording signals<br/>memo wording adds governance memos]
  RT --> CAT{CoverageCatalog:<br/>does the approved corpus<br/>have this scope?}
  CAT -- no --> INS[insufficient_evidence<br/>names what exists; no substitute]
  CAT -- scope missing --> CLA[clarification_required<br/>one-click scope options]
  CAT -- yes --> F[exact filter per search<br/>comparisons: one labelled search per side]
  F --> DN[dense top 25 in filter] & BM[BM25 over saved children in filter]
  DN & BM --> FU[reciprocal-rank fusion<br/>per-parent cap · titles last<br/>each part of a multi-part question keeps a slot]
  FU --> VF[verify every hit's labels] --> PA[parents, continuation pages included]
  PA --> DG{source itself says the<br/>exact value asked for<br/>is not provided?}
  DG -- yes --> PAR[partial_evidence + the source sentence]
  DG -- no --> RET[retrieved]
  RET & PAR --> ANS[optional cited answer<br/>sentences checked against cited passages]
```

Rules enforced in code and tests: filters are never relaxed; similarity only ranks inside a filter; a
Global document never stands in for a regional one unless the family has only Global documents or the
context names an organisation-wide topic; retrieval code contains no question ids, file names or
expected answers (static test).

## 4. Evaluation and studies

```mermaid
sequenceDiagram
  participant UI as Evaluation screen
  participant R as Retriever
  participant E as evaluation.py
  participant K as instructor_answer_key.json
  UI->>E: evaluate(50 questions)
  loop each question
    E->>R: retrieve(question, context, top_k, baseline)
    R-->>E: EvidenceBundle (filters, hits, parents, status)
  end
  E->>K: open (only now, only here)
  E-->>UI: per-question checks, gates, by-tag metrics
  UI->>UI: save retrieval_results.csv/.json + eval_report.md next to the run
```

Checks per question: behaviour, evidence pages (children ∪ expanded parents), quotes in the shown
`original_text`, applicability, comparison separation, filter recorded. Studies (`nimbus/studies.py`):
unfiltered vs filtered, top_k 3/5/10, the four chunking methods on the same parents and filters, and
Pinecone-vs-in-memory parity.

## 5. Sessions, keys and observability

- One `SessionContext` per browser tab: keys as `SecretStr`, clients in `ctx.clients`, a workspace and a
  Pinecone namespace `nimbus-<8 chars>`. **Forget keys** drops all of it.
- Logs: JSON lines through a redacting filter to stderr and to an in-memory ring buffer (Run Monitor's
  log tail). Errors from providers are redacted with this session's key values before display.
- Cost and calls: `UsageMeter` records every LlamaParse, LlamaExtract, LLM, Pinecone and index call.
- Run Report scans every saved file for this session's keys and provider-format keys.

## 6. Two notebooks and the knowledge-base hand-off

```mermaid
flowchart LR
  subgraph NB1["notebook/01_build_knowledge_base.ipynb"]
    B1[steps 1-11 via nimbus/] --> B2[save + reload parents/children] --> B3[embed MiniLM 384] --> B4{Pinecone key?}
    B4 -- yes --> P[(Pinecone index<br/>namespace nimbus-kb-&lt;run id&gt;)]
    B4 -- no --> M[(in-memory index)]
    B3 --> B5[evaluate 50 · studies · acceptance checks]
    B5 --> KB[nimbus_kb/<br/>parents · children · quarantine<br/>knowledge_base.json · reports]
  end
  subgraph NB2["notebook/02_query_ui.ipynb"]
    S[streamlit run app.py<br/>NIMBUS_KB_DIR=nimbus_kb] --> L[Session Setup 4:<br/>Load knowledge base]
    L -- Pinecone mode, session key --> P
    L -- memory mode --> R[re-embed saved children<br/>session namespace]
    L --> EVC[Evidence Console · Compare · Evaluation]
  end
  KB --> S
```

`knowledge_base.json` names the store, index, namespace, model, dimension, vector count, reconciliation and
the quarantined sources; it never holds a key. `app_support/kb.py` refuses a folder with missing files, a
dimension that does not match the embedder, a Pinecone attach without this session's key or against a
store that was not Pinecone, and any saved child from a quarantined source. Queries then use
`ctx.query_namespace` (the loaded namespace, or the session's own). `run_report.md` is written next to the
outputs by both the app and notebook 1, from `app_support/run_report.py`.

## 7. Where the build differs from the plan

| Plan | As built | Why |
|---|---|---|
| `traces.jsonl`, `metrics.json`, `app.log` files | Usage meter, stage timings, retrieval log and an in-memory log buffer shown on Run Monitor | Keeps everything in session memory; nothing extra written that could leak. Evaluation outputs are saved as files. |
| `runs.jsonl` ledger on Drive | Run-over-run table for the session; notebook 1 saves to `nimbus_kb/`, notebook 2 cell 6 copies a UI session's outputs to `nimbus_kb/query_runs/` | Runs are per session by design. |
| One Colab launcher | Two notebooks: build (graded) and query UI, joined by `knowledge_base.json` | The build runs once; the UI can be restarted and queried without re-parsing. |
| Playwright end-to-end | `tests/e2e/`: the real app in headless Chromium (5 offline tests, a saved-knowledge-base query test, and the full journey on the pack), plus AppTest per screen | Opt-in with `pytest -m e2e` so the default run stays fast. |
| mypy, hypothesis, coverage gate in CI | ruff + mypy (`check_untyped_defs`, clean) + pytest | No CI pipeline and no coverage gate yet; hypothesis is used for the cleaning property tests. |
| Live Pinecone parity, LlamaParse, LlamaExtract, OpenRouter runs | Built and tested against fakes; labelled "not run" until a key is entered | Live runs need your keys. |
| `OutputFixingParser` | Format-instruction parser with one corrective retry | Same behaviour with one fewer dependency. |
