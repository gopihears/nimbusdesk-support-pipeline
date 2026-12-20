# Review records

The review gates from plan §7.1. For each gate: the evidence it is checked against (computed by tests or
by the executed notebook 1, not asserted), what is still open, and the sign-off.

**Sign-off is a person's decision.** The "Signed off" column stays blank until the reviewer fills in their
own name and date. Nothing in this file was signed on anyone's behalf.

Evidence below is from `submission/run_report.md` and `submission/eval_report.md` (notebook 1, offline,
MiniLM, in-memory index) and from the test suite at the commit that adds this file.

## Gate status

| Gate | Pass condition (plan §7.1) | Evidence | Open items | Signed off (name, date) |
|---|---|---|---|---|
| **G0 Design** | Sign-off on the plan | `../STREAMLIT_APP_PLAN.md`; M0 commit `093b4d6` built on it | Your sign-off on the plan | |
| **G1 Data pipeline** | L1–L4 green; the three required child inspections look right by eye | 27 accepted / 3 quarantined; 282 parents, 813 children; quality checks 8/8; fidelity issues 0; cross-page §4.2 and §3.1 intact (`tests/test_chunking_hierarchy.py`, `test_trust_gate.py`, `test_pipeline_corpus.py`); the three inspections are printed in notebook 1 step 11 | Look at the three inspections in notebook 1 and confirm by eye | |
| **G2 Screens** | Every prep-step rubric item visible; design + accessibility review | AppTest per screen (`tests/test_screens.py`); Playwright journey through every stage (`tests/e2e/`). Evidence Console run with all 50 sample questions in the live Colab app: the first run found the page had no Document type or Policy topic input, so those sample fields were dropped (40/50 vs the pipeline's 45/50); fixed (`1b5960e`, test `test_evidence_console_carries_document_type_and_policy_topic`) and re-run live: passages and statuses identical to the offline run 50/50 (`docs/ui_query_test_50.md`) | Design critique and WCAG AA review not yet run | |
| **G3 Retrieval** | Q1–Q13 13/13 offline; applicability 100 % | Brief cases 14/14 pack ids (Q1–Q13, Q06 has two); applicability 100 %; red-team variants are permanent tests (`test_trust_gate.py`: seven `test_redteam_*` cases, e.g. paraphrased attack, look-alike approval label, attack split across a page break; `test_retrieval.py`: missing scope asks, absent scope is never substituted, universal claims return labelled alternatives, comparisons stay separate, no question ids or file names in retrieval code) | Evaluation review: compare with the last accepted `eval_report.md` (none accepted yet) | |
| **G4 Evaluation** | All §6.6 release gates met (offline + live); failures explained | Offline (current code): 45/50 passed, behaviour 50/50, evidence recall 95.6 %, quote recall 91.1 %, applicability 100 %, leakage 0, all five gates met. Live (Colab, Pinecone, current code, run `20261206-010543-70a058`): 45/50, identical to offline, all five gates met (see the live run record). The remaining failures (Q24, Q25, Q39, Q46, Q50) are explained in `CHANGELOG_EVAL.md` and `docs/eval_log_50.md` | Parity exact ids 49/50 (Q25); independent 15-question verification not done; security review not run | |
| **G5 Release** | §6.10 release checklist complete; final rubric audit | Rubric audit in `run_report.md`; definition-of-done checklist computed per run; Playwright E2E 7/7; ruff + mypy clean; query app hosted at https://nimbusdesk-studio.streamlit.app, 50/50 identical to offline (see the live run record) | Fresh-runtime Colab smoke (mount → install → tunnel 200 → build → live evaluation → outputs on Drive) not done (notebook 2 was restarted and run end to end on 2026-12-06, which covers mount → install → tunnel → query only); design/a11y and security reviews not run | |

## Reviews (plan §7.2)

| Review | When | Status | Record |
|---|---|---|---|
| Code review | each change | Automated checks on every change: pytest (214 collected at `1b5960e`), ruff, mypy, Playwright. No `/code-review` record yet | |
| Security review | G1, G4, G5 | Automated: key-scan of saved files, redaction, no-key static tests (`test_security_static.py`, `test_redaction.py`, `test_session.py`, `test_run_report.py`, E2E key masking). A `security-review` pass has not been run | |
| Design + accessibility (WCAG AA) | G2, G5 | Not run | |
| Evaluation review | every gate from G3 | First report; no earlier accepted baseline to compare with. `CHANGELOG_EVAL.md` records the M5 changes and their before/after metrics | |
| Red-team session | G3 | Trust-gate and scope variants encoded as tests (see G3); the nearby-version case is covered by the brief's v2.0 gap case (reported, not answered from another version). A live session with a person trying to break scope rules has not been recorded | |
| Independent verification (15 questions) | G4 | Not done. A reviewer given only the brief, `submission/` and `retrieval_results.csv` checks 15 questions against the PDFs and records disagreements below | |
| Rubric audit | G5 | Computed in `run_report.md` (six areas, each mapped to its screen and evidence); cloud-dependent areas show "partly shown" until a live run | |

## Independent verification record

To be filled in by the reviewer. Pick 15 question ids (suggested: 5 passed brief cases, 5 other passes,
the 6 failures minus one), open the cited PDF pages and record whether the returned evidence answers the
question for the customer's scope.

| Question | Returned status | Evidence correct for scope? | Disagreement | Reviewer |
|---|---|---|---|---|
| | | | | |

## Live run record

Filled in after a run with keys (Session Setup in the app, or `RUN_CLOUD` in notebook 1). Keys are never
recorded here.

| Step | Result | Date |
|---|---|---|
| **Hosted app on Streamlit Community Cloud** (https://nimbusdesk-studio.streamlit.app, public, commit `dbb05ac`, Python 3.12, knowledge base from `submission/`, in memory, no keys) | All 50 sample questions run in the hosted Evidence Console: passages identical to the offline run 50/50 (same ids, same order), so the offline scores apply (45/50 passed). Q06 was re-run once because the test automation had not selected it. The link opens without signing in. Evaluation and the build stages were not run there: the PDF pack and the answer key are not deployed | 2026-12-07 |
| **Evidence Console, 50 sample questions in the live app** (notebook 2, Rebuild in memory, MiniLM, no keys) | Before the fix: same status as offline 45/50, identical passages 44/50, 40/50 passed; the 6 differences (Q21–Q23, Q42–Q45) came from the page dropping `policy_topic` / `document_type`. After the fix (`1b5960e`) and a notebook 2 restart with the updated code zip: passages and statuses identical to the offline run 50/50, so 45/50 passed, the same as the pipeline. Record: `docs/ui_query_test_50.md` | 2026-12-06 |
| **Re-run with the current code** (`20261206-010543-70a058`) | 813/813 vectors, 0 held, reconciled; 45/50 passed, behaviour 50/50, evidence recall 95.6 %, quote recall 91.1 %, MRR 0.983, applicability 100 %, leakage 0, all gates met (same as offline); parity: status equal 50/50, ids identical 49/50 (Q25 4/5 again); cited answers: 12 of 12 model cases answered, 2 sentences blocked (both stated 90/180 days while citing a passage without them), Q10 ×2 abstained, Q12 clarify; all 12 acceptance checks PASS; all four cloud steps executed | 2026-12-06 |
| Pinecone index built and reconciled (vectors = children, 0 held) | 813 / 813 vectors, 0 from held documents, reconciled; run `20261205-184242-885b62` (`01_build_knowledge_base_fixed.ipynb`), all 12 acceptance checks PASS | 2026-12-05 |
| 50-question live evaluation (gates) | 44/50 passed, behaviour 50/50, evidence recall 93.3 %, quote recall 88.9 %, MRR 0.972, applicability 100 %, leakage 0; all five gates met. Run before the 2026-12-06 retrieval change | 2026-12-05 |
| Pinecone vs in-memory parity | Status equal on 50/50; identical top-5 ids on 49/50 (Q25: 4/5 overlap, a near-tie ordered differently). Left as a strict ✕ on the definition-of-done list | 2026-12-05 |
| LlamaParse comparison | Executed on `standard-sla-apac-2026.pdf` (5 pages): every probed token (NOT, amounts, percentages, negations) counted the same as pypdf and the reference; records keep pypdf | 2026-12-05 |
| LlamaExtract metadata | Executed on two sample documents. SyncBridge E03 guide: no disagreement with the printed labels. Standard SLA APAC 2026: one difference, `product` empty in the labels vs "NimbusDesk" from LlamaExtract (a gap LlamaExtract may fill, with a review note). SLA filters do not use `product`, so retrieval is unaffected; a reviewer should still confirm the field | 2026-12-05 |
| Cited answers (OpenRouter) | Of 11 brief cases sent to the model: 5 answered, 6 blocked. Cause: the model echoed chunk ids and scope years into sentences and the grounding check read their digits as unsupported numbers. Fixed 2026-12-06 (`nimbus/answer.py`, test `test_echoed_chunk_ids_and_scope_labels_are_not_unsupported_numbers`); not yet re-run live. Gaps (Q10 ×2) and clarify (Q12) never called the model, as designed | 2026-12-05 |
