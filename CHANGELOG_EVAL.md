# Evaluation changelog

Plan §6.6 requires every code change made after seeing an evaluation failure to be logged here with
its reason, so a reviewer can judge whether it is a general fix or fitting to the answer key.
The answer key is opened only by `nimbus/evaluation.py`, after retrieval; retrieval code contains
no question ids, file names or expected answers (enforced by tests).

## 2026-12-05 — M5 retrieval fixes

Baseline before these changes (hash and MiniLM embedders, identical): 42/50 passed, behaviour 48/50,
evidence recall 0.889, applicability 1.0, brief Q01–Q14 14/14.

| Change | Failure that prompted it | Why it is general |
|---|---|---|
| **Multi-part questions** (`aspects`, `cover_aspects`): the question is split on commas / "and" / "plus"; the whole-question ranking is kept, but each part's best passage is guaranteed a slot (it replaces the lowest-ranked passage that is not another part's best). | Questions asking for several values at once ("availability target, P1 response and credit cap") had all five slots taken by the strongest part. | Query decomposition is a standard technique; it only reorders passages that are already inside the same filter, so applicability cannot change. A first version (round-robin over parts) was rejected because it lowered MiniLM recall on single-topic questions. |
| **Memo routing**: wording such as *draft*, *unverified*, *imported notes*, *is that now policy?* adds the governance memos; memo wording never displaces the family the question is about. Approved memos are organisation-wide, so a regional context uses the Global / All plans memos when no memo exists for that scope. | A question about following imported notes asked for region/plan instead of retrieving the governance memo; a question about a draft's number returned a regional "insufficient" for memos. | Routing uses only question wording and catalogue labels; regional SLAs and policies keep their exact-scope filters. |
| **Source-declared gaps** (`declared_gaps`): when the question asks for an exact value ("exact", "what percentage/rate/amount", "how much") and a shown passage itself says that item is not provided ("does NOT provide…", "contains no…", "cannot be answered…") and shares a content word with the question, the status becomes *partial evidence* and the sentence is quoted. | A request for an exact credit percentage under an agreement that has no rate schedule was reported as fully answered. | The trigger is the approved source's own wording, never the answer key; questions that do not ask for an exact value are unaffected. |
| **Stemmer**: strips *-ment* and a leading *un-* (long words), two suffix passes. | *unacknowledged* did not match *acknowledgement* in BM25. | Affects lexical ranking only; numbers, codes and versions are still kept exactly. |

After: hash embedder 45/50, MiniLM 44/50; behaviour 50/50 on both; evidence recall 0.933 on both;
applicability 1.0; brief 14/14. Remaining failures are reported in `eval_report.md`, not hidden.

## 2026-12-06 — keyword query: context words and contract vocabulary

Prompted by the six failures of the first live run (Pinecone, run `20261205-181110-8d5d52`) and the same
six offline: Q24, Q25, Q27, Q39, Q46, Q50. All 50 questions were re-run with the real MiniLM model and
logged in `docs/eval_log_50.md` (`tools/eval_log.py`): for each failure, which child holds each expected
quote and its dense, BM25 and per-part BM25 rank inside the applied filter.

**What the log showed.** Every expected quote sits intact in one child and its parent, and every child
is inside the right filter, so parsing, cleaning, chunking and metadata were not the cause. The quotes
were ranked 6th–30th of 25–53 in-scope children: a ranking problem at top_k 5, not a data problem.

| Change | Failure that prompted it | Why it is general |
|---|---|---|
| **All context values leave the keyword query**, not only the current search's own scope; question-framing words (*did, between, compare, versus*) are stop words. | In a 2025-vs-2026 comparison the 2025 search ranked on the token "2026" (the other side's filter), which only matches passages that mention the other edition. | Context values are already enforced by filters; they carry no ranking information inside any filter. |
| **Query synonyms** (`QUERY_SYNONYMS`): *maximum/max/limit/ceiling* add *cap*; *deadline/due* add *within, submitted*; *rebuild/recreate/regenerate/resend* add *duplicate, generate*. Keyword ranking only; the question's own words stay. | "maximum credit" did not reach "The total credit is capped at 25%"; "should I rebuild the export" did not reach "Do not manually generate a duplicate export". | How customers ask vs how contracts and runbooks phrase it; the list is short, domain-generic and names no document or value. |

Tried and **rejected** (measured, not kept):

- *Per-part dense vectors* (embed each part of a multi-part question separately): 43/50, brief 13/14.
  One- and two-word parts ("deadline", "payout form") embed poorly with MiniLM.
- *Section heading added to the BM25 text of each child* (a contextual header for table rows cut from
  the middle of a section): no change at top_k 5, so not kept.
- No change to parsing, cleaning, chunking or the embedding model: the log shows the evidence is
  already chunked correctly (table rows keep their header; cross-page clauses keep their link).

| MiniLM, in-memory | passed | evidence recall | quote recall | MRR | behaviour | applicability | brief |
|---|---|---|---|---|---|---|---|
| before, top_k 5 | 44/50 | 0.933 | 0.889 | 0.972 | 50/50 | 1.0 | 14/14 |
| **after, top_k 5** | **45/50** | **0.956** | **0.911** | **0.983** | 50/50 | 1.0 | 14/14 |
| before, top_k 10 | 49/50 | 1.0 | 0.978 | 0.972 | 50/50 | 1.0 | 14/14 |
| after, top_k 10 | 50/50 | 1.0 | 1.0 | 0.983 | 50/50 | 1.0 | 14/14 |
| before / after, top_k 3 | 42/50 | 0.844 | 0.889 | 0.972 / 0.983 | 50/50 | 1.0 | 14/14 |

No gate metric dropped at any top_k. Q27 now passes. Still failing at top_k 5, with reasons:

- **Q24** (APAC Standard P1 and claim deadline, 2025 vs 2026): the P1 part's best passage is the P1
  *definition* (§6.1), not the response-time table row (§4.1). Both are about P1; the table row needs
  a sixth slot. Passes at top_k 10.
- **Q25** (APAC Enterprise availability, P1 response, credit cap): all three quotes are shown; the key
  also expects page 3 (a second mention of 60 minutes), which needs a sixth slot.
- **Q39** (AuditExport dispatched but unacknowledged): the interpretation-matrix row is BM25 #3 but
  dense #21; MiniLM does not link "dispatched but unacknowledged" to "Dispatched; no acknowledgement".
  The p1 rule ("Do not manually generate a duplicate export") is now shown.
- **Q46** (draft 30-minute recovery, is it policy?): the memo saying a draft is not policy is shown;
  the 4-hour rule sits at dense #11 / BM25 #8 because the question names neither "waiting" nor "hours".
- **Q50** (three governing sources): the access-policy and SyncBridge rules are shown; the SLA line
  "First-response targets are NOT resolution guarantees" ranks ~#21 because the question is about a
  reset, not response targets.

### Same day — cited-answer grounding check (not retrieval)

The live run sent 11 brief cases to the model: 5 answered, 6 fully blocked. The blocked sentences were
not unfaithful: the model echoed chunk ids into the text (`[b3799a9773-s05-c01]`) and named the scope
year as the prompt asks ("In 2025, …"), and the number check read "3799", "05", "01" and "2025," as
values missing from the passage. Fix in `nimbus/answer.py`: chunk ids are removed from the sentence
before checking (they are already carried as citations); a cited passage's own scope label (scope,
source, section, pages) counts as support for that passage only; the number pattern no longer swallows
a trailing comma. Unsupported numbers and promises are still blocked (existing tests, plus a new test
that a 2026 sentence citing a 2025 passage is blocked). Not yet re-run live.
