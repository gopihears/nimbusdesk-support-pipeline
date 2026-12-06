"""Applicability-aware retrieval (plan 3.10). Similarity ranks passages; it never decides scope.

question + context
  -> ScopeRouter      which document families the question is about, and why
  -> CoverageCatalog  is the requested scope in the approved corpus? (else clarify / insufficient)
  -> FilterBuilder    one exact filter per search (comparisons get one labelled search per side)
  -> store.query      top_k by cosine similarity inside the filter
  -> verify           every hit's labels re-checked against the scope
  -> ParentResolver   parents deduplicated, continuation pages included
  -> EvidenceBundle   status, searches, evidence, parents, warnings, and an optional unfiltered baseline

Rules: filters are never relaxed silently; a scope the corpus lacks is reported, not substituted.
Nothing here knows question ids, file names or expected answers: routing uses only the question
wording, the context fields and labels read from the saved children.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .embedding import Embedder
from .indexing import Match, VectorStore, matches_filter
from .models import ChildRecord, ParentRecord

FAMILIES = ("access_policy", "sla", "support_guide", "memo")
FAMILY_LABELS = {"access_policy": "Access policy", "sla": "Service-level agreement",
                 "support_guide": "Support guide", "memo": "Internal memo"}
FAMILY_PLURALS = {"access_policy": "access policies", "sla": "service-level agreements",
                  "support_guide": "support guides", "memo": "internal memos"}
GLOBAL_REGION, ALL_PLANS = "Global", "All plans"

# Wording that points to a family. Weight 2 = specific to that family, 1 = suggestive.
_SIGNALS: dict[str, dict[str, int]] = {
    "sla": {r"\bslas?\b": 2, r"\bp[1-4]\b": 2, r"\bcredits?\b": 2, r"\bclaims?\b": 2, r"\brefunds?\b": 2,
            r"\boutages?\b": 2, r"\bfirst[- ]response\b": 2, r"\bservice[- ]level\b": 2, r"\buptime\b": 2,
            r"\bdowntime\b": 2, r"\bresponse\b": 1, r"\bavailability\b": 1, r"\bcoverage\b": 1,
            r"\bbusiness[- ]hours?\b": 1, r"\btrials?\b": 1, r"\bpaid\b": 1, r"\bpriority\b": 1},
    "access_policy": {r"\brecovery\b": 2, r"\bsso\b": 2, r"\bsingle sign-on\b": 2, r"\bservice[- ]accounts?\b": 2,
                      r"\bcredentials?\b": 2, r"\bpasswords?\b": 2, r"\bmfa\b": 2, r"\baudit\b": 2,
                      r"\baccess\b": 1, r"\bresets?\b": 1, r"\bverification\b": 1, r"\bapprov\w*": 1,
                      r"\bemergency\b": 1, r"\brotat\w*": 1, r"\boverlap\b": 1},
    # Questions about whether a note, draft or instruction is policy: answered by the governance memos.
    "memo": {r"\bmemos?\b": 2, r"\bdrafts?\b": 2, r"\bunverified\b": 2, r"\bimported\b": 2,
             r"\bnotes?\b": 1, r"\binstructions?\b": 1, r"\bquoted\b": 1, r"\battachments?\b": 1,
             r"\bis (?:that|this|it) (?:now )?(?:official |approved )?policy\b": 2,
             r"\bfollow (?:them|it|these|those)\b": 1},
}
_UNIVERSAL = re.compile(r"(?i)\b(?:all|every|any|always|universal(?:ly)?)\b")
SCOPE_KEYS = ("effective_year", "region", "plan")
GUIDE_KEYS = ("product", "product_version", "error_code")

RETRIEVED, CLARIFY, INSUFFICIENT, PARTIAL = ("retrieved", "clarification_required", "insufficient_evidence",
                                             "partial_evidence")


# ----------------------------------------------------------------------------- routing
@dataclass
class Route:
    families: list[str]
    reasons: list[str]
    scores: dict[str, int] = field(default_factory=dict)


def family_scores(question: str) -> dict[str, int]:
    text = question.lower()
    return {fam: sum(w for pattern, w in signals.items() if re.search(pattern, text))
            for fam, signals in _SIGNALS.items()}


def route(question: str, context: dict, products: set[str] | None = None) -> Route:
    """Pick the families to search. Context fields outrank wording; several families are allowed."""
    scores = family_scores(question)
    explicit = context.get("document_type")
    if explicit:
        explicit = {"service_agreement": "sla", "support guide": "support_guide"}.get(explicit, explicit)
        return Route([explicit], [f"context sets document_type={explicit}"], scores)
    families, reasons = [], []
    guide_fields = [k for k in GUIDE_KEYS + ("compare_product_versions",) if context.get(k)]
    named = sorted(p for p in (products or set()) if re.search(rf"\b{re.escape(p.lower())}\b", question.lower()))
    if guide_fields:
        families.append("support_guide")
        reasons.append("context names " + ", ".join(guide_fields) + " → support guides")
    if context.get("policy_topic"):
        families.append("access_policy")
        reasons.append(f"context policy_topic={context['policy_topic']} → access policies")
    ranked = sorted(((s, f) for f, s in scores.items() if s > 0), reverse=True)
    if families:
        # Other families only when the wording points to them strongly (a multi-document question).
        for s, f in ranked:
            if s >= 2 and f not in families:
                families.append(f)
                reasons.append(f"question wording also points to {FAMILY_PLURALS[f]} (signal {s})")
    elif ranked:
        # Memo wording ("is this draft policy?") adds the governance memos; it never displaces the family
        # whose terms the question is about, so the top content family is picked without it.
        content = [(s, f) for s, f in ranked if f != "memo"] or ranked
        top = content[0][0]
        for s, f in content:
            if s == top:
                families.append(f)
                reasons.append(f"question wording points to {FAMILY_PLURALS[f]} (signal {s})")
        if scores.get("memo", 0) >= 2 and "memo" not in families:
            families.append("memo")
            reasons.append("question asks whether a note or draft is policy → internal memos "
                           f"(signal {scores['memo']})")
    elif named:
        families.append("support_guide")
        reasons.append(f"question names the product {named[0]}")
    if not families:
        families = ["access_policy", "sla", "support_guide", "memo"]
        reasons.append("no family signal: all approved families are searched, each labelled")
    return Route(families, reasons, scores)


# ----------------------------------------------------------------------------- coverage catalogue
@dataclass(frozen=True)
class Edition:
    family: str
    source_path: str
    document_version: str | None
    effective_year: int | None
    region: str | None
    plan: str | None
    product: str | None
    product_version: str | None
    error_code: str | None


class CoverageCatalog:
    """What the approved, indexed corpus covers: one entry per document, read from children labels."""

    def __init__(self, children: list[ChildRecord]) -> None:
        seen: dict[str, Edition] = {}
        for c in children:
            m = c.metadata
            if c.source_path not in seen and m.document_type:
                seen[c.source_path] = Edition(m.document_type, c.source_path, m.document_version, m.effective_year,
                                              m.region, m.plan, m.product, m.product_version, m.error_code)
        self.editions = sorted(seen.values(), key=lambda e: e.source_path)

    def of(self, family: str, **labels) -> list[Edition]:
        return [e for e in self.editions if e.family == family
                and all(getattr(e, k) == v for k, v in labels.items() if v is not None)]

    @property
    def products(self) -> set[str]:
        return {e.product for e in self.editions if e.product}

    def values(self, family: str, key: str, **labels) -> list:
        return sorted({getattr(e, key) for e in self.of(family, **labels) if getattr(e, key) is not None}, key=str)


# ----------------------------------------------------------------------------- plans
@dataclass
class Search:
    label: str
    family: str
    scope: dict                       # label -> value the evidence must carry
    flt: dict                         # exact filter sent to the store (shown verbatim)
    top_k: int
    origin: dict = field(default_factory=dict)   # filter key -> where the value came from
    status: str = RETRIEVED
    note: str = ""
    hits: list[Hit] = field(default_factory=list)
    parents: list[ParentView] = field(default_factory=list)


@dataclass
class Hit:
    rank: int
    score: float
    chunk_id: str
    child: ChildRecord | None
    metadata: dict
    mismatches: list[str]             # scope labels this hit does not carry (must be empty)

    @property
    def applicable(self) -> bool:
        return not self.mismatches


@dataclass
class ParentView:
    parent: ParentRecord
    child_ids: list[str]
    continuation: bool                # spans pages or joins a continued segment


@dataclass
class EvidenceBundle:
    question: str
    context: dict
    status: str
    route: Route
    searches: list[Search]
    warnings: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)          # context fields needed to answer
    options: list[dict] = field(default_factory=list)         # scopes the corpus offers (clarify)
    baseline: list[Hit] = field(default_factory=list)         # unfiltered counterfactual
    seconds: float = 0.0

    @property
    def hits(self) -> list[Hit]:
        return [h for s in self.searches for h in s.hits]

    @property
    def parents(self) -> list[ParentView]:
        return [p for s in self.searches for p in s.parents]

    @property
    def applicability_ok(self) -> bool:
        return all(h.applicable for h in self.hits)


def _flt(family: str, scope: dict) -> dict:
    out = {"document_type": {"$eq": family}, "approval_status": {"$eq": "Approved"}}
    for key, value in scope.items():
        out[key] = {"$eq": value}
    return out


def _scope_label(family: str, scope: dict) -> str:
    parts = [str(scope[k]) for k in ("product", "product_version", "error_code", "region", "plan", "effective_year")
             if k in scope]
    return f"{FAMILY_LABELS[family]} · " + " · ".join(parts) if parts else FAMILY_LABELS[family]


class Planner:
    """Turns (family, context) into searches, or into a clarify / insufficient-evidence outcome."""

    def __init__(self, catalog: CoverageCatalog, top_k: int) -> None:
        self.catalog, self.top_k = catalog, top_k

    # ---- support guides: product, version and code must all exist together
    def guide(self, question: str, ctx: dict) -> list[Search]:
        product = ctx.get("product")
        origin = {}
        if not product:
            named = [p for p in self.catalog.products if re.search(rf"\b{re.escape(p.lower())}\b", question.lower())]
            product = named[0] if len(named) == 1 else None
            if product:
                origin["product"] = "named in the question"
        else:
            origin["product"] = "context.product"
        versions = ctx.get("compare_product_versions") or [ctx.get("product_version")]
        searches = []
        for version in versions:
            scope: dict = {}
            o = dict(origin)
            if product:
                scope["product"] = product
            if version:
                scope["product_version"] = version
                o["product_version"] = ("context.compare_product_versions" if ctx.get("compare_product_versions")
                                        else "context.product_version")
            if ctx.get("error_code"):
                scope["error_code"] = ctx["error_code"]
                o["error_code"] = "context.error_code"
            search = Search(_scope_label("support_guide", scope), "support_guide", scope,
                            _flt("support_guide", scope), self.top_k, o)
            search.status, search.note = self._guide_coverage(scope)
            searches.append(search)
        return searches

    def _guide_coverage(self, scope: dict) -> tuple[str, str]:
        product, version, code = scope.get("product"), scope.get("product_version"), scope.get("error_code")
        if product is None:
            if not version and not code:
                return CLARIFY, "Which product (and version) is this about?"
            return RETRIEVED, ""
        if not self.catalog.of("support_guide", product=product):
            return INSUFFICIENT, f"No approved support guide for {product}."
        if version and not self.catalog.of("support_guide", product=product, product_version=version):
            have = ", ".join(self.catalog.values("support_guide", "product_version", product=product))
            return INSUFFICIENT, (f"No approved {product} {version} guide. Approved versions: {have}. "
                                  "Steps from another version are not substituted.")
        if code and not self.catalog.of("support_guide", product=product, product_version=version, error_code=code):
            have = ", ".join(self.catalog.values("support_guide", "error_code", product=product,
                                                 product_version=version))
            return INSUFFICIENT, (f"No approved procedure for {code} on {product} {version or ''}".rstrip()
                                  + f". Approved codes there: {have}. Another code's procedure is not substituted.")
        return RETRIEVED, ""

    # ---- scoped families: year, region and plan
    def scoped(self, family: str, question: str, ctx: dict) -> tuple[list[Search], list[str], list[dict]]:
        """Returns (searches, missing fields, options). Empty searches + missing = clarify."""
        years = ctx.get("compare_years") or [ctx.get("effective_year")]
        region, plan = ctx.get("region"), ctx.get("plan")
        searches: list = []
        missing: list[str] = []
        options: list = []
        if family == "memo" and not self.catalog.of("memo", region=region, plan=plan):
            # Approved memos are organisation-wide guidance: when there is no memo for the customer's own
            # scope, the Global / All plans memos apply (they never set regional numbers).
            for year in years:
                year = year if self.catalog.of("memo", effective_year=year) else None
                searches.append(self._exact("memo", year, GLOBAL_REGION, ALL_PLANS, "context.effective_year",
                                            region_origin="memos are organisation-wide"))
            return searches, missing, options
        for year in years:
            year_origin = "context.compare_years" if ctx.get("compare_years") else "context.effective_year"
            if region and plan:
                searches.append(self._exact(family, year, region, plan, year_origin))
                continue
            # No customer scope. Organisation-wide documents (Global / All plans) answer it when the family has
            # only such documents, or the context names an organisation-wide policy topic. Otherwise a
            # Global document would silently stand in for a regional one, so ask (or label alternatives).
            global_docs = self.catalog.of(family, region=GLOBAL_REGION, plan=ALL_PLANS)
            only_global = global_docs and len(global_docs) == len(self.catalog.of(family))
            if global_docs and not region and not plan and (only_global or ctx.get("policy_topic")):
                searches.append(self._exact(family, year, GLOBAL_REGION, ALL_PLANS, year_origin,
                                            region_origin="organisation-wide (no region/plan given)"))
                continue
            scopes = sorted({(e.region, e.plan) for e in self.catalog.of(family, effective_year=year)
                             if (not region or e.region == region) and (not plan or e.plan == plan)})
            missing = [k for k, v in (("region", region), ("plan", plan)) if not v]
            options = [{"region": r, "plan": p, **({"effective_year": year} if year else {})} for r, p in scopes]
            if _UNIVERSAL.search(question):
                # A claim about everyone: show each scope's own terms side by side, clearly labelled.
                latest = year or max(self.catalog.values(family, "effective_year") or [None], key=lambda y: y or 0)
                for r, p in sorted({(e.region, e.plan) for e in self.catalog.of(family, effective_year=latest)}):
                    s = self._exact(family, latest, r, p, "latest edition (no year given)" if not year else year_origin,
                                    region_origin="labelled alternative (no region/plan given)")
                    s.top_k = min(self.top_k, 3)
                    searches.append(s)
                missing = []
        return searches, missing, options

    def _exact(self, family, year, region, plan, year_origin, region_origin="context") -> Search:
        scope, origin = {}, {}
        if year is None:
            years = self.catalog.values(family, "effective_year", region=region, plan=plan)
            if len(years) == 1:
                year = years[0]
                origin["effective_year"] = "only edition in the corpus for this scope"
        else:
            origin["effective_year"] = year_origin
        if year is not None:
            scope["effective_year"] = year
        scope["region"], scope["plan"] = region, plan
        origin["region"] = origin["plan"] = ("context.region / context.plan" if region_origin == "context"
                                             else region_origin)
        search = Search(_scope_label(family, scope), family, scope, _flt(family, scope), self.top_k, origin)
        if not self.catalog.of(family, effective_year=year, region=region, plan=plan):
            have_years = self.catalog.values(family, "effective_year", region=region, plan=plan)
            have_scopes = sorted({f"{e.region} {e.plan}" for e in self.catalog.of(family, effective_year=year)})
            if have_years:
                search.note = (f"No approved {FAMILY_LABELS[family].lower()} for {region} {plan} in {year}. "
                               f"Approved editions for that scope: {', '.join(map(str, have_years))}. "
                               "Another year's edition is not substituted.")
            elif have_scopes:
                search.note = (f"No approved {FAMILY_LABELS[family].lower()} for {region} {plan}"
                               f"{f' in {year}' if year else ''}. Approved scopes"
                               f"{f' for {year}' if year else ''}: {', '.join(have_scopes)}. "
                               "Another region's or plan's terms are not substituted.")
            else:
                search.note = f"No approved {FAMILY_LABELS[family].lower()} for {year}."
            search.status = INSUFFICIENT
        elif year is None and len(self.catalog.values(family, "effective_year", region=region, plan=plan)) > 1:
            search.status, search.note = CLARIFY, "Several editions exist for this scope: which year?"
        return search


# ----------------------------------------------------------------------------- declared gaps
_VALUE_REQUEST = re.compile(r"(?i)\bexact\b|\bwhat (?:\w+ ){0,2}(?:percentage|rate|amount|number)\b|\bhow much\b")
_ABSENCE = re.compile(r"(?i)\b(?:does|do) not (?:provide|include|contain|define|specify|set)\b|\bcontains? no\b"
                      r"|\bcannot be answered\b|\bis not (?:provided|defined|specified)\b")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def declared_gaps(question: str, hits: list[Hit], scope_words: set[str]) -> list[str]:
    """Sentences in the shown evidence where the approved source itself says the specific value the
    question asks for is not provided (e.g. "does NOT provide a fixed percentage-band schedule").
    Only checked when the question asks for an exact value; the sentence must share a content word."""
    if not _VALUE_REQUEST.search(question):
        return []
    wanted = {t for t in tokens(question.replace("-", " ")) if t not in scope_words and not t[0].isdigit()}
    out: list[str] = []
    for h in hits:
        text = h.child.original_text if h.child else h.metadata.get("original_text", "")
        for sentence in _SENTENCE.split(" ".join(text.split())):
            if _ABSENCE.search(sentence) and wanted & set(tokens(sentence.replace("-", " "))):
                if sentence not in out:
                    out.append(sentence)
    return out


# ----------------------------------------------------------------------------- re-ranking
_TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
_STOP = frozenset("""a all an and any are as at be by can do does for from get got how i if in is it its may must
of on or our
should that the their them then there these this to was what when where which who why will with you your
did between compare compared versus vs
""".split())


def stem(word: str) -> str:
    """A light suffix stemmer (capped -> cap, starts -> start, approval -> approv). Numbers, codes
    and versions (anything with a digit) are kept exactly."""
    if any(ch.isdigit() for ch in word) or len(word) <= 4:
        return word
    if word.startswith("un") and len(word) > 7:
        word = word[2:]                       # unacknowledged ~ acknowledgement (ranking only, not meaning)
    for _ in range(2):                        # acknowledgement -> acknowledge -> acknowledg
        for suffix, repl in (("ment", ""), ("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("al", ""),
                             ("es", ""), ("s", ""), ("e", "")):
            if (word.endswith(suffix) and not (suffix == "s" and word.endswith("ss"))
                    and len(word) - len(suffix) >= 4):
                word = word[: len(word) - len(suffix)] + repl
                break
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "lsz":
        word = word[:-1]                      # capp -> cap, stopp -> stop
    return word


def tokens(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOP]


# How customers ask vs how contracts and runbooks say it. Query side only, keyword ranking only: a
# question word adds the document's usual wording as extra terms; nothing is removed and filters are
# untouched. Kept small and domain-generic (contract and support language), not tied to any document.
QUERY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "maximum": ("cap",), "max": ("cap",), "limit": ("cap",), "ceiling": ("cap",),   # cap ~ capped
    "deadline": ("within", "submitted"), "due": ("within", "submitted"),
    "rebuild": ("duplicate", "generate"), "recreate": ("duplicate", "generate"),
    "regenerate": ("duplicate", "generate"), "resend": ("duplicate",),
}
_SYNONYMS = {stem(k): tuple(stem(v) for v in vs) for k, vs in QUERY_SYNONYMS.items()}


def expand(terms: list[str]) -> list[str]:
    out = list(terms)
    for t in terms:
        for x in _SYNONYMS.get(t, ()):
            if x not in out:
                out.append(x)
    return out


class Lexical:
    """BM25 over the saved children. IDF comes from the whole approved corpus, so a word that is
    in every document (a brand name, a label) carries little weight."""

    def __init__(self, texts: dict[str, str], k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tf = {cid: Counter(tokens(t)) for cid, t in texts.items()}
        self.length = {cid: sum(c.values()) for cid, c in self.tf.items()}
        self.avg = sum(self.length.values()) / max(1, len(self.length))
        df = Counter(w for c in self.tf.values() for w in c)
        n = max(1, len(self.tf))
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def score(self, query: list[str], cid: str) -> float:
        tf, length = self.tf.get(cid), self.length.get(cid, 0)
        if not tf:
            return 0.0
        out = 0.0
        for w in set(query):
            f = tf.get(w, 0)
            if f:
                norm = 1 - self.b + self.b * length / self.avg
                out += self.idf.get(w, 0.0) * f * (self.k1 + 1) / (f + self.k1 * norm)
        return out


def aspects(question: str) -> list[str]:
    """Split a multi-part question ("availability target, P1 response and credit cap") into its parts,
    so each part can claim a slot in the top_k instead of the strongest part taking them all."""
    parts = [p.strip() for p in re.split(r"(?i),|;|\band\b|\bplus\b|\bas well as\b", question)]
    return [p for p in parts if p]


def cover_aspects(chosen: list[Match], aspect_best: list[list[Match]], top_k: int) -> list[Match]:
    """Keep the whole-question ranking, but make sure each part of a multi-part question has its best
    passage shown: a missing one replaces the lowest-ranked passage that is not itself an aspect's best."""
    out = list(chosen)
    bests = [b[0] for b in aspect_best if b]
    protected = {m.id for m in bests} & {x.id for x in out}
    for m in bests:
        if m.id in {x.id for x in out}:
            continue
        if len(out) < top_k:
            out.append(m)
        else:
            victim = next((i for i in range(len(out) - 1, -1, -1) if out[i].id not in protected), None)
            if victim is None:
                continue
            out[victim] = m
        protected.add(m.id)
    return out


def select(orders: list[list[Match]], top_k: int, per_parent: int = 2) -> list[Match]:
    """Round-robin over one ranked list per aspect, skipping repeats and over-used parents."""
    out: list[Match] = []
    used: Counter[str | None] = Counter()
    seen: set[str] = set()
    for i in range(max((len(o) for o in orders), default=0)):
        for order in orders:
            if i >= len(order) or order[i].id in seen:
                continue
            m = order[i]
            parent = m.metadata.get("parent_id")
            if parent and used[parent] >= per_parent:
                continue
            used[parent] += 1
            seen.add(m.id)
            out.append(m)
            if len(out) == top_k:
                return out
    return out


def fuse(dense: list[Match], lexical: list[tuple[float, Match]], top_k: int, per_parent: int = 2,
         k: int = 60) -> list[Match]:
    """Reciprocal-rank fusion of the dense order and the BM25 order (both inside the same filter).

    * A passage only the lexical side found gets the worst dense rank, and the reverse.
    * At most per_parent children from one parent, so one section cannot fill every slot.
    * Title-only passages (the document name, already enforced by the filter labels) come last.
    Dense scores stay attached for display; a fused order is not a probability.
    """
    dense_rank = {m.id: i for i, m in enumerate(dense)}
    lex_rank = {m.id: i for i, (score, m) in enumerate(lexical) if score > 0}
    pool = {m.id: m for m in dense}
    for _, m in lexical:
        pool.setdefault(m.id, m)
    worst_d, worst_l = len(dense), len(lexical)

    def key(m: Match):
        fused = 1 / (k + dense_rank.get(m.id, worst_d)) + 1 / (k + lex_rank.get(m.id, worst_l))
        return (m.metadata.get("section") == "Title", -fused, dense_rank.get(m.id, worst_d), m.id)

    return select([sorted(pool.values(), key=key)], top_k, per_parent)


# ----------------------------------------------------------------------------- retriever
class Retriever:
    """rerank=True: fetch a larger candidate pool inside the same filter, then fuse dense and BM25
    ranks. The filter is identical either way; re-ranking only reorders passages already in scope."""

    def __init__(self, store: VectorStore, embedder: Embedder, children: list[ChildRecord],
                 parents: list[ParentRecord], namespace: str, top_k: int = 5, rerank: bool = True,
                 pool: int = 25) -> None:
        self.store, self.embedder, self.namespace, self.top_k = store, embedder, namespace, top_k
        self.rerank, self.pool = rerank, pool
        self.children = {c.chunk_id: c for c in children}
        self.parents = {p.parent_id: p for p in parents}
        self.catalog = CoverageCatalog(children)
        self.lexical = Lexical({c.chunk_id: c.search_text for c in children})
        from .indexing import vector_metadata

        self._meta = {c.chunk_id: vector_metadata(c) for c in children}

    def _query_terms(self, question: str, scope: dict, context: dict | None = None) -> list[str]:
        """Scope words (APAC, Standard, 2026, v2.1...) are already enforced by the filter, so they
        carry no ranking information inside it and are dropped from the lexical query. So are the
        customer's other context values: in a 2025-vs-2026 comparison, "2026" names the other side's
        filter and only adds noise to the 2025 search."""
        drop = {t for v in scope.values() for t in tokens(str(v))}
        for v in (context or {}).values():
            for item in (v if isinstance(v, (list, tuple, set)) else [v]):
                drop |= set(tokens(str(item)))
        return expand([t for t in tokens(question) if t not in drop])

    def _search(self, vector: list[float], question: str, s: Search, context: dict | None = None) -> list[Match]:
        if not self.rerank:
            return self.store.query(vector, s.top_k, s.flt, self.namespace)
        dense = self.store.query(vector, max(self.pool, s.top_k * 4), s.flt, self.namespace)
        in_scope = [(cid, meta) for cid, meta in self._meta.items() if matches_filter(meta, s.flt)]
        by_id = {m.id: m for m in dense}
        per_parent = 1 if s.top_k <= 3 else 2

        def ranked(terms: list[str]) -> list[tuple[float, Match]]:
            # Lexical candidates: every saved child inside the same filter (the records the index was built from).
            return sorted(((self.lexical.score(terms, cid), by_id.get(cid) or Match(cid, 0.0, meta))
                           for cid, meta in in_scope), key=lambda t: (-t[0], t[1].id))[: len(dense)]

        chosen = fuse(dense, ranked(self._query_terms(question, s.scope, context)), s.top_k, per_parent)
        parts = [t for t in (self._query_terms(a, s.scope, context) for a in aspects(question)) if t]
        if len(parts) > 1:
            chosen = cover_aspects(chosen, [fuse(dense, ranked(t), 1, per_parent) for t in parts], s.top_k)
        return chosen

    def retrieve(self, question: str, context: dict | None = None, top_k: int | None = None,
                 baseline: bool = False) -> EvidenceBundle:
        started = time.perf_counter()
        context = {k: v for k, v in (context or {}).items() if v not in (None, "", [])}
        top_k = top_k or self.top_k
        planner = Planner(self.catalog, top_k)
        rt = route(question, context, self.catalog.products)
        searches: list[Search] = []
        missing: list[str] = []
        options: list[dict] = []
        warnings: list[str] = []
        for family in rt.families:
            if family == "support_guide":
                searches += planner.guide(question, context)
            else:
                found, need, offer = planner.scoped(family, question, context)
                searches += found
                if need and not found:
                    missing += [m for m in need if m not in missing]
                    options += offer
        if any(s.origin.get("region", "").startswith("labelled alternative") for s in searches):
            warnings.append("No region or plan was given, so each approved scope is shown as its own labelled "
                            "group. None of them is the customer's answer until their scope is known.")
            if "memo" not in rt.families and self.catalog.of("memo", region=GLOBAL_REGION, plan=ALL_PLANS):
                s = planner._exact("memo", max(self.catalog.values("memo", "effective_year")), GLOBAL_REGION,
                                   ALL_PLANS, "latest edition", region_origin="organisation-wide guidance")
                s.top_k = min(top_k, 3)
                searches.append(s)

        vector = None
        for s in searches:
            if s.status != RETRIEVED:
                continue
            if vector is None:
                vector = [float(x) for x in self.embedder.encode([question])[0]]
            s.hits = self._verify(self._search(vector, question, s, context), s.scope, s.family)
            s.parents = self._parents(s.hits)
            if not s.hits:
                s.status, s.note = INSUFFICIENT, "The filter matched no indexed passages."

        status = self._status(searches, missing)
        if status == RETRIEVED:
            scope_words = {t for s in searches for v in s.scope.values() for t in tokens(str(v))}
            gaps = declared_gaps(question, [h for s in searches for h in s.hits], scope_words)
            if gaps:
                status = PARTIAL
                warnings.append("The approved source says the exact value asked for is not provided: "
                                + " ".join(f"“{g}”" for g in gaps[:2]) + " The conditions it does give are shown.")
        if status == CLARIFY and not missing:
            missing = sorted({"effective_year"} if any(s.status == CLARIFY and s.family != "support_guide"
                                                        for s in searches) else {"product"})
        bundle = EvidenceBundle(question, context, status, rt, searches, warnings, missing, options)
        if baseline:
            if vector is None:
                vector = [float(x) for x in self.embedder.encode([question])[0]]
            target = next((s for s in searches if s.status == RETRIEVED), None)
            bundle.baseline = self._verify(self.store.query(vector, top_k, None, self.namespace),
                                           target.scope if target else {}, target.family if target else None)
        bundle.seconds = time.perf_counter() - started
        return bundle

    @staticmethod
    def _status(searches: list[Search], missing: list[str]) -> str:
        if missing and not any(s.status == RETRIEVED for s in searches):
            return CLARIFY
        states = [s.status for s in searches]
        if not states:
            return CLARIFY if missing else INSUFFICIENT
        if any(s == CLARIFY for s in states) and not any(s == RETRIEVED for s in states):
            return CLARIFY
        if all(s == INSUFFICIENT for s in states):
            return INSUFFICIENT
        if any(s == INSUFFICIENT for s in states):
            return PARTIAL
        return RETRIEVED

    def _verify(self, matches: list[Match], scope: dict, family: str | None) -> list[Hit]:
        hits = []
        for rank, m in enumerate(matches, start=1):
            expected = dict(scope)
            if family:
                expected["document_type"] = family
            mismatches = [f"{k}: wanted {v}, passage has {m.metadata.get(k, 'none')}"
                          for k, v in expected.items() if m.metadata.get(k) != v]
            hits.append(Hit(rank, m.score, m.id, self.children.get(m.id), m.metadata, mismatches))
        return hits

    def _parents(self, hits: list[Hit]) -> list[ParentView]:
        order: list[str] = []
        kids: dict[str, list[str]] = defaultdict(list)
        for h in hits:
            pid = h.metadata.get("parent_id") or (h.child.parent_id if h.child else None)
            if pid and pid in self.parents:
                if pid not in order:
                    order.append(pid)
                kids[pid].append(h.chunk_id)
        out = []
        for pid in order:
            p = self.parents[pid]
            out.append(ParentView(p, kids[pid], p.page_end > p.page or len(p.segments) > 1))
        return out


def filter_reason(meta: dict, flt: dict) -> str:
    """Which filter key would have excluded this passage (for the 'without filters' view)."""
    for key, cond in flt.items():
        if not matches_filter(meta, {key: cond}):
            want = cond.get("$eq") if isinstance(cond, dict) else cond
            return f"{key} is {meta.get(key, 'missing')}, not {want}"
    return ""
