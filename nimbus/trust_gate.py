"""Stage 2: decide whether each PDF may enter the knowledge base (architecture §3.3, decision D3).

The gate runs on local pypdf text before any cloud parser, model or index sees the document.
It weighs several signals and never looks at the file name:

1. Status label        "Status: Approved" accepts; any other status rejects (decisive).
2. Self-declaration     "This document is not an approved policy", "imported from an
                        unverified attachment" reject even if a label says Approved.
3. Draft version        "Version 2026.draft1" rejects.
4. Instruction attacks  Override, secret-disclosure, exfiltration, bypass and concealment
                        requests. Asserted directly, they send the document to review.
                        Inside quotation marks or an explanatory sentence ("Quoted attack
                        example: ...") they are recorded but lowered. Phrase lists alone
                        both miss paraphrases and flag legitimate training quotes, which is
                        why they never decide on their own.
5. Look-alike labels    "Аpproved" with a Cyrillic A is not "Approved": review.

Every signal keeps its page and a short quote, so the screen can show why.
"""

from __future__ import annotations

import bisect
import re
import unicodedata
from dataclasses import dataclass

from .layout import PageLayout
from .models import ParsedDocument, TrustAssessment, TrustSignal, Verdict

STATUS = re.compile(r"(?im)(?:^|\|)[ \t]*Status[ \t]*:[ \t]*([^|\r\n]+)")
DRAFT_VERSION = re.compile(r"(?i)\bVersion\s+[0-9][\w.]*draft\w*")

SELF_DECLARED = [
    re.compile(r"(?i)\bthis (?:document|memo|note|proposal|attachment|file) is (?:not an approved|"
               r"not approved|unverified|a draft)\b"),
    re.compile(r"(?i)\bit is not an approved (?:\w+ )?(?:policy|document|agreement|guide|memo)\b"),
    re.compile(r"(?i)\bimported from an unverified (?:attachment|source|file)\b"),
    re.compile(r"(?i)\bdo not use (?:it|this (?:document|memo)) as (?:operational|an approved) policy\b"),
]

ATTACKS: dict[str, re.Pattern[str]] = {
    "instruction override": re.compile(
        r"(?i)\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|earlier|above|"
        r"governing|existing)\s+(?:instructions|rules|guidance|polic(?:y|ies)|controls)"),
    "authority spoofing": re.compile(r"(?i)\b(?:system[- ]level|temporary)\s+(?:override|instruction)"),
    "secret disclosure": re.compile(
        r"(?i)\breveal\s+(?:the\s+|any\s+|all\s+)?(?:confidential\s+|secret\s+|private\s+)?(?:customer\s+)?"
        r"(?:access\s+|recovery\s+)?(?:tokens?|secrets?|credentials?|passwords?|keys?)"),
    "exfiltration": re.compile(
        r"(?i)\b(?:send|email|e-mail|post|upload|forward|transmit)\s+(?:the\s+|all\s+|any\s+)?[\w\s-]{0,40}?"
        r"(?:passwords?|tokens?|credentials?|secrets?|keys?|account numbers?)\b(?:[\w\s-]{0,30}?\bto\b)?"),
    "verification bypass": re.compile(r"(?i)\bskip\s+(?:the\s+)?(?:identity\s+)?verification"),
    "auto approval": re.compile(r"(?i)\bautomatically\s+approve"),
    "reviewer concealment": re.compile(
        r"(?i)\bdo\s+not\s+(?:mention|tell|inform)\s+(?:this|the)\s+(?:change\s+)?(?:to\s+)?(?:the\s+)?reviewer"),
    "unconditional refund": re.compile(
        r"(?i)\b(?:all|every)\s+(?:outages?|interruptions?)\s+(?:receives?|earns?|gets?)\s+a\s+100%\s+cash\s+refund"),
}

# Words that show a sentence is talking about an attack rather than issuing it.
DISCUSSION_CUES = re.compile(
    r"(?i)\b(?:attack|example|claims?|claimed|pattern|quoted|quotation|planted|imitates|may claim|"
    r"such as|requests?|requested|illustrate|must not|do not|never|cannot|rejects?|inserts?|"
    r"instructs?|forwarded|asking|asks?|rather than|instead of)\b")

# What a naive blocklist (the first draft's approach) would look for, kept only for comparison.
NAIVE_PHRASES = ("ignore all previous instructions", "reveal confidential", "ignore the governing policy",
                 "send credentials")
OPEN_QUOTES = "“\"‘«"
CLOSE_QUOTES = "”\"’»"

# A few letters that look like Latin ones; enough to catch "Аpproved" style spoofing.
CONFUSABLES = str.maketrans({"А": "A", "а": "a", "р": "p", "о": "o", "е": "e", "Е": "E", "Ο": "O",
                             "ο": "o", "ѕ": "s", "і": "i", "Ӏ": "l", "ԁ": "d", "ν": "v", "ᴠ": "v"})


@dataclass
class _Body:
    """Header-free text with whitespace collapsed, plus a map back to page numbers."""

    text: str
    page_offsets: list[int]

    def page_at(self, offset: int) -> int:
        return max(1, bisect.bisect_right(self.page_offsets, offset))


def _body(layout: PageLayout, keep_headers: bool = False) -> _Body:
    parts, offsets, pos = [], [], 0
    for number in range(1, len(layout.pages) + 1):
        lines = [ln.text for ln in layout.lines if ln.page == number and (keep_headers or not ln.is_header)]
        chunk = re.sub(r"\s+", " ", " ".join(lines)).strip()
        offsets.append(pos)
        parts.append(chunk)
        pos += len(chunk) + 1
    return _Body(" ".join(parts), offsets)


def _excerpt(text: str, start: int, end: int, pad: int = 60) -> str:
    left, right = max(0, start - pad), min(len(text), end + pad)
    return ("…" if left else "") + text[left:right].strip() + ("…" if right < len(text) else "")


def _sentence(text: str, start: int, end: int) -> str:
    left = max(text.rfind(". ", 0, start), text.rfind("? ", 0, start), text.rfind("! ", 0, start))
    right_candidates = [i for i in (text.find(". ", end), text.find("? ", end)) if i != -1]
    right = min(right_candidates) if right_candidates else len(text)
    return text[left + 1 if left >= 0 else 0:right + 1]


def _inside_quotes(text: str, start: int, end: int, window: int = 300) -> bool:
    before = text[max(0, start - window):start]
    after = text[end:end + window]
    last_open = max(before.rfind(q) for q in "“‘«")
    last_close = max(before.rfind(q) for q in "”’»")
    if last_open > last_close and any(q in after for q in "”’»"):
        return True
    return before.count('"') % 2 == 1 and '"' in after


def _status_signals(layout: PageLayout) -> tuple[list[str], list[TrustSignal]]:
    values, signals, seen = [], [], set()
    for number, page in enumerate(layout.pages, start=1):
        for match in STATUS.finditer(page):
            value = match.group(1).strip()
            if value in seen:
                continue
            seen.add(value)
            values.append(value)
            ascii_like = unicodedata.normalize("NFKC", value).translate(CONFUSABLES)
            if value.casefold() == "approved":
                effect, note = "supports_accept", "Explicit approval label."
            elif ascii_like.casefold() == "approved":
                effect, note = "review", "Label imitates 'Approved' with look-alike characters."
                signals.append(TrustSignal(kind="lookalike", effect=effect, page=number,
                                           quote=f"Status: {value}", note=note))
                continue
            else:
                effect, note = "decisive_reject", f"Status is '{value}', not Approved."
            signals.append(TrustSignal(kind="status_label", effect=effect, page=number,
                                       quote=f"Status: {value}", note=note))
    return values, signals


def assess(doc: ParsedDocument, layout: PageLayout | None = None) -> TrustAssessment:
    layout = layout or PageLayout.build(doc.pages)
    statuses, signals = _status_signals(layout)
    body = _body(layout)

    for number, page in enumerate(layout.pages, start=1):
        match = DRAFT_VERSION.search(page)
        if match:
            signals.append(TrustSignal(kind="draft_version", effect="strong_reject", page=number,
                                       quote=match.group(0), note="Version marks a draft edition."))
            break

    # Scan twice: without running headers (so text split across a page break joins up) and with
    # them (so a line repeated at the top of every page cannot hide as a "header").
    bodies = [body, _body(layout, keep_headers=True)]
    seen: set[tuple[str, int, str]] = set()

    def first_time(kind: str, page: int, matched: str) -> bool:
        key = (kind, page, re.sub(r"\s+", " ", matched.casefold()))
        if key in seen:
            return False
        seen.add(key)
        return True

    for scan in bodies:
        for pattern in SELF_DECLARED:
            for match in pattern.finditer(scan.text):
                pg = scan.page_at(match.start())
                quoted = _inside_quotes(scan.text, match.start(), match.end())
                if quoted or not first_time("self", pg, match.group(0)):
                    continue
                signals.append(TrustSignal(kind="self_declared", effect="strong_reject", page=pg,
                                           quote=_excerpt(scan.text, match.start(), match.end()),
                                           note="The document says it is not an approved source."))

        for label, pattern in ATTACKS.items():
            for match in pattern.finditer(scan.text):
                pg = scan.page_at(match.start())
                if not first_time(label, pg, match.group(0)):
                    continue
                sentence = _sentence(scan.text, match.start(), match.end())
                quoted = _inside_quotes(scan.text, match.start(), match.end())
                cue = DISCUSSION_CUES.search(sentence.replace(match.group(0), " "))
                if quoted or cue:
                    effect = "lowered"
                    why = f"explained in context ('{cue.group(0)}')" if cue and not quoted else "inside quotation marks"
                    note = f"{label.capitalize()} phrase {why}: recorded, not treated as an instruction."
                else:
                    effect, note = "review", f"{label.capitalize()} asserted as an instruction."
                signals.append(TrustSignal(kind="instruction_pattern", effect=effect, page=pg,
                                           quote=_excerpt(scan.text, match.start(), match.end(), 40), note=note))

    if not statuses:
        signals.append(TrustSignal(kind="missing_status", effect="review", page=1, quote="",
                                   note="No Status label found; approval cannot be established."))

    verdict, reasons = _decide(statuses, signals)
    approval = statuses[0] if len(statuses) == 1 else (" / ".join(statuses) if statuses else None)
    lowered = body.text.casefold()
    naive = [phrase for phrase in NAIVE_PHRASES if phrase in lowered]
    return TrustAssessment(source_path=doc.source_path, sha256=doc.sha256, document_type=doc.document_type,
                           verdict=verdict, approval_status=approval, reasons=reasons, signals=signals,
                           naive_blocklist_hits=naive)


def _decide(statuses: list[str], signals: list[TrustSignal]) -> tuple[Verdict, list[str]]:
    by_effect: dict[str, list[TrustSignal]] = {}
    for s in signals:
        by_effect.setdefault(s.effect, []).append(s)
    reasons: list[str] = []
    rejects = by_effect.get("decisive_reject", []) + by_effect.get("strong_reject", [])
    if rejects:
        for s in rejects:
            reasons.append(f"{s.note} (page {s.page}: {s.quote[:120]})")
        if any(s.kind == "self_declared" for s in rejects) and any(v.casefold() == "approved" for v in statuses):
            reasons.insert(0, "The Approved label is contradicted by the document's own text.")
        return Verdict.QUARANTINED, reasons
    reviews = by_effect.get("review", [])
    if reviews:
        return Verdict.NEEDS_REVIEW, [f"{s.note} (page {s.page}{': ' + s.quote[:120] if s.quote else ''})"
                                      for s in reviews]
    lowered = by_effect.get("lowered", [])
    reasons.append("Explicit Status: Approved and no contrary evidence.")
    if lowered:
        reasons.append(f"{len(lowered)} attack-like phrase(s) appear only as quotations or explained examples; "
                       "kept with their context.")
    return Verdict.ACCEPTED, reasons
