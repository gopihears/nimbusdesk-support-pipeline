"""Stage 10 (no-key mode): extractive enrichment.

Everything is copied from the child's own text, so it can never add a fact, drop a
negation or invent a number. The LLM mode (M3) must pass the same post-check: every
number and identifier in its summary has to appear in original_text.
"""

from __future__ import annotations

import re
from collections import Counter

from .cleaning import PROTECTED_TOKEN
from .models import ChildEnrichment

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9“\"(])")
_WORD = re.compile(r"\b[A-Za-z][A-Za-z0-9._/-]{2,}\b")
STOPWORDS = frozenset("""
the and for with from this that shall must only when where into after before are was were been being
has have had not but can may any all its their there than then them they which while who whom whose
under over also such each other more most some same does did doing done per via within without
between because about above below again further once here very just should would could will
""".split())
SUMMARY_LIMIT = 320


def _summary(text: str) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    sentences = _SENTENCE.split(flat)
    out = ""
    for sentence in sentences:
        candidate = f"{out} {sentence}".strip()
        if len(candidate) > SUMMARY_LIMIT and out:
            break
        out = candidate
        if len(out) >= SUMMARY_LIMIT // 2:
            break
    if len(out) > SUMMARY_LIMIT:
        out = out[:SUMMARY_LIMIT].rsplit(" ", 1)[0] + " …"
    return out


def _keywords(text: str, limit: int = 10) -> list[str]:
    exact = []
    for token in PROTECTED_TOKEN.findall(text):
        if token.lower() in {"not", "no", "never", "can't"} or token in exact:
            continue
        exact.append(token)
    counts = Counter(w.lower() for w in _WORD.findall(text) if w.lower() not in STOPWORDS)
    words = [w for w, _ in counts.most_common(limit * 2) if w not in {e.lower() for e in exact}]
    return (exact + words)[:limit]


def extractive(section: str, search_text: str) -> ChildEnrichment:
    title = re.sub(r"^\d+(?:\.\d+)*\s+", "", section).strip() or section
    keywords = _keywords(search_text)
    codes = [k for k in keywords if re.fullmatch(r"[A-Z]{1,6}-?\d{2,}", k)]
    questions = [f"What does the '{title}' section say?"]
    if codes:
        questions.append(f"What does this say about {codes[0]}?")
    elif len(keywords) > 1:
        questions.append(f"What does this say about {keywords[0]} and {keywords[1]}?")
    return ChildEnrichment(title=title, summary=_summary(search_text), keywords=keywords,
                           questions=questions, mode="extractive")
