"""Stage 4: build search_text from original_text without changing meaning (decision D6).

original_text is never edited. search_text is what gets embedded:
  1. repeated page header lines removed (done by the caller via PageLayout)
  2. a small, safe abbreviation map ("hrs" -> "hours"), never applied inside quotes,
     backticks or command-like lines
  3. spaces collapsed, blank lines removed

fidelity_problems() then proves that protected tokens (negations, error codes, amounts,
percentages, versions, IDs, commands) are byte-identical and in the same order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

ABBREVIATIONS: dict[str, str] = {"hrs": "hours", "hr": "hour", "mins": "minutes", "secs": "seconds",
                                 "approx": "approximately"}
# The abbreviation's own dot is dropped only mid-sentence ("approx. 4 hours"); a dot that also ends the
# sentence ("within 4 hrs.") is kept, so sentence boundaries do not change.
_ABBREV = re.compile(r"\b(" + "|".join(sorted(ABBREVIATIONS, key=len, reverse=True))
                     + r")\b(?:\.(?=\s+(?-i:[a-z0-9])))?", re.I)

# Spans that must not be touched at all.
_PROTECTED_SPAN = re.compile(r"`[^`\n]*`|“[^”\n]*”|\"[^\"\n]*\"")
_COMMAND_LINE = re.compile(r"(?:\s--?[a-z][\w-]*|^\s*\$\s|\w+\s*=\s*\S|/\w+/)")

# Tokens whose exact spelling carries meaning.
PROTECTED_TOKEN = re.compile(
    r"\bNOT\b|\bCAN'T\b|\bcan't\b|\bnot\b|\bnever\b|\bno\b"     # negation
    r"|\$\d[\d,]*(?:\.\d+)?"                                     # amounts
    r"|\b\d+(?:\.\d+)?%"                                          # percentages
    r"|\bv\d+(?:\.\d+)+\b"                                        # product versions
    r"|\b[A-Z]{1,6}-\d{2,}\b"                                     # IDs and codes: ORG-000184, EX-204, SAML-104
    r"|\bE\d{2}\b"                                                # SyncBridge codes: E03, E30
    r"|--[a-z][\w-]*"                                             # command flags
)


@dataclass
class CleaningResult:
    text: str
    applied: dict[str, int] = field(default_factory=dict)


def _expand_line(line: str, applied: dict[str, int]) -> str:
    if _COMMAND_LINE.search(line):
        return line
    out, last = [], 0
    for span in _PROTECTED_SPAN.finditer(line):
        out.append(_expand_plain(line[last:span.start()], applied))
        out.append(span.group(0))
        last = span.end()
    out.append(_expand_plain(line[last:], applied))
    return "".join(out)


def _expand_plain(text: str, applied: dict[str, int]) -> str:
    def repl(match: re.Match[str]) -> str:
        word = match.group(1)
        full = ABBREVIATIONS[word.lower()]
        applied[f"{word.lower()}→{full}"] = applied.get(f"{word.lower()}→{full}", 0) + 1
        return full.capitalize() if word[0].isupper() else full

    return _ABBREV.sub(repl, text)


def clean_for_search(body: str) -> CleaningResult:
    """body is original text with header lines already removed."""
    applied: dict[str, int] = {}
    lines = [_expand_line(line, applied) for line in body.split("\n")]
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in lines]
    kept = [line for line in lines if line]
    if len(kept) != len(lines):
        applied["blank lines removed"] = len(lines) - len(kept)
    return CleaningResult("\n".join(kept), applied)


def protected_tokens(text: str) -> list[str]:
    return PROTECTED_TOKEN.findall(text)


def fidelity_problems(body: str, search_text: str) -> list[str]:
    """Differences in protected tokens between the header-free original and search_text."""
    before, after = protected_tokens(body), protected_tokens(search_text)
    if before == after:
        return []
    missing = [t for t in before if t not in after]
    added = [t for t in after if t not in before]
    problems = []
    if missing:
        problems.append(f"lost or changed: {sorted(set(missing))}")
    if added:
        problems.append(f"introduced: {sorted(set(added))}")
    if not problems:
        problems.append("protected tokens re-ordered")
    return problems
