"""Stage 5: split parent text into children (decision D7).

Four methods are available so the Chunking Lab can compare them on the same passage:
fixed, overlapping and recursive work on characters; semantic is the one used for records.

Semantic chunking here:
  1. Split the passage into units: headings, table blocks and prose sentences.
     pypdf output has no blank lines between paragraphs, so units come from line shape
     (short lines without end punctuation form a table block) and sentence ends.
  2. Merge neighbouring units while their embeddings are similar (cosine >= threshold) and
     the result stays within the 128-token limit of the embedding model. Below a minimum size
     (48 tokens) units always merge: a lone sentence is weak evidence and loses its context.
  3. Guards that override similarity:
     * a heading always joins the unit after it;
     * a table block is one unit; if it is too long it is split by lines and every later
       part carries the table's header line in its search_text, so a row is never read
       without its column names;
     * a sentence that starts an exclusion ("... are excluded", "... NOT eligible",
       "... does not ...") joins the rule before it when it fits.
No overlap is added between semantic children: overlap would cut table rows and exclusions
apart, and the parent record already gives full context at answer time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .cleaning import clean_for_search
from .embedding import Embedder
from .layout import Line, PageLayout

SHORT_LINE = 80
_END_PUNCT = re.compile(r"[.:;!?]$")
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"”’)]?\s+(?=[A-Z0-9“\"(])")
EXCLUSION_START = re.compile(
    r"^.{0,80}?\b(?:excluded|exclusions?|not eligible|NOT eligible|not covered|does not|do not apply)\b", re.S)


@dataclass
class Unit:
    start: int
    end: int
    kind: str                 # heading | prose | table | table_part
    table_header: str | None = None


@dataclass
class Chunk:
    start: int
    end: int
    search_text: str
    token_count: int
    table_header: str | None = None


# ----------------------------------------------------------------- comparison methods
def fixed_spans(text: str, size: int = 600) -> list[tuple[int, int]]:
    return [(i, min(i + size, len(text))) for i in range(0, len(text), size) if text[i:i + size].strip()]


def overlapping_spans(text: str, size: int = 600, overlap: int = 100) -> list[tuple[int, int]]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    step = size - overlap
    return [(i, min(i + size, len(text))) for i in range(0, len(text), step) if text[i:i + size].strip()]


def recursive_spans(text: str, size: int = 600, overlap: int = 100) -> list[tuple[int, int]]:
    spans, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind(sep, start + 1, end) for sep in ("\n\n", "\n", ". ", " "))
            if cut > start:
                end = cut + 1
        if text[start:end].strip():
            spans.append((start, end))
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return spans


# ----------------------------------------------------------------- semantic method
def _is_heading(line: Line, heading: re.Pattern[str]) -> bool:
    return is_section_heading(line.text, heading) is not None


def is_section_heading(text: str, heading: re.Pattern[str]) -> tuple[str, str] | None:
    """(number, title) if the line is a real section heading.

    Guards against wrapped sentences that happen to start with a number, e.g.
    '2026.2 remains the governing source': the major number must be small and the title
    must start with a capital letter.
    """
    match = heading.match(text.strip())
    if not match:
        return None
    number, title = match.group(1), match.group(2).strip()
    if int(number.split(".")[0]) >= 100 or not title[:1].isupper():
        return None
    return number, title


def _short(line: Line) -> bool:
    return len(line.text.strip()) < SHORT_LINE


def _skip_leading_headers(layout: PageLayout, unit: Unit) -> Unit:
    """A sentence that starts right after a page break would otherwise begin with the next page's
    running-header lines. Start it at the first real content line instead, so a child's original_text
    never opens with a repeated header (brief step 9). Headers in the middle of a sentence that runs
    across pages stay, because original_text must be one contiguous slice; search_text drops them."""
    content = layout.content_lines(unit.start, unit.end)
    if content and content[0].start > unit.start:
        gap = layout.text[unit.start:content[0].start]
        if not gap.strip() or all(ln.is_header for ln in layout.lines
                                  if ln.end > unit.start and ln.start < content[0].start and ln.text.strip()):
            return Unit(content[0].start, unit.end, unit.kind, unit.table_header)
    return unit


def build_units(layout: PageLayout, start: int, end: int, heading: re.Pattern[str]) -> list[Unit]:
    text = layout.text
    lines = layout.content_lines(start, end)
    units: list[Unit] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if _is_heading(line, heading):
            units.append(Unit(max(line.start, start), min(line.end, end), "heading"))
            i += 1
            continue
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        if (_short(line) and not _END_PUNCT.search(line.text.strip()) and nxt is not None
                and _short(nxt) and not _is_heading(nxt, heading)):
            j = i
            while j < len(lines) and _short(lines[j]) and not _is_heading(lines[j], heading):
                j += 1
            units.append(Unit(max(line.start, start), min(lines[j - 1].end, end), "table",
                              table_header=line.text.strip()))
            i = j
            continue
        j = i
        while j < len(lines) and not _is_heading(lines[j], heading):
            nl = lines[j + 1] if j + 1 < len(lines) else None
            if j > i and _short(lines[j]) and not _END_PUNCT.search(lines[j].text.strip()) \
                    and nl is not None and _short(nl):
                break  # a table starts here
            j += 1
        p_start, p_end = max(line.start, start), min(lines[j - 1].end, end)
        cursor = p_start
        for match in _SENTENCE_END.finditer(text, p_start, p_end):
            units.append(Unit(cursor, match.start(), "prose"))
            cursor = match.end()
        if cursor < p_end:
            units.append(Unit(cursor, p_end, "prose"))
        i = j
    units = [_skip_leading_headers(layout, u) for u in units if text[u.start:u.end].strip()]
    units = [u for u in units if u.end > u.start and text[u.start:u.end].strip()]
    # A fragment such as "Step 3." is not a sentence on its own: join it to what follows.
    merged: list[Unit] = []
    for unit in units:
        fragment = merged and len(text[merged[-1].start:merged[-1].end].split()) <= 2
        if fragment and merged[-1].kind == "prose" and unit.kind == "prose":
            merged[-1] = Unit(merged[-1].start, unit.end, "prose")
        else:
            merged.append(unit)
    return merged


def _search_text(layout: PageLayout, start: int, end: int, table_header: str | None) -> str:
    body = clean_for_search(layout.strip_headers(start, end)).text
    return f"{table_header}\n{body}" if table_header and not body.startswith(table_header) else body


def _unit_tokens(layout: PageLayout, unit: Unit, embedder: Embedder) -> int:
    header = unit.table_header if unit.kind == "table_part" else None
    return embedder.count_tokens(_search_text(layout, unit.start, unit.end, header))


def _split_long(layout: PageLayout, unit: Unit, embedder: Embedder, max_tokens: int) -> list[Unit]:
    """Split a unit that alone exceeds the limit: tables by rows, prose at clause or word breaks."""
    if _unit_tokens(layout, unit, embedder) <= max_tokens:
        return [unit]
    rows = layout.content_lines(unit.start, unit.end)
    if unit.kind in ("table", "table_part") and len(rows) > 1:
        parts: list[Unit] = []
        current = Unit(rows[0].start, rows[0].end, unit.kind, unit.table_header)
        for row in rows[1:]:
            grown = Unit(current.start, row.end, current.kind, unit.table_header)
            if _unit_tokens(layout, grown, embedder) <= max_tokens:
                current = grown
            else:
                parts.append(current)
                current = Unit(row.start, row.end, "table_part", unit.table_header)
        parts.append(current)
        if len(parts) > 1:
            return [q for part in parts for q in _split_long(layout, part, embedder, max_tokens)]
    text = layout.text
    mid = unit.start + (unit.end - unit.start) // 2
    cut = mid
    for sep in ("; ", ", ", " "):
        left, right = text.rfind(sep, unit.start + 1, mid), text.find(sep, mid, unit.end - 1)
        options = [q + len(sep) for q in (left, right) if q != -1 and unit.start < q + len(sep) < unit.end]
        if options:
            cut = min(options, key=lambda q: abs(q - mid))
            break
    if cut <= unit.start or cut >= unit.end:
        return [unit]  # cannot split further; reported by the token-limit quality check
    return (_split_long(layout, Unit(unit.start, cut, unit.kind, unit.table_header), embedder, max_tokens)
            + _split_long(layout, Unit(cut, unit.end, unit.kind, unit.table_header), embedder, max_tokens))


def semantic_chunks(layout: PageLayout, start: int, end: int, embedder: Embedder, heading: re.Pattern[str],
                    max_tokens: int = 128, threshold: float = 0.5, min_tokens: int = 48) -> list[Chunk]:
    units: list[Unit] = []
    for unit in build_units(layout, start, end, heading):
        units.extend(_split_long(layout, unit, embedder, max_tokens))
    if not units:
        return []
    text = layout.text
    vectors = embedder.encode([text[u.start:u.end] for u in units])

    def header_for(group: list[int]) -> str | None:
        first = units[group[0]]
        return first.table_header if first.kind == "table_part" else None

    def tokens(group: list[int]) -> int:
        return embedder.count_tokens(_search_text(layout, units[group[0]].start, units[group[-1]].end,
                                                  header_for(group)))

    groups: list[list[int]] = [[0]]
    for k in range(1, len(units)):
        prev, unit = units[k - 1], units[k]
        force = (prev.kind == "heading"
                 or (unit.kind == "prose" and EXCLUSION_START.match(text[unit.start:unit.end]))
                 or tokens(groups[-1]) < min_tokens)
        similar = float(np.dot(vectors[k - 1], vectors[k])) >= threshold
        candidate = groups[-1] + [k]
        if unit.kind == "heading":
            # A new section starts a new child, so a child never mixes two sections (memo children take
            # their section label from the heading before them).
            groups.append([k])
        elif (force or similar) and tokens(candidate) <= max_tokens:
            groups[-1] = candidate
        else:
            groups.append([k])

    # Fold a small leftover group into a neighbour when the result still fits.
    k = 0
    while k < len(groups):
        if len(groups) > 1 and tokens(groups[k]) < min_tokens:
            starts_section = units[groups[k][0]].kind == "heading"
            if k > 0 and not starts_section and tokens(groups[k - 1] + groups[k]) <= max_tokens:
                groups[k - 1] += groups.pop(k)
                continue
            if (k + 1 < len(groups) and units[groups[k + 1][0]].kind != "heading"
                    and tokens(groups[k] + groups[k + 1]) <= max_tokens):
                groups[k] += groups.pop(k + 1)
                continue
        k += 1

    chunks = []
    for group in groups:
        s, e = units[group[0]].start, units[group[-1]].end
        header = header_for(group)
        search = _search_text(layout, s, e, header)
        if search.strip():
            chunks.append(Chunk(s, e, search, embedder.count_tokens(search), header))
    return chunks
