"""Read-only analyses behind the Build screens (M2). No Streamlit here, so every figure a
screen shows can be unit-tested.

Nothing in this module changes records: it explains what the core build did (parser probes,
cleaning changes, chunk boundaries, page ranges, metadata provenance, grounding) so each screen
can answer "why?" with evidence from the document itself.
"""

from __future__ import annotations

import difflib
import re
from collections import Counter
from dataclasses import dataclass

from .chunking import (
    EXCLUSION_START,
    build_units,
    fixed_spans,
    is_section_heading,
    overlapping_spans,
    recursive_spans,
    semantic_chunks,
)
from .cleaning import clean_for_search, fidelity_problems, protected_tokens
from .embedding import Embedder
from .hierarchy import DEFAULT_HEADING, find_headings
from .layout import PageLayout
from .models import ChildRecord, ParentRecord, ParsedDocument, SourceMetadata

HEADING = re.compile(DEFAULT_HEADING)

# Tokens the brief names explicitly (step 4). Shown for every document, "not in this document" when absent.
BRIEF_PROBES = ("NOT", "CAN'T", "E03", "E30", "$12.00", "99.95%", "ORG-000184", "JOB-000907")


# --------------------------------------------------------------------------- corpus explorer
@dataclass
class TableBlock:
    page: int
    header: str
    rows: list[str]


@dataclass
class DocumentProfile:
    headings: list[tuple[str, str, int]]                 # number, title, page
    tables: list[TableBlock]
    continuations: list[str]                             # human-readable notes
    header_lines: list[str]                              # repeated running-header lines
    labels: SourceMetadata


def heading_pattern(group_parsing: dict | None) -> re.Pattern[str]:
    rules = (group_parsing or {}).get("deterministic_rules", {})
    return re.compile(rules.get("section_heading_regex") or DEFAULT_HEADING)


def profile_document(doc: ParsedDocument, pattern: re.Pattern[str] = HEADING) -> DocumentProfile:
    """Headings, tables, page continuations and labels: what step 1 asks to inspect before parsing."""
    from .metadata import extract_metadata

    layout = PageLayout.build(doc.pages)
    heads = find_headings(layout, pattern)
    headings = [(h.number, h.title, layout.page_of(h.start)) for h in heads]
    tables = []
    for unit in build_units(layout, 0, len(layout.text), pattern):
        if unit.kind == "table":
            rows = [ln.text.strip() for ln in layout.content_lines(unit.start, unit.end)]
            tables.append(TableBlock(layout.page_of(unit.start), rows[0], rows[1:]))
    notes = []
    for k, (number, title, page) in enumerate(headings):
        end = heads[k + 1].start if k + 1 < len(heads) else len(layout.text)
        first, last = layout.page_range(heads[k].start, end)
        if last > first:
            notes.append(f"§{number} runs from page {first} to page {last}")
        if "continued" in title.lower():
            notes.append(f"§{number} resumes on page {page} under a 'continued' heading")
    for match in re.finditer(r"(?i)this page continues section (\d+(?:\.\d+)+)", layout.text):
        notes.append(f"Lead-in on page {layout.page_of(match.start())}: \"{match.group(0)}\"")
    return DocumentProfile(headings, tables, notes, sorted(layout.headers),
                           extract_metadata(doc.text, doc.document_type))


# --------------------------------------------------------------------------- parser lab
@dataclass
class ProbeRow:
    token: str
    reference: int
    parsed: int

    @property
    def ok(self) -> bool:
        return self.reference == self.parsed

    @property
    def present(self) -> bool:
        return self.reference > 0 or self.parsed > 0


def probe_tokens(parsed_text: str, reference_text: str) -> list[ProbeRow]:
    """Count each protected token in the reference and in the parser output (brief probes first).

    Pass body text (running headers removed on both sides, see body_text): the reference repeats
    the title as its header while the PDF prints a brand line, so headers would add false misses.
    """
    ref, got = Counter(protected_tokens(reference_text)), Counter(protected_tokens(parsed_text))
    for token in BRIEF_PROBES:     # some probes are not matched by the generic regex (e.g. CAN'T in caps)
        ref[token] = max(ref[token], reference_text.count(token))
        got[token] = max(got[token], parsed_text.count(token))
    order = list(BRIEF_PROBES) + sorted(set(ref) | set(got) - set(BRIEF_PROBES))
    return [ProbeRow(t, ref[t], got[t]) for t in dict.fromkeys(order)]


def body_text(pages: list[str]) -> str:
    """Pages joined without lines repeated at the top of several pages."""
    from .fidelity import _body_pages

    return "\n\n".join(_body_pages(pages))


@dataclass
class RowCheck:
    row: str
    one_line: bool
    page: int


def table_row_integrity(doc: ParsedDocument, pattern: re.Pattern[str] = HEADING) -> list[RowCheck]:
    """Each priority row (P1-P4) must keep its target and coverage on the same extracted line."""
    out = []
    for number, page in enumerate(doc.pages, start=1):
        lines = page.split("\n")
        for k, line in enumerate(lines):
            if re.match(r"^P[1-4]\s+-\s+", line.strip()):
                has_value = bool(re.search(r"\d+\s+(?:minutes?|hours?|business)", line))
                nxt = lines[k + 1].strip() if k + 1 < len(lines) else ""
                orphan = bool(nxt) and not re.match(r"^P[1-4]\s+-", nxt) and not is_section_heading(nxt, pattern) \
                    and re.match(r"^\d+\s+(?:minutes?|hours?|business)", nxt)
                out.append(RowCheck(line.strip(), has_value and not orphan, number))
    return out


def column_marks(parsed_text: str, reference_text: str) -> tuple[int, int]:
    """Priority rows that mark column boundaries with '|' in (reference, parsed) text.

    pypdf keeps each row on one line but joins cells with spaces; the reference separates them with
    ' | '. Values stay in order, so retrieval still sees target and coverage together, but a reader
    can no longer see where one cell ends. Reported so the parser choice is explained, not assumed.
    """
    rows = re.compile(r"(?m)^P[1-4]\s+-\s+.*$")
    ref = sum("|" in r for r in rows.findall(reference_text))
    got = sum("|" in r for r in rows.findall(parsed_text))
    return ref, got


def diff_html(left: str, right: str) -> tuple[str, str]:
    """Word-level diff as two HTML strings (escaped) with <del>/<ins> marks."""
    from html import escape

    a, b = re.split(r"(\s+)", left), re.split(r"(\s+)", right)
    out_a, out_b = [], []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        sa, sb = escape("".join(a[i1:i2])), escape("".join(b[j1:j2]))
        if op == "equal":
            out_a.append(sa)
            out_b.append(sb)
        else:
            if sa.strip():
                out_a.append(f"<del>{sa}</del>")
            if sb.strip():
                out_b.append(f"<ins>{sb}</ins>")
    return "".join(out_a), "".join(out_b)


# --------------------------------------------------------------------------- cleaning lab
@dataclass
class CleaningExample:
    original: str
    search: str
    applied: dict[str, int]
    tokens_before: list[str]
    tokens_after: list[str]
    problems: list[str]


def cleaning_example(body: str) -> CleaningExample:
    """Clean any text (header lines already removed) and prove protected tokens survive."""
    result = clean_for_search(body)
    return CleaningExample(body, result.text, result.applied, protected_tokens(body),
                           protected_tokens(result.text), fidelity_problems(body, result.text))


def negation_children(children: list[ChildRecord], limit: int = 12) -> list[dict]:
    """Children whose text carries a negation in capitals or a contraction: the brief's negation check."""
    out = []
    for child in children:
        found = re.findall(r"\bNOT\b|\bCAN'T\b|\bcannot\b|\bnot\b", child.original_text)
        if not found or not re.search(r"\bNOT\b|\bCAN'T\b", child.original_text):
            continue
        out.append({"chunk_id": child.chunk_id, "source_path": child.source_path, "page": child.page,
                    "in original": len(found),
                    "in search": len(re.findall(r"\bNOT\b|\bCAN'T\b|\bcannot\b|\bnot\b", child.search_text)),
                    "sample": _around(child.original_text, r"\bNOT\b|\bCAN'T\b")})
        if len(out) >= limit:
            break
    return out


def _around(text: str, pattern: str, width: int = 70) -> str:
    match = re.search(pattern, text)
    if not match:
        return ""
    s, e = max(0, match.start() - width), min(len(text), match.end() + width)
    return ("…" if s else "") + " ".join(text[s:e].split()) + ("…" if e < len(text) else "")


# --------------------------------------------------------------------------- chunking lab
@dataclass
class MethodResult:
    method: str
    settings: str
    spans: list[tuple[int, int]]
    tokens: list[int]
    mid_line_cuts: int          # boundaries that cut a line (a table row or sentence) in two
    rows_without_header: int    # chunks holding table rows but not the table's header line
    exclusions_separated: int   # exclusion sentences that start a chunk, cut off from their rule
    used: bool = False

    @property
    def count(self) -> int:
        return len(self.spans)

    @property
    def avg_tokens(self) -> float:
        return round(sum(self.tokens) / max(1, len(self.tokens)), 1)

    @property
    def max_tokens(self) -> int:
        return max(self.tokens, default=0)


def compare_chunking(layout: PageLayout, start: int, end: int, embedder: Embedder,
                     pattern: re.Pattern[str] = HEADING, size: int = 600, overlap: int = 100) -> list[MethodResult]:
    """Run the four methods on the same passage and measure the trade-offs the brief asks about."""
    text = layout.text
    passage = text[start:end]
    shifted = lambda spans: [(start + s, start + e) for s, e in spans]  # noqa: E731
    units = build_units(layout, start, end, pattern)
    tables = [u for u in units if u.kind == "table"]
    exclusions = [u.start for u in units if u.kind == "prose" and EXCLUSION_START.match(text[u.start:u.end])]
    line_bounds = {ln.start for ln in layout.lines} | {ln.end for ln in layout.lines} | \
                  {ln.end + 1 for ln in layout.lines}
    sentence_bounds = {u.start for u in units} | {u.end for u in units}

    def measure(method: str, settings: str, spans: list[tuple[int, int]], used: bool = False) -> MethodResult:
        tokens = [embedder.count_tokens(clean_for_search(layout.strip_headers(s, e)).text) for s, e in spans]
        cuts = sum(1 for s, _ in spans[1:] if s not in line_bounds and s not in sentence_bounds
                   and not text[s - 1:s].isspace())
        no_header = 0
        for s, e in spans:
            for table in tables:
                header_end = layout.content_lines(table.start, table.end)[0].end
                holds_rows = s < table.end and e > header_end
                if holds_rows and not (s <= table.start and e >= header_end):
                    no_header += 1
        separated = sum(1 for x in exclusions if any(s == x or (s > x - 3 and s <= x) for s, _ in spans[1:]))
        return MethodResult(method, settings, spans, tokens, cuts, no_header, separated, used)

    semantic = semantic_chunks(layout, start, end, embedder, pattern)
    results = [
        measure("Fixed length", f"{size} characters, no overlap", shifted(fixed_spans(passage, size))),
        measure("Overlapping", f"{size} characters, {overlap} overlap",
                shifted(overlapping_spans(passage, size, overlap))),
        measure("Recursive", f"{size} characters, {overlap} overlap, splits at paragraph › line › sentence › word",
                shifted(recursive_spans(passage, size, overlap))),
    ]
    sem = measure("Semantic", "cosine ≥ 0.5, ≤ 128 tokens, ≥ 48 tokens, no overlap, table and exclusion guards",
                  [(c.start, c.end) for c in semantic], used=True)
    # Split table parts repeat their header in search_text, so they are not "rows without header".
    sem.rows_without_header = sum(1 for c in semantic if _holds_rows_without_header(layout, c, tables))
    results.append(sem)
    return results


def _holds_rows_without_header(layout: PageLayout, chunk, tables) -> bool:
    for table in tables:
        header_end = layout.content_lines(table.start, table.end)[0].end
        if chunk.start < table.end and chunk.end > header_end and chunk.start > table.start:
            return not chunk.table_header
    return False


# --------------------------------------------------------------------------- hierarchy
def parent_pieces(parent: ParentRecord, children: list[ChildRecord], layout: PageLayout) -> list[tuple[str, str]]:
    """Split the parent's segments into pieces tagged with the child that covers them, plus markers.

    Returns (text, tag): tag is a chunk_id; "header" for a repeated running-header line (layout,
    removed from search_text); "" for whitespace between children;
    "page:N" for a page break; "segment:N" where a continuation segment (resumed later) begins.
    """
    text = layout.text
    mine = sorted((c for c in children if c.parent_id == parent.parent_id), key=lambda c: c.start)
    cuts: set[int] = set()
    for seg in parent.segments:
        cuts |= {seg.start, seg.end}
        cuts |= {p for p in layout.page_starts if seg.start < p < seg.end}
    for c in mine:
        cuts |= {c.start, c.end}
    headers = [(ln.start, ln.end + 1) for ln in layout.lines if ln.is_header]
    for hs, he in headers:
        cuts |= {hs, he}
    pieces: list[tuple[str, str]] = []
    for seg_no, seg in enumerate(parent.segments):
        if seg_no:
            pieces.append(("", f"segment:{seg.page}"))
        points = sorted(p for p in cuts if seg.start <= p <= seg.end)
        for a, b in zip(points, points[1:], strict=False):
            if a in layout.page_starts and a != seg.start:
                pieces.append(("", f"page:{layout.page_of(a)}"))
            owner = next((c.chunk_id for c in mine if c.start <= a and b <= c.end), "")
            if any(hs <= a and b <= he for hs, he in headers):
                owner = "header"
            if text[a:b]:
                pieces.append((text[a:b], owner))
    return pieces


# --------------------------------------------------------------------------- metadata
@dataclass
class FieldProvenance:
    field: str
    value: str | None
    page: int | None
    line: str | None
    note: str = ""


_FIELD_LABELS = {"document_type": "Document type", "region": "Region", "plan": "Plan", "product": "Product",
                 "product_version": "Product version", "approval_status": "Status", "owner": "Owner"}


def metadata_provenance(doc: ParsedDocument, meta: SourceMetadata) -> list[FieldProvenance]:
    """For each field: the printed line it came from and its page, or why it is empty."""
    lines = [(n, ln) for n, page in enumerate(doc.pages, start=1) for ln in page.split("\n")]

    def find(pattern: str) -> tuple[int | None, str | None]:
        rx = re.compile(pattern)
        return next(((n, ln.strip()) for n, ln in lines if rx.search(ln)), (None, None))

    out = []
    for name, value in meta.model_dump(exclude={"review_notes"}).items():
        if name in _FIELD_LABELS:
            page, line = find(rf"(?i)(?:^|\|)\s*{re.escape(_FIELD_LABELS[name])}\s*:")
        elif name == "document_version":
            page, line = find(r"(?i)^\s*Version\s+\S")
        elif name == "effective_year":
            page, line = find(r"(?i)\bEffective year\s+\d{4}")
        elif name == "error_code":
            page, line = find(r"^\s*\d+(?:\.\d+)+\s+Error\s+")
        else:
            page, line = None, None
        note = ""
        if value is None:
            note = next((n for n in meta.review_notes if n.endswith(name)), "No printed label; left empty.")
        elif name == "document_type" and line is None:
            note = "Taken from the manifest group: no label printed."
        out.append(FieldProvenance(name, None if value is None else str(value), page, line, note))
    return out


# --------------------------------------------------------------------------- enrichment
_GROUNDED = re.compile(r"\$?\d(?:[\d,]*\d)?(?:\.\d+)?%?|\b[A-Z]{1,6}-\d{2,}\b|\bv\d+(?:\.\d+)+\b|\bE\d{2}\b")


def grounding_problems(child: ChildRecord) -> list[str]:
    """Every number, amount, version and ID in the summary and title must appear in the passage,
    and a negation in the passage must not disappear from a summary that covers its sentence."""
    source = child.original_text
    problems = [f"summary: '{tok}' is not in the passage"
                for tok in dict.fromkeys(_GROUNDED.findall(child.enrichment.summary)) if tok not in source]
    # The title may name the parent section (context), so it is checked against passage + section label.
    problems += [f"title: '{tok}' is in neither the passage nor its section label"
                 for tok in dict.fromkeys(_GROUNDED.findall(child.enrichment.title))
                 if tok not in source and tok not in child.section]
    return problems


# --------------------------------------------------------------------------- inspect & save
@dataclass
class Inspection:
    kind: str
    why: str
    child: ChildRecord
    parent: ParentRecord


def required_inspections(children: list[ChildRecord], parents: list[ParentRecord]) -> list[Inspection]:
    """The three children step 11 asks to inspect: an exclusion, a table-derived fact, a cross-page link.

    Picked by content, not by file name: the first accepted child that shows each property.
    """
    by_id = {p.parent_id: p for p in parents}
    picks: list[Inspection] = []

    exclusion = r"(?i)\b(?:are excluded|is excluded|not eligible|does not count)\b"
    excl = next((c for c in children if re.search(exclusion, c.original_text)
                 and c.metadata.document_type == "sla"), None) or \
        next((c for c in children if re.search(exclusion, c.original_text)), None)
    if excl:
        sentence = _around(excl.original_text, exclusion)
        picks.append(Inspection("Exclusion", f"Keeps the exclusion with its rule: {sentence}", excl,
                                by_id[excl.parent_id]))

    table = next((c for c in children if re.search(r"(?m)^P[1-4]\s+-\s+.*\d", c.original_text)), None)
    if table:
        row = next(ln for ln in table.original_text.split("\n") if re.match(r"^P[1-4]\s+-", ln))
        header = "the table header line" if table.table_header or "Priority" in table.original_text else "its rows"
        picks.append(Inspection("Table-derived fact", f"Row '{row.strip()}' stays on one line with {header}.",
                                table, by_id[table.parent_id]))

    # Preferred: a child on the later page of a parent that spans pages (SLA 4.2 in the pack). It shows
    # both the cross-page parent and that the child keeps its own, narrower page range.
    def later_page(c: ChildRecord) -> bool:
        p = by_id[c.parent_id]
        return c.page == c.page_end and p.page < p.page_end and c.page > p.page

    cross = next((c for c in children if c.metadata.document_type == "sla" and later_page(c)), None) \
        or next((c for c in children if later_page(c)), None)
    if cross:
        p = by_id[cross.parent_id]
        why = (f"Parent {p.section} spans pages {p.page}–{p.page_end}; this child is on page {cross.page} only "
               f"and keeps its own page range instead of inheriting {p.page}–{p.page_end}.")
    else:
        cross = next((c for c in children if c.page != c.page_end), None)
        why = f"The child itself runs from page {cross.page} to page {cross.page_end}." if cross else ""
    if cross:
        picks.append(Inspection("Cross-page relationship", why, cross, by_id[cross.parent_id]))
    return picks
