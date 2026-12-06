"""Stages 6-7: parents and children with exact page ranges (decision D8).

Parents
* Section groups: one parent per numbered section ("4.2 Service-Credit Conditions"). A section
  that runs onto the next page keeps going until the next heading, so SLA §4.2 spans pages 1-2.
* A section can also resume later under "3.1 ... - continued" (the support guides do this after
  §3.2). That stretch, including a lead-in line such as "This page continues section 3.1", is
  added to the original §3.1 parent as a second segment.
* Memo groups: one parent for the whole document, never truncated. The 512-token figure in the
  manifest applies to the LlamaIndex splitter, not to these parents.
* Text before the first heading (title) becomes a "Title" parent if it has any content.

Children
* Semantic chunks of each segment (see chunking.py), at most 128 model tokens.
* Page range comes from the child's own characters, never from its parent.

IDs are stable: document id = sha1(source_path)[:10]; parent = <doc>-s<NN>; child = <parent>-c<NN>.
The same inputs and settings therefore give the same IDs, so re-running upserts the same vectors.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from .chunking import is_section_heading, semantic_chunks
from .cleaning import clean_for_search
from .discovery import ManifestGroup
from .embedding import Embedder
from .enrichment import extractive
from .layout import PageLayout
from .models import ChildRecord, ParentRecord, ParsedDocument, Segment, SourceMetadata

DEFAULT_HEADING = r"^\s*(?:#{1,6}\s+)?(\d+(?:\.\d+)+)\s+(.+)$"
MIN_CHILD_TOKENS = 48
CONTINUED = re.compile(r"(?i)[-–—(]\s*continued\)?\s*$")


@dataclass
class Heading:
    start: int
    number: str
    title: str

    @property
    def label(self) -> str:
        return f"{self.number} {self.title}"


@dataclass
class _Draft:
    section: str
    number: str | None
    spans: list[tuple[int, int]] = field(default_factory=list)


def document_id(source_path: str) -> str:
    return hashlib.sha1(source_path.encode("utf-8"), usedforsecurity=False).hexdigest()[:10]


def find_headings(layout: PageLayout, pattern: re.Pattern[str]) -> list[Heading]:
    found = []
    for line in layout.lines:
        if line.is_header:
            continue
        parsed = is_section_heading(line.text, pattern)
        if parsed:
            found.append(Heading(line.start, parsed[0], parsed[1]))
    return found


def _section_drafts(layout: PageLayout, headings: list[Heading]) -> list[_Draft]:
    text = layout.text
    drafts: list[_Draft] = []
    first = headings[0].start if headings else len(text)
    if layout.content_lines(0, first):
        drafts.append(_Draft("Title", None, [(0, first)]))
    by_number: dict[str, _Draft] = {}
    for k, head in enumerate(headings):
        end = headings[k + 1].start if k + 1 < len(headings) else len(text)
        start = head.start
        target = by_number.get(head.number) if CONTINUED.search(head.title) else None
        if target is not None:
            # Pull in a lead-in such as "This page continues section 3.1" printed just above.
            page = layout.page_of(head.start)
            lead = layout.page_content_start(page)
            prev = drafts[-1]
            if (lead < head.start and prev.spans[-1][1] == head.start and prev.spans[-1][0] < lead
                    and re.search(rf"(?i)continues section {re.escape(head.number)}\b", text[lead:head.start])):
                prev.spans[-1] = (prev.spans[-1][0], lead)
                start = lead
            target.spans.append((start, end))
            continue
        draft = _Draft(head.label, head.number, [(start, end)])
        drafts.append(draft)
        by_number.setdefault(head.number, draft)
    return drafts


def build_records(doc: ParsedDocument, group: ManifestGroup, metadata: SourceMetadata, embedder: Embedder,
                  layout: PageLayout | None = None) -> tuple[list[ParentRecord], list[ChildRecord]]:
    layout = layout or PageLayout.build(doc.pages)
    text = layout.text
    rules = group.parsing.get("deterministic_rules", {})
    pattern = re.compile(rules.get("section_heading_regex") or DEFAULT_HEADING)
    max_tokens = int(group.chunking.get("llamaindex_child_tokens", 128))
    threshold = float(group.chunking.get("semantic_similarity_threshold", 0.5))
    min_tokens = MIN_CHILD_TOKENS
    headings = find_headings(layout, pattern)

    if group.parent_unit == "document":
        drafts = [_Draft("Whole document", None, [(0, len(text))])]
    else:
        drafts = _section_drafts(layout, headings)

    doc_id = document_id(doc.source_path)
    parents: list[ParentRecord] = []
    children: list[ChildRecord] = []
    for p_index, draft in enumerate(d for d in drafts if any(layout.content_lines(s, e) for s, e in d.spans)):
        parent_id = f"{doc_id}-s{p_index + 1:02d}"
        segments, originals, searches = [], [], []
        for s, e in draft.spans:
            lines = layout.content_lines(s, e)
            if not lines:
                continue
            seg_start, seg_end = s, lines[-1].end      # trim trailing blank space and joiners
            page, page_end = layout.page_range(seg_start, seg_end)
            segments.append(Segment(start=seg_start, end=seg_end, page=page, page_end=page_end))
            originals.append(text[seg_start:seg_end])
            searches.append(clean_for_search(layout.strip_headers(seg_start, seg_end)).text)
        child_ids: list[str] = []
        for seg in segments:
            for chunk in semantic_chunks(layout, seg.start, seg.end, embedder, pattern, max_tokens, threshold,
                                         min_tokens):
                chunk_id = f"{parent_id}-c{len(child_ids) + 1:02d}"
                page, page_end = layout.page_range(chunk.start, chunk.end)
                section = draft.section
                if group.parent_unit == "document":
                    before = [h for h in headings if h.start <= chunk.start]
                    section = before[-1].label if before else "Title"
                children.append(ChildRecord(
                    chunk_id=chunk_id, parent_id=parent_id, document_id=doc_id, source_path=doc.source_path,
                    source_file=doc.source_file, parser_used=doc.parser, section=section, page=page,
                    page_end=page_end, start=chunk.start, end=chunk.end, original_text=text[chunk.start:chunk.end],
                    search_text=chunk.search_text, token_count=chunk.token_count, chunk_method="semantic",
                    table_header=chunk.table_header,
                    metadata=metadata, enrichment=extractive(section, chunk.search_text),
                ))
                child_ids.append(chunk_id)
        parents.append(ParentRecord(
            parent_id=parent_id, document_id=doc_id, source_path=doc.source_path, source_file=doc.source_file,
            parser_used=doc.parser, section=draft.section, section_number=draft.number,
            page=min(s.page for s in segments), page_end=max(s.page_end for s in segments), segments=segments,
            original_text="\n\n".join(originals), search_text="\n".join(searches), child_ids=child_ids,
            metadata=metadata,
        ))
    return parents, children
