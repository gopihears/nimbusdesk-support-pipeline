"""Page geometry for one parsed document: page offsets, repeated header lines, page ranges.

Every page of the pack starts with the same few lines (brand line, corpus notice with the
page number, label lines). They are layout, not content: they are removed from search_text,
and they never count when working out which pages a parent or child really covers.
"""

from __future__ import annotations

import bisect
import re
from collections import Counter
from dataclasses import dataclass, field

from .models import PAGE_JOINER

HEADER_WINDOW = 8          # header lines sit in the first lines of a page
_TRAILING_PAGE_NO = re.compile(r"\s+\d{1,3}$")
_SPACES = re.compile(r"\s+")


def normalise_line(line: str) -> str:
    """Compare lines ignoring spacing and a trailing page number ('... commitments 3')."""
    return _TRAILING_PAGE_NO.sub("", _SPACES.sub(" ", line.strip()))


def repeated_header_lines(pages: list[str]) -> set[str]:
    """Lines found near the top of two or more pages. One-page documents have none."""
    if len(pages) < 2:
        return set()
    seen: Counter[str] = Counter()
    for page in pages:
        top = [normalise_line(x) for x in page.splitlines() if x.strip()][:HEADER_WINDOW]
        seen.update(set(top))
    return {line for line, count in seen.items() if count >= 2 and line}


@dataclass
class Line:
    start: int
    end: int          # exclusive, without the newline
    text: str
    page: int
    is_header: bool


@dataclass
class PageLayout:
    pages: list[str]
    headers: set[str] = field(default_factory=set)
    page_starts: list[int] = field(default_factory=list)
    lines: list[Line] = field(default_factory=list)

    @classmethod
    def build(cls, pages: list[str]) -> PageLayout:
        layout = cls(pages=pages, headers=repeated_header_lines(pages))
        offset = 0
        for number, page in enumerate(pages, start=1):
            layout.page_starts.append(offset)
            pos = offset
            for index, raw in enumerate(page.split("\n")):
                norm = normalise_line(raw)
                header = index < HEADER_WINDOW + 4 and norm in layout.headers
                layout.lines.append(Line(pos, pos + len(raw), raw, number, header))
                pos += len(raw) + 1
            offset += len(page) + len(PAGE_JOINER)
        return layout

    @property
    def text(self) -> str:
        return PAGE_JOINER.join(self.pages)

    def page_of(self, offset: int) -> int:
        return max(1, bisect.bisect_right(self.page_starts, offset))

    def content_lines(self, start: int, end: int) -> list[Line]:
        """Non-header, non-blank lines that overlap [start, end)."""
        return [ln for ln in self.lines
                if ln.end > start and ln.start < end and not ln.is_header and ln.text.strip()]

    def page_range(self, start: int, end: int) -> tuple[int, int]:
        """Pages covered by real content in [start, end); header lines do not count."""
        content = self.content_lines(start, end)
        if not content:
            page = self.page_of(start)
            return page, page
        return content[0].page, content[-1].page

    def page_content_start(self, page: int) -> int:
        """Offset of the first non-header line on a page."""
        for ln in self.lines:
            if ln.page == page and not ln.is_header and ln.text.strip():
                return ln.start
        return self.page_starts[page - 1]

    def strip_headers(self, start: int, end: int) -> str:
        """Text of [start, end) with header lines removed (used for search_text and checks)."""
        kept = []
        for ln in self.lines:
            if ln.end <= start or ln.start >= end or ln.is_header:
                continue
            kept.append(self.text[max(ln.start, start):min(ln.end, end)])
        return "\n".join(kept)
