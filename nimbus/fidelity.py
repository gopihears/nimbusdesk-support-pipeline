"""L3 source fidelity: compare parsed pages with reference_originals.json (plan §6.4).

The reference file is for checking parser output only; it is never an ingestion input.
"""

from __future__ import annotations

import difflib
import json
import re
from collections import Counter
from pathlib import Path

from pydantic import BaseModel

from .cleaning import protected_tokens
from .layout import normalise_line, repeated_header_lines
from .models import ParsedDocument

REFERENCE_FILE = "reference_originals.json"


class PageFidelity(BaseModel):
    source_path: str
    page: int
    similarity: float
    missing_tokens: list[str]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("“", '"').replace("”", '"').replace("’", "'")).strip()


def load_reference(root: Path) -> dict[str, list[str]]:
    path = root / REFERENCE_FILE
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {d["source_file"]: [p["original_text"] for p in sorted(d["pages"], key=lambda p: p["page"])]
            for d in data.get("documents", [])}


def _body_pages(pages: list[str]) -> list[str]:
    """Pages without lines repeated at the top of several pages (running headers differ by design:
    the reference repeats the title, the PDF prints a brand line and labels)."""
    headers = repeated_header_lines(pages)
    return ["\n".join(x for x in page.split("\n") if normalise_line(x) not in headers) for page in pages]


def compare(parsed: dict[str, ParsedDocument], reference: dict[str, list[str]]) -> list[PageFidelity]:
    out = []
    for path, doc in sorted(parsed.items()):
        ref_pages = reference.get(path)
        if not ref_pages:
            continue
        pairs = zip(_body_pages(doc.pages), _body_pages(ref_pages), strict=False)
        for number, (got, want) in enumerate(pairs, start=1):
            got_n, want_n = _norm(got), _norm(want)
            similarity = difflib.SequenceMatcher(None, got_n, want_n, autojunk=False).ratio()
            have = Counter(protected_tokens(got_n))
            need = Counter(protected_tokens(want_n))
            missing = sorted((need - have).elements())
            out.append(PageFidelity(source_path=path, page=number, similarity=round(similarity, 4),
                                    missing_tokens=missing))
    return out
