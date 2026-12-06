"""Stage 3: turn a PDF into page texts.

PyPdfParser is local and free, and is the parser for every group in M1. LlamaParse
arrives in M3 behind the same parse() signature; its output will be cached by (sha256, tier).
"""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

from .discovery import DiscoveredPdf
from .models import ParsedDocument


def read_pdf_pages(path: Path) -> list[str]:
    """Text of each page in order. An image-only page gives an empty string, never a crash."""
    reader = PdfReader(str(path))
    return [(page.extract_text() or "").replace("\r\n", "\n") for page in reader.pages]


class PyPdfParser:
    name = "pypdf"

    def parse(self, root: Path, pdf: DiscoveredPdf) -> ParsedDocument:
        pages = read_pdf_pages(root / pdf.source_path)
        return ParsedDocument(source_path=pdf.source_path, group_id=pdf.group_id,
                              document_type=pdf.document_type, sha256=pdf.sha256,
                              parser=self.name, pages=pages)
