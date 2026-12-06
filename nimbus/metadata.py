"""Stage 8 (deterministic part): read applicability labels printed on the document.

Rules (decision D9):
* Only printed labels count. Nothing is guessed from the file name or folder.
* "Version 2026.3" is the document edition; "Product version: v2.1" is the product release.
  They are separate fields.
* "Global" and "All plans" are kept only when printed.
* A missing label stays None and gets a review note.
"""

from __future__ import annotations

import re

from .models import SourceMetadata

_VERSION = re.compile(r"(?im)^[ \t]*Version\s+([0-9]+(?:\.[A-Za-z0-9]+)*)\b")
_YEAR = re.compile(r"(?i)\bEffective year\s+(\d{4})\b")
_ERROR = re.compile(r"(?m)^\s*\d+(?:\.\d+)+\s+Error\s+([A-Z]{1,6}-?\d{2,4})\b")

EXPECTED_FIELDS = ("document_type", "document_version", "effective_year", "region", "plan", "approval_status")
GUIDE_FIELDS = ("product", "product_version", "error_code")


def explicit_label(text: str, label: str) -> str | None:
    """Value of 'Label: value' at line start or after a '|' separator."""
    match = re.search(rf"(?im)(?:^|\|)[ \t]*{re.escape(label)}[ \t]*:[ \t]*([^|\r\n]+)", text)
    return match.group(1).strip() if match else None


def extract_metadata(text: str, manifest_document_type: str) -> SourceMetadata:
    version = _VERSION.search(text)
    year = _YEAR.search(text)
    error = _ERROR.search(text)
    meta = SourceMetadata(
        document_type=explicit_label(text, "Document type"),
        document_version=version.group(1) if version else None,
        effective_year=int(year.group(1)) if year else None,
        region=explicit_label(text, "Region"),
        plan=explicit_label(text, "Plan"),
        product=explicit_label(text, "Product"),
        product_version=explicit_label(text, "Product version") or explicit_label(text, "Firmware version"),
        error_code=error.group(1) if error else None,
        approval_status=explicit_label(text, "Status"),
        owner=explicit_label(text, "Owner"),
    )
    notes: list[str] = []
    wanted = EXPECTED_FIELDS + (GUIDE_FIELDS if manifest_document_type == "support_guide" else ())
    for name in wanted:
        if getattr(meta, name) is None:
            notes.append(f"Missing printed label: {name}")
    if meta.document_type and meta.document_type != manifest_document_type:
        notes.append(f"Printed document type '{meta.document_type}' differs from the manifest group "
                     f"('{manifest_document_type}'); kept as printed, needs review.")
    if meta.document_type is None:
        notes.append("Document type taken from the manifest group because no label is printed.")
        meta.document_type = manifest_document_type
    meta.review_notes = notes
    return meta
