"""Pydantic models shared by every stage. Records saved to disk are built from these."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


# --------------------------------------------------------------------------- parsing
class ParsedDocument(BaseModel):
    """Text of one PDF, page by page. Pages are joined with PAGE_JOINER for offsets."""

    source_path: str                 # relative to the data folder, e.g. service_agreements/x.pdf
    group_id: str
    document_type: str
    sha256: str
    parser: str                      # pypdf | llamaparse
    pages: list[str]

    @property
    def text(self) -> str:
        return PAGE_JOINER.join(self.pages)

    @property
    def source_file(self) -> str:
        return self.source_path.rsplit("/", 1)[-1]


PAGE_JOINER = "\n\n"


# --------------------------------------------------------------------------- trust gate
class Verdict(StrEnum):
    ACCEPTED = "accepted"
    QUARANTINED = "quarantined"
    NEEDS_REVIEW = "needs_review"


class TrustSignal(BaseModel):
    """One piece of evidence the gate looked at. effect says how it moved the verdict."""

    kind: str          # status_label | self_declared | draft_version | instruction_pattern | lookalike | missing_status
    effect: str        # decisive_reject | strong_reject | review | supports_accept | lowered (quoted context)
    page: int
    quote: str
    note: str = ""


class TrustAssessment(BaseModel):
    source_path: str
    sha256: str
    document_type: str
    verdict: Verdict
    approval_status: str | None
    reasons: list[str]
    signals: list[TrustSignal] = Field(default_factory=list)
    # Phrases a plain blocklist would match. Shown next to the verdict to explain why a
    # phrase list alone is not a trust decision; never used to decide.
    naive_blocklist_hits: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- metadata
class SourceMetadata(BaseModel):
    """Applicability labels printed on the document. Missing values stay None with a review note."""

    model_config = ConfigDict(extra="forbid")

    document_type: str | None = Field(None, description="Document type label")
    document_version: str | None = Field(None, description="Version label of the document edition, e.g. 2026.3")
    effective_year: int | None = Field(None, description="Effective year label")
    region: str | None = Field(None, description="Region label; Global only when printed")
    plan: str | None = Field(None, description="Plan label; All plans only when printed")
    product: str | None = Field(None, description="Product label")
    product_version: str | None = Field(None, description="Product version label, e.g. v2.1 (not the document version)")
    error_code: str | None = Field(None, description="Error code the guide covers, e.g. E03")
    approval_status: str | None = Field(None, description="Status label")
    owner: str | None = Field(None, description="Owner label")
    review_notes: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- records
class ChildEnrichment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    summary: str
    keywords: list[str]
    questions: list[str]
    mode: str = "extractive"          # extractive | llm


class Segment(BaseModel):
    """A contiguous stretch of the document text that belongs to a parent."""

    start: int
    end: int
    page: int
    page_end: int


class ParentRecord(BaseModel):
    parent_id: str
    document_id: str
    source_path: str
    source_file: str
    parser_used: str
    section: str                      # "4.2 Service-Credit Conditions" or "Document" for memos
    section_number: str | None
    page: int
    page_end: int
    segments: list[Segment]
    original_text: str
    search_text: str
    child_ids: list[str] = Field(default_factory=list)
    metadata: SourceMetadata


class ChildRecord(BaseModel):
    chunk_id: str
    parent_id: str
    document_id: str
    source_path: str
    source_file: str
    parser_used: str
    section: str
    page: int
    page_end: int
    start: int                        # character offsets into the joined document text
    end: int
    original_text: str
    search_text: str
    token_count: int
    chunk_method: str
    table_header: str | None = None   # set when a split table part repeats its header line in search_text
    metadata: SourceMetadata
    enrichment: ChildEnrichment


class QualityCheck(BaseModel):
    name: str
    ok: bool
    detail: str
    failures: list[str] = Field(default_factory=list)
