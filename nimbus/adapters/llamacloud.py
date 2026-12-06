"""LlamaParse and LlamaExtract behind two small protocols (stages 3 and 8).

* Only documents the trust gate accepted are ever sent (callers pass accepted paths only).
* Results are cached by (PDF SHA-256, tier) or (PDF SHA-256, schema hash), so reruns are free.
* The SDK client is created per call from a key the app passes in; nothing here stores it.
* Provider error text is redacted with the key before it leaves this module.

The real implementations use the llama-cloud SDK (>= 2.x):
  parsing.parse(tier, version, upload_file, agentic_options, expand=["text", "markdown"])
  files.create(file, purpose="extract") then extract.run(file_input=<file id>, configuration={...})
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ..models import SourceMetadata
from .base import CallRecord, CloudError, JsonCache, RateLimited, UsageMeter, sha

EXTRACT_TIER = "cost_effective"          # 5 credits per page (SDK docs); labels are short and printed
EXTRACT_CREDITS_PER_PAGE = 5


@dataclass
class ParseResult:
    pages: list[str]          # plain text per page (used for records when LlamaParse is chosen)
    markdown: list[str]       # markdown per page (shown in the Parser Lab)
    credits: float | None = None


class CloudParser(Protocol):
    name: str

    def parse(self, path: Path, tier: str, instructions: list[str]) -> ParseResult: ...


class CloudExtractor(Protocol):
    name: str

    def extract(self, path: Path, schema: dict) -> tuple[dict, float | None]: ...


# ----------------------------------------------------------------------------- errors
def _wrap(exc: Exception, key: str) -> CloudError:
    from app_support.redaction import redact  # local import: nimbus stays importable without the app

    status = getattr(exc, "status_code", None)
    message = redact(f"{type(exc).__name__}: {exc}", [key])[:300]
    if status == 429:
        retry = None
        response = getattr(exc, "response", None)
        if response is not None:
            try:
                retry = float(response.headers.get("retry-after", ""))
            except (TypeError, ValueError):
                retry = None
        return RateLimited(message, retry)
    return CloudError(message)


# ----------------------------------------------------------------------------- real clients
class LlamaParseClient:
    name = "llamaparse"

    def __init__(self, api_key: str, base_url: str | None = None, timeout: float = 600.0) -> None:
        self._key, self._base_url, self._timeout = api_key, base_url, timeout

    def _client(self):
        from llama_cloud import LlamaCloud

        kwargs: dict[str, Any] = {"api_key": self._key, "max_retries": 2}
        if self._base_url:
            kwargs["base_url"] = self._base_url
        return LlamaCloud(**kwargs)

    def parse(self, path: Path, tier: str, instructions: list[str]) -> ParseResult:
        client = self._client()
        try:
            options = {}
            if tier.startswith("agentic") and instructions:
                options["agentic_options"] = {"custom_prompt": "\n".join(instructions)}
            with open(path, "rb") as handle:
                result = client.parsing.parse(tier=tier or "cost_effective", version="latest", upload_file=handle,
                                              expand=["text", "markdown"], timeout=self._timeout, **options)
        except Exception as exc:  # SDK raises its own hierarchy; normalise and redact
            raise _wrap(exc, self._key) from None
        finally:
            client.close()
        if result.job.status != "COMPLETED":
            raise CloudError(f"LlamaParse job {result.job.status}: {result.job.error_message or 'no detail'}")
        pages = sorted(result.text.pages, key=lambda p: p.page_number) if result.text else []
        md_pages = [p for p in (result.markdown.pages if result.markdown else []) if getattr(p, "success", False)]
        markdown = [p.markdown for p in sorted(md_pages, key=lambda p: p.page_number)]
        credits = result.job.usage.credits if result.job.usage else None
        return ParseResult([p.text for p in pages], markdown, credits)


class LlamaExtractClient:
    name = "llamaextract"

    def __init__(self, api_key: str, base_url: str | None = None, timeout: float = 600.0) -> None:
        self._key, self._base_url, self._timeout = api_key, base_url, timeout

    def extract(self, path: Path, schema: dict) -> tuple[dict, float | None]:
        from llama_cloud import LlamaCloud

        kwargs: dict[str, Any] = {"api_key": self._key, "max_retries": 2}
        if self._base_url:
            kwargs["base_url"] = self._base_url
        client = LlamaCloud(**kwargs)
        try:
            with open(path, "rb") as handle:
                uploaded = client.files.create(file=handle, purpose="extract")
            config: Any = {"data_schema": schema, "tier": EXTRACT_TIER, "version": "latest", "cite_sources": True}
            job = client.extract.run(file_input=uploaded.id, polling_timeout=self._timeout, configuration=config)
        except Exception as exc:
            raise _wrap(exc, self._key) from None
        finally:
            client.close()
        if str(job.status).upper() not in ("COMPLETED", "SUCCESS"):
            raise CloudError(f"LlamaExtract job {job.status}: {job.error_message or 'no detail'}")
        result = job.extract_result
        if isinstance(result, list):            # per_page/per_table_row: take the first object
            result = result[0] if result else {}
        credits = job.usage.credits if job.usage else None
        return dict(result or {}), credits


# ----------------------------------------------------------------------------- fakes for tests
class FakeParser:
    """Returns given pages, or echoes the pypdf text with ' | ' table separators like the reference."""

    name = "llamaparse"

    def __init__(self, pages: dict[str, list[str]] | None = None, fail: Exception | None = None) -> None:
        self.pages, self.fail = pages or {}, fail
        self.calls: list[tuple[str, str]] = []

    def parse(self, path: Path, tier: str, instructions: list[str]) -> ParseResult:
        self.calls.append((path.name, tier))
        if self.fail:
            raise self.fail
        if path.name in self.pages:
            pages = self.pages[path.name]
        else:
            from ..parsing import read_pdf_pages

            pages = read_pdf_pages(path)
        return ParseResult(pages, [f"# page {i + 1}\n{p}" for i, p in enumerate(pages)], credits=len(pages) * 3.0)


class FakeExtractor:
    name = "llamaextract"

    def __init__(self, values: dict[str, dict] | None = None) -> None:
        self.values = values or {}
        self.calls: list[str] = []

    def extract(self, path: Path, schema: dict) -> tuple[dict, float | None]:
        self.calls.append(path.name)
        if path.name in self.values:
            return self.values[path.name], 5.0
        from ..metadata import extract_metadata
        from ..parsing import read_pdf_pages

        meta = extract_metadata("\n\n".join(read_pdf_pages(path)), "unknown")
        return meta.model_dump(exclude={"review_notes"}), 5.0


# ----------------------------------------------------------------------------- orchestration
def metadata_schema() -> dict:
    """JSON schema sent to LlamaExtract: the same fields and descriptions as SourceMetadata."""
    props = {}
    for name, info in SourceMetadata.model_fields.items():
        if name == "review_notes":
            continue
        kind = "integer" if name == "effective_year" else "string"
        props[name] = {"type": [kind, "null"], "description": (info.description or name)
                       + ". Only when printed on the document; otherwise null."}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def to_metadata(raw: dict) -> SourceMetadata:
    """Validate an extraction result against the shared schema; unknown keys are dropped and noted."""
    known = {k: v for k, v in raw.items() if k in SourceMetadata.model_fields and k != "review_notes"}
    notes = [f"LlamaExtract returned an unknown field '{k}'; ignored." for k in raw if k not in known]
    year = known.get("effective_year")
    if isinstance(year, str):
        known["effective_year"] = int(year) if year.strip().isdigit() else None
    for k, v in list(known.items()):
        if isinstance(v, str) and not v.strip():
            known[k] = None
    meta = SourceMetadata(**known)
    meta.review_notes = notes
    return meta


def parse_many(paths: list[tuple[str, Path, str]], tier_of: dict[str, str], instructions: dict[str, list[str]],
               parser: CloudParser, cache: JsonCache, meter: UsageMeter, progress=None) -> dict[str, ParseResult]:
    """paths: (source_path, absolute path, sha256) of ACCEPTED documents only."""
    out: dict[str, ParseResult] = {}
    for i, (source_path, path, digest) in enumerate(paths):
        if progress:
            progress(f"LlamaParse: {source_path}", i / max(1, len(paths)))
        tier = tier_of.get(source_path) or "cost_effective"
        key = f"{digest}|{tier}|{sha(json.dumps(instructions.get(source_path, [])))}"
        hit = cache.get("llamaparse", key)
        if hit:
            out[source_path] = ParseResult(**hit)
            meter.add(CallRecord("llamaparse", True, 0.0, len(hit["pages"]), cached=True))
            continue
        started = time.perf_counter()
        try:
            result = parser.parse(path, tier, instructions.get(source_path, []))
        except CloudError as exc:
            meter.add(CallRecord("llamaparse", False, time.perf_counter() - started, note=str(exc)))
            raise
        meter.add(CallRecord("llamaparse", True, time.perf_counter() - started, len(result.pages), result.credits))
        cache.put("llamaparse", key, {"pages": result.pages, "markdown": result.markdown, "credits": result.credits})
        out[source_path] = result
    return out


def extract_many(paths: list[tuple[str, Path, str]], extractor: CloudExtractor, cache: JsonCache, meter: UsageMeter,
                 progress=None) -> dict[str, SourceMetadata]:
    schema = metadata_schema()
    schema_key = sha(json.dumps(schema, sort_keys=True))
    out: dict[str, SourceMetadata] = {}
    for i, (source_path, path, digest) in enumerate(paths):
        if progress:
            progress(f"LlamaExtract: {source_path}", i / max(1, len(paths)))
        key = f"{digest}|{schema_key}|{EXTRACT_TIER}"
        raw = cache.get("llamaextract", key)
        if raw is not None:
            meter.add(CallRecord("llamaextract", True, 0.0, 1, cached=True))
        else:
            started = time.perf_counter()
            try:
                raw, credits = extractor.extract(path, schema)
            except CloudError as exc:
                meter.add(CallRecord("llamaextract", False, time.perf_counter() - started, note=str(exc)))
                raise
            meter.add(CallRecord("llamaextract", True, time.perf_counter() - started, 1, credits))
            cache.put("llamaextract", key, raw)
        out[source_path] = to_metadata(raw)
    return out
