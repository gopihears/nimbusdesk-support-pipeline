"""Remove anything that looks like a credential before text is logged or displayed.

Used by the logging filter (every log line) and by key checks (provider error messages).
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from collections import deque
from collections.abc import Iterable

REDACTED = "[REDACTED]"

# Known key shapes first, then a generic long-token rule as a safety net.
_PATTERNS = [
    # Word boundaries stop matches inside ordinary words ("nimbusde-sk-support...").
    re.compile(r"\bpcsk_[A-Za-z0-9_\-]{8,}"),            # Pinecone
    re.compile(r"\bllx-[A-Za-z0-9_\-]{8,}"),             # LlamaCloud
    re.compile(r"\bsk-or-v1-[A-Za-z0-9]{8,}"),           # OpenRouter
    re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{16,}"),   # OpenAI-style
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}"),
    re.compile(r"(?i)(api[-_ ]?key[\"'\s:=]+)[A-Za-z0-9._\-]{8,}"),
    # Generic: 32+ chars with letters and at least four digits (catches unknown key formats).
    # The digit minimum keeps readable names such as "nimbusdesk-support-knowledge-384" visible.
    re.compile(r"\b(?=[A-Za-z0-9_\-]*[A-Za-z])(?=(?:[A-Za-z_\-]*\d){4})[A-Za-z0-9_\-]{32,}\b"),
]


# Provider key formats only (no generic pattern): used to scan saved files, where long document-derived
# names such as "incident-triage-and-customer-updates-2026" are expected and are not secrets.
_PROVIDER_PATTERNS = _PATTERNS[:4]


def provider_keys_in(text: str, extra_values: Iterable[str] = ()) -> list[str]:
    """Where a saved file contains one of this session's keys or a provider-format key (masked)."""
    found = [mask(v) for v in extra_values if v and len(v) >= 6 and v in text]
    found += [mask(m.group(0)) for pattern in _PROVIDER_PATTERNS for m in pattern.finditer(text)]
    return found


def redact(text: str, extra_values: Iterable[str] = ()) -> str:
    """Return text with credential-like substrings replaced by [REDACTED]."""
    if not text:
        return text
    out = str(text)
    for value in extra_values:
        if value and len(value) >= 6:
            out = out.replace(value, REDACTED)
    for pattern in _PATTERNS:
        if pattern.groups:
            out = pattern.sub(lambda m: m.group(1) + REDACTED, out)
        else:
            out = pattern.sub(REDACTED, out)
    return out


def mask(value: str | None) -> str:
    """Short display form of a secret, e.g. 'pcsk••••3f9a'. Never shows the middle."""
    if not value:
        return "not set"
    if len(value) <= 12:
        return "••••"
    return f"{value[:4]}••••{value[-4:]}"


class RedactingFilter(logging.Filter):
    """Logging filter that rewrites the message after %-formatting, so args are covered too."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001 - never let logging crash the app
            message = str(record.msg)
        record.msg = redact(message)
        record.args = ()
        if record.exc_text:
            record.exc_text = redact(record.exc_text)
        return True


class JsonFormatter(logging.Formatter):
    """One JSON object per line: easy to tail in Colab and to parse in the Run Monitor."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
            "level": record.levelname.lower(),
            "logger": record.name,
            "event": record.getMessage(),
        }
        for field in ("run_id", "session", "stage"):
            if hasattr(record, field):
                payload[field] = getattr(record, field)
        if record.exc_info:
            payload["error"] = redact(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


_INSTALLED = False
_RECENT: deque[str] = deque(maxlen=500)


class RingHandler(logging.Handler):
    """Keeps the last log lines in memory for the Run Monitor's log tail (already redacted)."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            _RECENT.append(self.format(record))
        except Exception:  # noqa: BLE001 - logging must never break the app
            self.handleError(record)


def recent_logs(limit: int = 200) -> list[dict]:
    return [json.loads(line) for line in list(_RECENT)[-limit:]]


def install_logging(level: int = logging.INFO) -> None:
    """Configure the 'nimbus' logger once per process with redaction and JSON lines."""
    global _INSTALLED
    if _INSTALLED:
        return
    logger = logging.getLogger("nimbus")
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(RedactingFilter())
    logger.addHandler(handler)
    ring = RingHandler()
    ring.setFormatter(JsonFormatter())
    ring.addFilter(RedactingFilter())
    logger.addHandler(ring)
    logger.setLevel(level)
    logger.propagate = False
    _INSTALLED = True
