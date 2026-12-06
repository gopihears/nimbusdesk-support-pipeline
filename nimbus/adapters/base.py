"""Shared pieces for cloud calls: a content-keyed cache, a usage meter and a polite throttle.

Cache: results are stored under the session workspace keyed by what determines them (PDF SHA-256 and
tier for parsing; chunk id, text hash and model for enrichment), so a rerun never spends credits or
free-tier requests twice. Entries hold document-derived text only, never keys.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path


class CloudError(RuntimeError):
    """A provider call failed. The message is already redacted by the caller."""


class RateLimited(CloudError):
    """HTTP 429 or a provider quota message. retry_after in seconds when the provider gave one."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class JsonCache:
    """One JSON file per entry: <root>/<kind>/<key>.json. Safe to delete at any time."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _path(self, kind: str, key: str) -> Path:
        return self.root / kind / f"{sha(key)[:32]}.json"

    def get(self, kind: str, key: str):
        path = self._path(kind, key)
        if not path.is_file():
            return None
        try:
            entry = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError):
            return None
        return entry.get("value") if entry.get("key") == key else None

    def put(self, kind: str, key: str, value) -> None:
        path = self._path(kind, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"key": key, "value": value}, ensure_ascii=False), encoding="utf-8")


@dataclass
class CallRecord:
    service: str          # llamaparse | llamaextract | llm
    ok: bool
    seconds: float
    items: int = 0        # pages parsed, documents extracted, children enriched
    credits: float | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cached: bool = False
    note: str = ""


@dataclass
class UsageMeter:
    """What this session has spent with each provider (shown as the cost meter)."""

    calls: list[CallRecord] = field(default_factory=list)
    rate_limit_waits: int = 0
    fallbacks: int = 0

    def add(self, record: CallRecord) -> None:
        self.calls.append(record)

    def summary(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for c in self.calls:
            s = out.setdefault(c.service, {"calls": 0, "cached": 0, "failed": 0, "items": 0, "credits": 0.0,
                                           "tokens_in": 0, "tokens_out": 0, "seconds": 0.0})
            s["cached" if c.cached else "calls"] += 1
            s["failed"] += 0 if c.ok else 1
            s["items"] += c.items
            s["credits"] += c.credits or 0.0
            s["tokens_in"] += c.tokens_in
            s["tokens_out"] += c.tokens_out
            s["seconds"] += c.seconds
        for s in out.values():
            s["credits"] = round(s["credits"], 2)
            s["seconds"] = round(s["seconds"], 1)
        return out


@dataclass
class Throttle:
    """Keeps at least min_interval seconds between calls and retries rate-limited calls with
    exponential backoff (plus jitter), honouring Retry-After when the provider sends it."""

    min_interval: float = 3.2          # about 18 requests a minute: under OpenRouter's free-tier limit
    max_retries: int = 4
    base_delay: float = 5.0
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    _last: float = field(default=-1e9, repr=False)

    def wait_turn(self) -> None:
        gap = self.clock() - self._last
        if gap < self.min_interval:
            self.sleep(self.min_interval - gap)
        self._last = self.clock()

    def call(self, fn: Callable[[], object], meter: UsageMeter | None = None):
        attempt = 0
        while True:
            self.wait_turn()
            try:
                return fn()
            except RateLimited as exc:
                attempt += 1
                if meter is not None:
                    meter.rate_limit_waits += 1
                if attempt > self.max_retries:
                    raise
                delay = exc.retry_after if exc.retry_after else self.base_delay * 2 ** (attempt - 1)
                self.sleep(min(120.0, delay + random.uniform(0, 0.5)))  # noqa: S311 - jitter, not crypto
