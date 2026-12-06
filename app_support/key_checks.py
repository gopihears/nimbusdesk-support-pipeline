"""Read-only calls that tell the user whether a key works, without spending credits.

Each check accepts an optional httpx.Client so tests can use httpx.MockTransport.
Results never contain the key: provider messages pass through redact() with the key
itself added to the redaction list.
"""

from __future__ import annotations

import httpx
from pydantic import BaseModel

from nimbus import config

from .redaction import redact

TIMEOUT = httpx.Timeout(10.0, connect=5.0)


class KeyCheck(BaseModel):
    ok: bool
    status: str          # valid | invalid | unreachable | error
    detail: str


def _client(client: httpx.Client | None) -> httpx.Client:
    return client or httpx.Client(timeout=TIMEOUT, follow_redirects=False)


def _classify(resp: httpx.Response, key: str, ok_detail: str) -> KeyCheck:
    if resp.status_code < 300:
        return KeyCheck(ok=True, status="valid", detail=ok_detail)
    if resp.status_code in (401, 403):
        return KeyCheck(ok=False, status="invalid", detail=f"Rejected by the provider (HTTP {resp.status_code}).")
    text = redact(resp.text[:200], [key])
    return KeyCheck(ok=False, status="error", detail=f"HTTP {resp.status_code}: {text}")


def _get(url: str, headers: dict[str, str], key: str, ok_detail, client: httpx.Client | None) -> KeyCheck:
    own = client is None
    http = _client(client)
    try:
        resp = http.get(url, headers=headers)
        detail = ok_detail(resp) if callable(ok_detail) else ok_detail
        return _classify(resp, key, detail if resp.status_code < 300 else "")
    except httpx.HTTPError as exc:
        return KeyCheck(ok=False, status="unreachable",
                        detail=f"Could not reach the provider: {redact(type(exc).__name__ + ': ' + str(exc), [key])}")
    finally:
        if own:
            http.close()


def check_pinecone(key: str, client: httpx.Client | None = None) -> KeyCheck:
    def detail(resp: httpx.Response) -> str:
        try:
            names = [i.get("name") for i in resp.json().get("indexes", [])]
        except ValueError:
            return "Connected."
        has = config.PINECONE_INDEX_NAME in names
        return (f"Connected · {len(names)} index(es) · "
                + ("project index found" if has else "project index will be created at stage 14"))

    return _get(f"{config.PINECONE_API_URL}/indexes",
                {"Api-Key": key, "X-Pinecone-API-Version": config.PINECONE_API_VERSION}, key, detail, client)


def check_llama_cloud(key: str, client: httpx.Client | None = None) -> KeyCheck:
    return _get(f"{config.LLAMA_CLOUD_API_URL}/api/v1/projects",
                {"Authorization": f"Bearer {key}"}, key, "Connected to LlamaCloud.", client)


def check_llm(key: str, base_url: str = config.DEFAULT_LLM_BASE_URL, client: httpx.Client | None = None) -> KeyCheck:
    """OpenRouter exposes GET /key for a free key check; other OpenAI-compatible APIs use /models."""
    base = base_url.rstrip("/")
    if not base.startswith("https://"):
        return KeyCheck(ok=False, status="error", detail="The base URL must start with https://")
    url = f"{base}/key" if "openrouter.ai" in base else f"{base}/models"

    def detail(resp: httpx.Response) -> str:
        try:
            data = resp.json().get("data", {})
        except ValueError:
            return "Connected."
        if isinstance(data, dict) and "is_free_tier" in data:
            return "Connected · free tier" if data.get("is_free_tier") else "Connected · paid credits"
        return "Connected."

    return _get(url, {"Authorization": f"Bearer {key}"}, key, detail, client)


def run_check(name: str, key: str, llm_base_url: str = config.DEFAULT_LLM_BASE_URL,
              client: httpx.Client | None = None) -> KeyCheck:
    if name == "pinecone":
        return check_pinecone(key, client)
    if name == "llama_cloud":
        return check_llama_cloud(key, client)
    if name == "llm":
        return check_llm(key, llm_base_url, client)
    raise KeyError(name)
