import httpx

from app_support.key_checks import check_llama_cloud, check_llm, check_pinecone, run_check
from nimbus import config

KEY = "pcsk_testkey_0123456789abcdef"


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_pinecone_valid_reports_index_and_sends_headers():
    seen = {}

    def handler(request):
        seen.update(request.headers)
        return httpx.Response(200, json={"indexes": [{"name": config.PINECONE_INDEX_NAME}]})

    res = check_pinecone(KEY, client(handler))
    assert res.ok and res.status == "valid" and "project index found" in res.detail
    assert seen["api-key"] == KEY and seen["x-pinecone-api-version"] == config.PINECONE_API_VERSION


def test_invalid_key():
    res = check_llama_cloud(KEY, client(lambda r: httpx.Response(401, text="nope")))
    assert not res.ok and res.status == "invalid"


def test_provider_echo_of_key_is_redacted():
    res = check_pinecone(KEY, client(lambda r: httpx.Response(500, text=f"bad key {KEY}")))
    assert res.status == "error" and KEY not in res.detail


def test_network_error_is_unreachable_and_redacted():
    def handler(request):
        raise httpx.ConnectError(f"cannot connect with {KEY}")

    res = check_pinecone(KEY, client(handler))
    assert res.status == "unreachable" and KEY not in res.detail


def test_llm_openrouter_uses_key_endpoint_and_reports_tier():
    urls = []

    def handler(request):
        urls.append(str(request.url))
        return httpx.Response(200, json={"data": {"is_free_tier": True}})

    res = check_llm("sk-or-v1-abcdefabcdef", config.DEFAULT_LLM_BASE_URL, client(handler))
    assert res.ok and "free tier" in res.detail and urls[0].endswith("/key")


def test_llm_other_base_uses_models_and_requires_https():
    urls = []

    def handler(request):
        urls.append(str(request.url))
        return httpx.Response(200, json={"data": []})

    assert check_llm("k" * 20, "https://api.example.com/v1", client(handler)).ok
    assert urls[0] == "https://api.example.com/v1/models"
    assert check_llm("k" * 20, "http://insecure.example.com/v1").status == "error"


def test_run_check_dispatch():
    ok = client(lambda r: httpx.Response(200, json={}))
    for name in ("pinecone", "llama_cloud", "llm"):
        assert run_check(name, KEY, client=ok).ok
