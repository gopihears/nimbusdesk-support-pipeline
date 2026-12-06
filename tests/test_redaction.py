import logging

import pytest

from app_support.redaction import REDACTED, JsonFormatter, RedactingFilter, mask, redact


@pytest.mark.parametrize("secret", [
    "pcsk_4Ab9_xyzXYZ0123456789",
    "llx-AbCdEf0123456789xyz",
    "sk-or-v1-0123456789abcdef0123456789abcdef",
    "sk-proj-ABCDEFGHIJ0123456789",
    "Zq8x7Y6w5V4u3T2s1R0qP9o8N7m6L5k4",
])
def test_known_and_generic_shapes_are_redacted(secret):
    out = redact(f"failed with {secret} today")
    assert secret not in out and REDACTED in out


def test_bearer_and_api_key_phrases():
    assert "abcdefgh123" not in redact("Authorization: Bearer abcdefgh123")
    assert "abcdefgh123" not in redact("api_key=abcdefgh123")


def test_extra_values_redacted_even_if_unusual():
    assert "weird!key!value" not in redact("x weird!key!value y", ["weird!key!value"])


def test_plain_text_untouched():
    text = "Access policy section 4.2 allows 3 retries."
    assert redact(text) == text


def test_readable_long_names_are_not_redacted():
    text = "index nimbusdesk-support-knowledge-384 and model paraphrase-MiniLM-L6-v2-sentence-transformers"
    assert redact(text) == text


def test_mask():
    assert mask(None) == "not set"
    assert mask("short") == "••••"
    assert mask("pcsk_abcdefghij1234") == "pcsk••••1234"


def test_logging_filter_redacts_args():
    record = logging.LogRecord("nimbus", logging.INFO, __file__, 1, "key is %s", ("pcsk_secretsecret123",), None)
    RedactingFilter().filter(record)
    line = JsonFormatter().format(record)
    assert "pcsk_secretsecret123" not in line and REDACTED in line


def test_saved_file_scan_flags_real_keys_not_document_names():
    from app_support.redaction import provider_keys_in

    doc = ('{"source": "internal_memos/incident-triage-and-customer-updates-2026.pdf", '
           '"text": "an identifier, not a reusable bearer credential", "sha256": "' + "ab12" * 16 + '"}')
    assert provider_keys_in(doc) == []
    assert provider_keys_in(doc + " pcsk_ABCdef123456789")                    # provider format
    assert provider_keys_in(doc + " my-own-session-key-1", ["my-own-session-key-1"])   # this session's key
    assert all("ABCdef123456789" not in hit for hit in provider_keys_in("pcsk_ABCdef123456789"))  # masked
