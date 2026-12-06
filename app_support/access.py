"""Optional passphrase gate for the public tunnel URL.

The launcher asks for a passphrase with getpass and passes only its SHA-256 to
Streamlit through NIMBUS_PASSPHRASE_SHA256. No passphrase set -> no gate.
"""

from __future__ import annotations

import hashlib
import hmac
import os

ENV_NAME = "NIMBUS_PASSPHRASE_SHA256"


def gate_enabled() -> bool:
    return bool(os.environ.get(ENV_NAME, "").strip())


def check_passphrase(candidate: str) -> bool:
    expected = os.environ.get(ENV_NAME, "").strip().lower()
    if not expected:
        return True
    digest = hashlib.sha256(candidate.encode("utf-8")).hexdigest()
    return hmac.compare_digest(digest, expected)
