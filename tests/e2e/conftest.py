"""Playwright end-to-end fixtures: start the real app (`streamlit run app.py`) in a subprocess on a free
port and drive it with headless Chromium. Opt-in: `pytest -m e2e` (needs `playwright install chromium`)."""

from __future__ import annotations

import hashlib
import os
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")

from playwright.sync_api import Page, expect  # noqa: E402
from playwright.sync_api import TimeoutError as PlaywrightTimeout  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
E2E_PASSPHRASE = "e2e-only-passphrase"  # test value: the server below gets only its SHA-256


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start(tmp: Path, extra_env: dict[str, str] | None = None) -> Iterator[str]:
    port = _free_port()
    env = {k: v for k, v in os.environ.items() if k != "NIMBUS_PASSPHRASE_SHA256"}
    env.update({"NIMBUS_RUNS_DIR": str(tmp / "runs"), "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1",
                **(extra_env or {})})
    log = open(tmp / "server.log", "w", encoding="utf-8")  # noqa: SIM115 - closed below
    proc = subprocess.Popen(  # noqa: S603 - fixed argv, test only
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(port),
         "--server.address", "127.0.0.1", "--server.headless", "true", "--browser.gatherUsageStats", "false",
         "--server.fileWatcherType", "none"],
        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.time() + 90
        while True:
            try:
                with urllib.request.urlopen(f"{url}/_stcore/health", timeout=2) as resp:  # noqa: S310 - localhost
                    if resp.status == 200:
                        break
            except OSError:
                pass
            if proc.poll() is not None or time.time() > deadline:
                raise RuntimeError("Streamlit did not start:\n" + (tmp / "server.log").read_text("utf-8")[-3000:])
            time.sleep(0.5)
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


@pytest.fixture(scope="module")
def app_url(tmp_path_factory) -> Iterator[str]:
    yield from _start(tmp_path_factory.mktemp("e2e"))


@pytest.fixture(scope="module")
def gated_url(tmp_path_factory) -> Iterator[str]:
    digest = hashlib.sha256(E2E_PASSPHRASE.encode()).hexdigest()
    yield from _start(tmp_path_factory.mktemp("e2e_gate"), {"NIMBUS_PASSPHRASE_SHA256": digest})


@pytest.fixture(scope="module")
def kb_url(tmp_path_factory) -> Iterator[str]:
    """The query UI (notebook 2) started on a knowledge base saved the way notebook 1 saves it."""
    from app_support.kb import kb_namespace, write_kb_manifest
    from nimbus.discovery import validate_corpus
    from nimbus.embedding import HashEmbedder
    from nimbus.indexing import InMemoryStore, index_children
    from nimbus.pipeline import run_core, save_run
    from tests.helpers import build_mini_pack

    tmp = tmp_path_factory.mktemp("e2e_kb")
    root = build_mini_pack(tmp / "pack")
    emb = HashEmbedder()
    run = run_core(root, validate_corpus(root, {}), emb)
    kb = save_run(run, tmp / "kb")
    held = {a.source_path for a in run.held}
    report = index_children(run.children, emb, InMemoryStore(), kb_namespace(run.run_id), held)
    write_kb_manifest(kb, run_id=run.run_id, report=report, embedder_name=emb.name, held=held)
    yield from _start(tmp, {"NIMBUS_KB_DIR": str(kb), "DATA_DIR": str(root)})


@pytest.fixture
def browser_context_args(browser_context_args):
    return {**browser_context_args, "viewport": {"width": 1440, "height": 1000}}


def settle(page: Page, timeout: float = 120_000) -> None:
    """Wait until Streamlit has finished the rerun an action triggered. The rerun starts a moment after the
    click, so first give it up to 1.5 s to start (an action may not trigger one), then wait for it to end."""
    try:
        page.wait_for_selector('[data-testid="stApp"][data-test-script-state="running"]', timeout=1_500)
    except PlaywrightTimeout:
        pass
    page.wait_for_selector('[data-testid="stApp"][data-test-script-state="notRunning"]', timeout=timeout)
    expect(page.get_by_test_id("stException")).to_have_count(0)


def go(page: Page, title: str) -> None:
    """Switch page with the sidebar link (keeps the same Streamlit session, unlike a full URL load)."""
    page.get_by_test_id("stSidebarNav").get_by_role("link", name=title, exact=True).click()
    page.wait_for_timeout(300)
    settle(page)
    expect(page.get_by_role("heading", name=title, exact=True).first).to_be_visible()
