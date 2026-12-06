import json
import os
from pathlib import Path

import pytest

# The real pack, when NIMBUS_DATA_DIR is not set: the course layout keeps it two folders above this repo
# (nimbusdesk_data/Mini_Project/nimbusdesk-studio). Corpus tests skip when it is absent.
DEFAULT_PACK = str(Path(__file__).resolve().parents[3])
FOLDERS = {"access_policies": "access_policy", "service_agreements": "service_agreement",
           "support_guides": "support_guide", "internal_memos": "internal_memo"}


def write_manifest(root: Path) -> None:
    groups = [{"group_id": f"g{i}", "folder": f, "document_type": t,
               "parsing": {"parser": "llamaparse"}, "chunking": {"parent_unit": "section"}}
              for i, (f, t) in enumerate(FOLDERS.items())]
    (root / "manifest.json").write_text(json.dumps({"groups": groups}), encoding="utf-8")


def fake_pdf(path: Path, body: bytes = b"x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"%PDF-1.4\n" + body)


@pytest.fixture
def small_corpus(tmp_path: Path) -> Path:
    """Valid layout: manifest, four folders with 2 PDFs each, both QA files."""
    write_manifest(tmp_path)
    for folder in FOLDERS:
        for n in range(2):
            fake_pdf(tmp_path / folder / f"{folder}-{n}.pdf", folder.encode() + bytes([n]))
    (tmp_path / "sample_questions.json").write_text("{}", encoding="utf-8")
    (tmp_path / "instructor_answer_key.json").write_text("{}", encoding="utf-8")
    return tmp_path


@pytest.fixture
def small_expected() -> dict[str, int]:
    return {f: 2 for f in FOLDERS}


@pytest.fixture
def pack_dir() -> Path:
    root = Path(os.environ.get("NIMBUS_DATA_DIR", DEFAULT_PACK))
    if not (root / "manifest.json").is_file():
        pytest.skip(f"real corpus not available at {root}")
    return root


@pytest.fixture(autouse=True)
def isolated_runs(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("NIMBUS_RUNS_DIR", str(tmp_path_factory.mktemp("runs")))
    monkeypatch.delenv("NIMBUS_PASSPHRASE_SHA256", raising=False)
