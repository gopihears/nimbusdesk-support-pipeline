"""Stage 1: read the manifest and check the folder layout before anything else runs.

Rules (architecture decision D2):
* PDFs are discovered only directly inside the folders named by manifest.json.
* The four document-type folders must exist; a flattened copy is rejected.
* PDFs elsewhere (for example a project brief at the root) are reported and ignored.
* Nothing here decides approval or metadata: that is the trust gate's and the label
  extractor's job. The folder only selects the manifest group's processing rules.
"""

from __future__ import annotations

import hashlib
import json
import os
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from . import config


class ManifestGroup(BaseModel):
    group_id: str
    folder: str
    document_type: str
    group_name: str | None = None
    parsing: dict = Field(default_factory=dict)
    chunking: dict = Field(default_factory=dict)

    @property
    def parser(self) -> str:
        return str(self.parsing.get("parser", "")) or "unspecified"

    @property
    def parent_unit(self) -> str:
        return str(self.chunking.get("parent_unit", "")) or "unspecified"


class Manifest(BaseModel):
    groups: list[ManifestGroup]


class Severity(StrEnum):
    ERROR = "error"      # blocks building
    WARNING = "warning"  # shown, does not block
    INFO = "info"


class Issue(BaseModel):
    severity: Severity
    code: str
    message: str
    paths: list[str] = Field(default_factory=list)


class DiscoveredPdf(BaseModel):
    source_path: str          # relative to the data folder, e.g. access_policies/x.pdf
    group_id: str
    document_type: str
    size_bytes: int
    sha256: str


class GroupSummary(BaseModel):
    group_id: str
    folder: str
    document_type: str
    parser: str
    parent_unit: str
    exists: bool
    pdf_count: int
    expected: int | None


class CorpusReport(BaseModel):
    root: str
    manifest_found: bool
    groups: list[GroupSummary] = Field(default_factory=list)
    pdfs: list[DiscoveredPdf] = Field(default_factory=list)
    qa_files: dict[str, bool] = Field(default_factory=dict)
    issues: list[Issue] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(i.severity == Severity.ERROR for i in self.issues)

    @property
    def total_pdfs(self) -> int:
        return len(self.pdfs)

    def by_severity(self, severity: Severity) -> list[Issue]:
        return [i for i in self.issues if i.severity == severity]


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(root: Path) -> Manifest:
    """Read manifest.json from the data folder. Raises FileNotFoundError or ValueError."""
    path = root / config.MANIFEST_NAME
    if not path.is_file():
        raise FileNotFoundError(f"{config.MANIFEST_NAME} not found in {root}")
    try:
        return Manifest.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ValueError(f"{config.MANIFEST_NAME} is not a valid manifest: {exc}") from exc


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _pdfs_outside_groups(root: Path, group_dirs: set[Path], limit: int = 200) -> list[Path]:
    """PDFs anywhere under root that are not directly inside a manifest group folder."""
    found: list[Path] = []
    for current, dirs, files in os.walk(root):
        here = Path(current)
        # Skip hidden folders (.venv, .git, ...). Group folders are walked too, so PDFs in
        # sub-folders of a group (e.g. access_policies/archive/) are reported, but the
        # group's own direct PDFs are not.
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        if here in group_dirs:
            continue
        for name in sorted(files):
            if name.lower().endswith(".pdf"):
                found.append(here / name)
                if len(found) >= limit:
                    return sorted(found)
    return sorted(found)


def validate_corpus(
    root: Path | str,
    expected_per_folder: dict[str, int] | None = None,
    compute_hashes: bool = True,
) -> CorpusReport:
    """Check the data folder layout and list the PDFs that will be processed.

    expected_per_folder defaults to the 30-PDF expanded pack (8/8/8/6). Pass {} to skip
    the count check (for example in unit tests with a small fixture corpus).
    """
    root = Path(root).expanduser()
    expected = config.EXPECTED_PDFS_PER_FOLDER if expected_per_folder is None else expected_per_folder
    report = CorpusReport(root=str(root), manifest_found=False)

    if not root.is_dir():
        report.issues.append(Issue(severity=Severity.ERROR, code="root_missing",
                                   message=f"The data folder does not exist: {root}. "
                                           "In Colab, check that Google Drive is mounted."))
        return report

    try:
        manifest = load_manifest(root)
        report.manifest_found = True
    except FileNotFoundError:
        report.issues.append(Issue(severity=Severity.ERROR, code="manifest_missing",
                                   message=f"{config.MANIFEST_NAME} must sit directly inside the data folder."))
        return report
    except ValueError as exc:
        report.issues.append(Issue(severity=Severity.ERROR, code="manifest_invalid", message=str(exc)))
        return report

    group_dirs: set[Path] = set()
    for group in manifest.groups:
        folder = root / group.folder
        exists = folder.is_dir()
        pdfs = sorted(folder.glob("*.pdf")) if exists else []
        if exists:
            group_dirs.add(folder)
        want = expected.get(group.folder)
        report.groups.append(GroupSummary(
            group_id=group.group_id, folder=group.folder, document_type=group.document_type,
            parser=group.parser, parent_unit=group.parent_unit, exists=exists,
            pdf_count=len(pdfs), expected=want,
        ))
        if not exists:
            report.issues.append(Issue(severity=Severity.ERROR, code="folder_missing",
                                       message=f"Folder '{group.folder}/' is missing. Keep the PDFs in their "
                                               "four document-type folders; do not merge them into one folder.",
                                       paths=[group.folder + "/"]))
            continue
        if not pdfs:
            report.issues.append(Issue(severity=Severity.ERROR, code="folder_empty",
                                       message=f"Folder '{group.folder}/' has no PDFs directly inside it.",
                                       paths=[group.folder + "/"]))
        elif want is not None and len(pdfs) != want:
            report.issues.append(Issue(severity=Severity.ERROR, code="count_mismatch",
                                       message=f"'{group.folder}/' has {len(pdfs)} PDFs; the expanded pack has {want}. "
                                               "Copy the 30-PDF pack, folder by folder.",
                                       paths=[group.folder + "/"]))
        for pdf in pdfs:
            report.pdfs.append(DiscoveredPdf(
                source_path=_rel(pdf, root), group_id=group.group_id, document_type=group.document_type,
                size_bytes=pdf.stat().st_size, sha256=sha256_of(pdf) if compute_hashes else "",
            ))

    stray = _pdfs_outside_groups(root, group_dirs)
    if stray:
        at_root = [p for p in stray if p.parent == root]
        nested = [p for p in stray if p.parent != root]
        missing_any = any(not g.exists for g in report.groups)
        if at_root:
            flattened = missing_any and len(at_root) >= 2
            report.issues.append(Issue(
                severity=Severity.ERROR if flattened else Severity.WARNING,
                code="flattened" if flattened else "root_pdfs_ignored",
                message=("PDFs are sitting loose in the data folder while document-type folders are missing. "
                         "This looks like a flattened copy: move each PDF back into its folder."
                         if flattened else
                         "PDFs directly in the data folder are not knowledge sources and will be ignored."),
                paths=[_rel(p, root) for p in at_root[:20]],
            ))
        if nested:
            report.issues.append(Issue(severity=Severity.WARNING, code="other_pdfs_ignored",
                                       message="PDFs in other sub-folders are not part of any manifest group "
                                               "and will be ignored.",
                                       paths=[_rel(p, root) for p in nested[:20]]))

    report.qa_files = {name: (root / name).is_file() for name in config.QA_FILES}
    if not report.qa_files.get("sample_questions.json"):
        report.issues.append(Issue(severity=Severity.WARNING, code="questions_missing",
                                   message="sample_questions.json not found: the evaluation screen will be disabled."))
    if not report.qa_files.get("instructor_answer_key.json"):
        report.issues.append(Issue(severity=Severity.WARNING, code="answer_key_missing",
                                   message="instructor_answer_key.json not found: questions run but are not scored."))

    prior = [name for name in config.PRIOR_OUTPUT_FILES if (root / name).is_file()]
    if prior:
        report.issues.append(Issue(severity=Severity.INFO, code="prior_outputs_ignored",
                                   message="Earlier output files are present. They are never read as inputs; "
                                           "this app writes to outputs/<run_id>/ instead.",
                                   paths=prior))

    if report.ok and expected and report.total_pdfs != sum(expected.values()):
        report.issues.append(Issue(severity=Severity.ERROR, code="total_mismatch",
                                   message=f"Found {report.total_pdfs} PDFs; expected {sum(expected.values())}."))
    return report
