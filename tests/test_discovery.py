import shutil

import pytest

from nimbus.discovery import Severity, validate_corpus


def codes(report, severity=None):
    return {i.code for i in report.issues if severity is None or i.severity == severity}


def test_valid_layout(small_corpus, small_expected):
    report = validate_corpus(small_corpus, small_expected)
    assert report.ok, report.issues
    assert report.total_pdfs == 8
    assert {p.source_path.split("/")[0] for p in report.pdfs} == set(small_expected)
    assert all(len(p.sha256) == 64 for p in report.pdfs)
    assert report.qa_files == {"sample_questions.json": True, "instructor_answer_key.json": True} | {
        k: v for k, v in report.qa_files.items() if k not in ("sample_questions.json", "instructor_answer_key.json")}


def test_flattened_copy_is_rejected(small_corpus, small_expected):
    for folder in ("support_guides", "internal_memos"):
        for pdf in (small_corpus / folder).glob("*.pdf"):
            shutil.move(pdf, small_corpus / pdf.name)
        (small_corpus / folder).rmdir()
    report = validate_corpus(small_corpus, small_expected)
    assert not report.ok
    assert {"folder_missing", "flattened"} <= codes(report, Severity.ERROR)


def test_missing_folder(small_corpus, small_expected):
    shutil.rmtree(small_corpus / "internal_memos")
    report = validate_corpus(small_corpus, small_expected)
    assert "folder_missing" in codes(report, Severity.ERROR)


def test_empty_folder(small_corpus, small_expected):
    for pdf in (small_corpus / "support_guides").glob("*.pdf"):
        pdf.unlink()
    assert "folder_empty" in codes(validate_corpus(small_corpus, small_expected), Severity.ERROR)


def test_count_mismatch(small_corpus, small_expected):
    (small_corpus / "access_policies" / "access_policies-0.pdf").unlink()
    assert "count_mismatch" in codes(validate_corpus(small_corpus, small_expected), Severity.ERROR)


def test_pdfs_in_nested_subfolder_are_not_discovered(small_corpus, small_expected):
    (small_corpus / "access_policies" / "archive").mkdir()
    (small_corpus / "access_policies" / "archive" / "old.pdf").write_bytes(b"%PDF")
    report = validate_corpus(small_corpus, small_expected)
    assert report.ok
    assert all("archive" not in p.source_path for p in report.pdfs)
    assert "other_pdfs_ignored" in codes(report, Severity.WARNING)


def test_loose_brief_at_root_only_warns(small_corpus, small_expected):
    (small_corpus / "mini_project_brief.pdf").write_bytes(b"%PDF")
    report = validate_corpus(small_corpus, small_expected)
    assert report.ok
    assert "root_pdfs_ignored" in codes(report, Severity.WARNING)


def test_prior_outputs_are_info_only(small_corpus, small_expected):
    (small_corpus / "parents.json").write_text("", encoding="utf-8")
    report = validate_corpus(small_corpus, small_expected)
    assert report.ok
    assert "prior_outputs_ignored" in codes(report, Severity.INFO)


@pytest.mark.parametrize("content,code", [(None, "manifest_missing"), ("{not json", "manifest_invalid")])
def test_manifest_problems(small_corpus, small_expected, content, code):
    path = small_corpus / "manifest.json"
    path.unlink()
    if content is not None:
        path.write_text(content, encoding="utf-8")
    assert code in codes(validate_corpus(small_corpus, small_expected), Severity.ERROR)


def test_root_missing(tmp_path):
    assert "root_missing" in codes(validate_corpus(tmp_path / "nope"))


@pytest.mark.corpus
def test_real_pack_has_30_pdfs_in_four_folders(pack_dir):
    report = validate_corpus(pack_dir)
    assert report.ok, [i.message for i in report.issues if i.severity == Severity.ERROR]
    assert report.total_pdfs == 30
    counts = {g.folder: g.pdf_count for g in report.groups}
    assert counts == {"access_policies": 8, "service_agreements": 8, "support_guides": 8, "internal_memos": 6}
    assert all("/" in p.source_path for p in report.pdfs)
