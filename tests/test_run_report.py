"""run_report.md: written next to the outputs, cloud steps that did not run say so, and the key scan
catches a key that reached a saved file."""

from app_support.run_report import done_checklist, run_report_markdown, save_run_report
from app_support.session import SessionContext
from nimbus.discovery import validate_corpus
from nimbus.embedding import HashEmbedder
from nimbus.pipeline import run_core, save_run
from tests.helpers import build_mini_pack


def _ctx(tmp_path):
    root = build_mini_pack(tmp_path / "pack")
    ctx = SessionContext(data_dir=str(root), runs_root=tmp_path / "runs")
    ctx.corpus = validate_corpus(root, {})
    ctx.core_run = run_core(root, ctx.corpus, HashEmbedder())
    ctx.core_out_dir = save_run(ctx.core_run, tmp_path / "out")
    return ctx


def test_run_report_is_saved_and_marks_cloud_steps_not_run(tmp_path):
    ctx = _ctx(tmp_path)
    path = save_run_report(ctx)
    assert path is not None and path.name == "run_report.md" and path.parent == ctx.core_out_dir
    text = path.read_text("utf-8")
    for heading in ("## Rubric audit", "## Definition of done", "## Saved files", "## Processing manifest"):
        assert heading in text
    assert "○ not run: Live Pinecone index built and reconciled" in text
    assert "○ not run: LlamaParse comparison run" in text
    assert "no session key or provider-format key in any saved file" in text
    assert "`parents.json`" in text and "`quarantine.json`" in text
    assert dict(done_checklist(ctx))["50-question evaluation"] is None


def test_run_report_flags_a_key_in_a_saved_file(tmp_path):
    ctx = _ctx(tmp_path)
    fake = "pcsk_" + "Ab3" * 12          # test value in Pinecone's key format
    (ctx.core_out_dir / "children.json").write_text(f'["{fake}"]', encoding="utf-8")
    text = save_run_report(ctx).read_text("utf-8")
    assert "KEY FOUND in children.json" in text
    assert fake not in text               # the report names the file, never the key


def test_session_key_is_never_written_into_the_report(tmp_path):
    ctx = _ctx(tmp_path)
    ctx.set_secret("llm", "sk-or-v1-" + "f" * 64)
    assert ctx.reveal("llm") not in run_report_markdown(ctx)
