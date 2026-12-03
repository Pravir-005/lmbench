import json

from typer.testing import CliRunner

from lmbench.cli import app
from tests.helpers import HARDWARE, entry

runner = CliRunner()


def test_version():
    r = runner.invoke(app, ["--version"])
    assert r.exit_code == 0 and "lmbench" in r.output


def test_hardware_command_runs():
    r = runner.invoke(app, ["hardware"])
    assert r.exit_code == 0 and "RAM" in r.output


def test_models_reports_unreachable_ollama():
    r = runner.invoke(app, ["models", "--url", "http://127.0.0.1:9"])   # nothing listens on port 9
    assert r.exit_code == 1 and "Ollama" in r.output


def test_context_rejects_bad_sizes():
    r = runner.invoke(app, ["context", "-m", "x", "--sizes", "abc"])
    assert r.exit_code != 0
    r = runner.invoke(app, ["context", "-m", "x", "--sizes", "100"])
    assert r.exit_code != 0


def test_context_reports_unreachable_ollama():
    r = runner.invoke(app, ["context", "-m", "x", "--sizes", "1024", "--url", "http://127.0.0.1:9"])
    assert r.exit_code == 1 and "Ollama" in r.output


def test_quality_rejects_unknown_suite():
    r = runner.invoke(app, ["quality", "--suite", "nope"])
    assert r.exit_code != 0


def test_quality_reports_unreachable_ollama():
    r = runner.invoke(app, ["quality", "--suite", "json", "--url", "http://127.0.0.1:9"])
    assert r.exit_code == 1 and "Ollama" in r.output


# ---- Phase 4 ------------------------------------------------------------------------------------

def _results_file(tmp_path, name="r.json", entries=None):
    entries = entries or [entry("fast:1b", tps=40, total_gb=1.5, vram_gb=1.5, quality=0.45),
                          entry("deep:7b", tps=6, total_gb=6.0, vram_gb=4.0, ram_gb=3.0, quality=0.98)]
    p = tmp_path / name
    p.write_text(json.dumps({"hardware": HARDWARE, "backend": {}, "results": entries}))
    return str(p)


def test_report_terminal_lists_models(tmp_path):
    r = runner.invoke(app, ["report", _results_file(tmp_path)])
    assert r.exit_code == 0 and "Ranking" in r.output and "fast:1b" in r.output and "deep:7b" in r.output


def test_report_markdown_and_html_to_file(tmp_path):
    f = _results_file(tmp_path)
    out = tmp_path / "out.md"
    assert runner.invoke(app, ["report", f, "-f", "markdown", "-o", str(out)]).exit_code == 0
    assert out.read_text().startswith("# lmbench results")
    assert "<table>" in runner.invoke(app, ["report", f, "-f", "html"]).output


def test_report_rejects_bad_profile_format_and_file(tmp_path):
    f = _results_file(tmp_path)
    assert runner.invoke(app, ["report", f, "-p", "nope"]).exit_code != 0
    assert runner.invoke(app, ["report", f, "-f", "pdf"]).exit_code != 0
    assert runner.invoke(app, ["report", str(tmp_path / "missing.json")]).exit_code != 0


def test_recommend_picks_by_profile(tmp_path):
    f = _results_file(tmp_path)
    r = runner.invoke(app, ["recommend", f, "-p", "interactive"])
    assert r.exit_code == 0 and "Recommended" in r.output and "fast:1b" in r.output.split("Next")[0]
    r = runner.invoke(app, ["recommend", f, "-p", "coding"])
    assert "deep:7b" in r.output.split("Next")[0]


def test_recommend_respects_constraints_and_explains_rejections(tmp_path):
    f = _results_file(tmp_path)
    r = runner.invoke(app, ["recommend", f, "-p", "coding", "--max-vram", "4"])
    assert r.exit_code == 0 and "Ruled out" in r.output and "deep:7b" in r.output
    r = runner.invoke(app, ["recommend", f, "--min-tps", "100"])
    assert r.exit_code == 1 and "No model meets" in r.output


def test_run_reports_unreachable_ollama():
    r = runner.invoke(app, ["run", "--url", "http://127.0.0.1:9", "--quick"])
    assert r.exit_code == 1 and "Ollama" in r.output
