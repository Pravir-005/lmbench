from typer.testing import CliRunner

from lmbench.cli import app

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