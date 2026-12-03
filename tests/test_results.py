import json

from lmbench.hardware import detect_hardware
from lmbench.results import build_report, save_report


def test_report_structure_and_save(tmp_path):
    report = build_report(detect_hardware(), "ollama", "0.1.0", [{"model": "m"}])
    assert {"lmbench_version", "timestamp", "hardware", "backend", "results"} <= report.keys()
    assert report["backend"] == {"name": "ollama", "version": "0.1.0"}
    path = save_report(report, tmp_path / "out.json")
    assert json.loads(path.read_text())["results"] == [{"model": "m"}]
