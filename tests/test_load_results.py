import json

import pytest

from lmbench.hardware import detect_hardware
from lmbench.results import build_report, load_results, save_report
from tests.helpers import HARDWARE, entry


def write(tmp_path, name, results, hardware=HARDWARE):
    p = tmp_path / name
    p.write_text(json.dumps({"hardware": hardware, "backend": {}, "results": results}))
    return p


def test_files_for_the_same_model_are_merged(tmp_path):
    speed = write(tmp_path, "speed.json", [{"model": "m", "speed": {"gen_tps_median": 9.0}, "offload": None}])
    qual = write(tmp_path, "q.json", [{"model": "m", "quality": {"suites": {}}}, {"model": "other"}])
    ctx = write(tmp_path, "c.json", [{"model": "m", "context": [{"ctx": 1024}]}])
    hw, entries, warnings = load_results([speed, qual, ctx])
    assert set(entries) == {"m", "other"} and warnings == []
    assert {"speed", "quality", "context"} <= entries["m"].keys()
    assert hw["cpu"] == "TestCPU"


def test_different_hardware_gives_a_warning(tmp_path):
    a = write(tmp_path, "a.json", [{"model": "m"}])
    b = write(tmp_path, "b.json", [{"model": "m"}], hardware={**HARDWARE, "cpu": "OtherCPU"})
    assert "different hardware" in load_results([a, b])[2][0]


def test_bad_files_raise_value_error(tmp_path):
    (tmp_path / "junk.json").write_text("not json")
    (tmp_path / "other.json").write_text('{"hello": 1}')
    for name in ("junk.json", "other.json", "missing.json"):
        with pytest.raises(ValueError):
            load_results([tmp_path / name])


def test_round_trip_with_save_report(tmp_path):
    path = save_report(build_report(detect_hardware(), "ollama", "1", [entry("m")]), tmp_path / "r.json")
    assert load_results([path])[1]["m"]["speed"]["gen_tps_median"] == 20.0
