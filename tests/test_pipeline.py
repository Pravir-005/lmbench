from lmbench.backends.base import GenerationResult
from lmbench.pipeline import benchmark_model
from lmbench.quality.suites import load_suites


class FakeBackend:
    def __init__(self):
        self.unloads = 0

    def generate(self, model, prompt, *, num_ctx=None, think=None, **kw):
        return GenerationResult(model, "{}", 10, 50, 2.0, 0.5, 0.1, 1.0, 0.2, "stop")

    def running(self):
        return [{"name": "m:latest", "model": "m:latest", "size": 4 * 1024**3, "size_vram": 3 * 1024**3}]

    def unload(self, model):
        self.unloads += 1


def test_full_pipeline_entry_has_every_section():
    suites = load_suites(["json"], limit=1)
    msgs = []
    e = benchmark_model(FakeBackend(), "m", runs=2, ctx_sizes=[1024, 2048], suites=suites, on_progress=msgs.append)
    assert e["model"] == "m"
    assert e["speed"]["gen_tps_median"] == 50.0
    assert e["offload"]["offload_pct"] == 25.0
    assert [p["ctx"] for p in e["context"]] == [1024, 2048]
    assert e["quality"]["suites"]["json"]["total"] == 1
    assert any(m.startswith("speed:") for m in msgs) and any(m.startswith("quality:") for m in msgs)


def test_optional_parts_can_be_skipped_and_model_is_unloaded():
    fb = FakeBackend()
    e = benchmark_model(fb, "m", runs=1)
    assert "context" not in e and "quality" not in e and fb.unloads >= 1
