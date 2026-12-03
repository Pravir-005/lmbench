from lmbench.backends.base import BackendError, GenerationResult
from lmbench.bench.context import build_prompt, run_context_test
from lmbench.bench.memory import GIB, MemorySampler


def sampler():
    return MemorySampler(interval=0.01, ram_reader=lambda: 2 * GIB, vram_reader=lambda: None)


class FakeBackend:
    def __init__(self, fail_from=None):
        self.fail_from = fail_from
        self.prompts, self.ctxs, self.unloads = [], [], 0

    def unload(self, model):
        self.unloads += 1

    def generate(self, model, prompt, *, num_ctx=None, **kw):
        if self.fail_from and num_ctx >= self.fail_from:
            raise BackendError("CUDA out of memory")
        self.prompts.append(prompt)
        self.ctxs.append(num_ctx)
        return GenerationResult(model, "x", num_ctx // 2, 64, 1.0, 0.5, 0.2, 2.0, 0.3)

    def running(self):
        return [{"name": "m:latest", "model": "m:latest", "size": 4 * GIB, "size_vram": 3 * GIB}]


def test_prompt_size_scales_and_runs_differ():
    small, big = build_prompt(100, 1), build_prompt(1000, 1)
    assert len(big) > 5 * len(small)
    assert build_prompt(100, 1) != build_prompt(100, 2)       # defeats the prompt cache
    assert build_prompt(100, 1).startswith("[run 1]")


def test_points_collected_per_context_size():
    fb = FakeBackend()
    pts = run_context_test(fb, "m", [1024, 2048], runs=2, sampler_factory=sampler)
    assert [p.ctx for p in pts] == [1024, 2048]
    assert fb.unloads == 2                                    # fresh load per context size
    assert fb.ctxs == [1024] * 3 + [2048] * 3                 # 1 warm-up + 2 runs each
    assert len(set(fb.prompts)) == len(fb.prompts)            # every prompt unique
    p = pts[0]
    assert p.gen_tps == 32.0 and p.offload_pct == 25.0 and p.peak_ram_gb == 2.0 and p.error is None


def test_failure_is_recorded_and_stops_the_sweep():
    fb = FakeBackend(fail_from=4096)
    pts = run_context_test(fb, "m", [1024, 2048, 4096, 8192], runs=1, sampler_factory=sampler)
    assert [p.ctx for p in pts] == [1024, 2048, 4096]         # 8192 never attempted
    assert pts[-1].error and "out of memory" in pts[-1].error
    assert pts[0].error is None
