import pytest

from lmbench.backends.base import GenerationResult
from lmbench.bench.speed import run_speed_test, sample_from_result


def result(out=100, eval_s=2.0, prompt=20, prompt_s=0.5, load=1.0, ttft=0.4):
    return GenerationResult("m", "x", prompt, out, 3.0, load, prompt_s, eval_s, ttft)


def test_sample_math():
    s = sample_from_result(result())
    assert s.gen_tps == pytest.approx(50.0)
    assert s.prompt_tps == pytest.approx(40.0)
    assert s.ttft_s == 0.4


def test_cached_prompt_gives_no_prompt_tps():
    assert sample_from_result(result(prompt=0, prompt_s=0.0)).prompt_tps is None


def test_zero_eval_time_does_not_divide_by_zero():
    assert sample_from_result(result(eval_s=0.0)).gen_tps == 0.0


class FakeBackend:
    def __init__(self, results):
        self.results = list(results)
        self.calls = 0

    def generate(self, model, prompt, **kw):
        self.calls += 1
        return self.results.pop(0)


def test_warmup_is_discarded_and_cold_load_recorded():
    warm = result(out=10, eval_s=10.0, load=7.5)   # slow cold start must not skew tok/s
    timed = [result(eval_s=2.0), result(eval_s=4.0), result(eval_s=2.5)]
    fb = FakeBackend([warm, *timed])
    s = run_speed_test(fb, "m", runs=3)
    assert fb.calls == 4
    assert s.load_s_cold == 7.5
    assert s.runs == 3
    assert s.gen_tps_median == pytest.approx(40.0)   # 50, 25, 40 -> median 40
    assert s.gen_tps_min == pytest.approx(25.0) and s.gen_tps_max == pytest.approx(50.0)
