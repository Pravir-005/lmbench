from lmbench.backends.base import BackendError, GenerationResult
from lmbench.quality.runner import run_quality
from lmbench.quality.suites import load_suites
from tests.test_suites import REFERENCE


class FakeBackend:
    """Answers each task with its reference answer (looked up by prompt)."""
    def __init__(self, suites, mode="good", reject_think=False):
        self.by_prompt = {t.prompt: REFERENCE[t.id] for tasks in suites.values() for t in tasks}
        self.mode, self.reject_think = mode, reject_think
        self.think_args = []

    def generate(self, model, prompt, *, think=None, **kw):
        self.think_args.append(think)
        if think is not None and self.reject_think:
            raise BackendError("Ollama returned 400: model does not support thinking")
        text = self.by_prompt[prompt] if self.mode == "good" else "no idea"
        return GenerationResult(model, text, 1, 1, 1, 0, 0, 1, 0.1)


def test_perfect_model_scores_100_percent():
    suites = load_suites(["json", "reasoning"])
    r = run_quality(FakeBackend(suites), "m", suites)
    assert r.overall == 1.0
    assert [(s.suite, s.passed, s.total) for s in r.suites] == [("json", 5, 5), ("reasoning", 5, 5)]
    assert len(r.tasks) == 10


def test_bad_model_scores_low_and_records_details():
    suites = load_suites(["json"])
    r = run_quality(FakeBackend(suites, mode="bad"), "m", suites)
    assert r.overall == 0.0 and r.suites[0].passed == 0
    assert r.tasks[0].detail and r.tasks[0].output == "no idea"


def test_thinking_is_disabled_by_default():
    suites = load_suites(["json"], limit=1)
    fb = FakeBackend(suites)
    run_quality(fb, "m", suites)
    assert fb.think_args == [False]


def test_falls_back_when_think_option_is_rejected():
    suites = load_suites(["json"], limit=1)
    fb = FakeBackend(suites, reject_think=True)
    assert run_quality(fb, "m", suites).overall == 1.0
    assert fb.think_args == [False, None]            # retried without the option


def test_progress_callback_reports_each_task():
    suites = load_suites(["json"], limit=2)
    seen = []
    run_quality(FakeBackend(suites), "m", suites, on_progress=seen.append)
    assert seen == ["json 1/2", "json 2/2"]


class CutOffBackend:
    """Always returns an empty answer that stopped because of the token limit."""
    def generate(self, model, prompt, *, think=None, **kw):
        return GenerationResult(model, "<think>still thinking...", 1, 512, 1, 0, 0, 1, 0.1, "length")


def test_token_limit_is_flagged_and_empty_answer_explained():
    suites = load_suites(["json"], limit=2)
    r = run_quality(CutOffBackend(), "m", suites)
    assert all(t.truncated and t.score == 0.0 for t in r.tasks)
    assert "empty answer" in r.tasks[0].detail and "hit token limit" in r.tasks[0].detail


def test_normal_finish_is_not_flagged():
    suites = load_suites(["json"], limit=1)
    r = run_quality(FakeBackend(suites), "m", suites)
    assert r.tasks[0].truncated is False
