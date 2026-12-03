"""Runs quality suites against a model and aggregates the scores."""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from ..backends.base import Backend, BackendError, GenerationResult
from .graders import grade_task, strip_think
from .suites import Task


@dataclass(frozen=True)
class TaskResult:
    task_id: str
    suite: str
    score: float
    detail: str
    output: str        # first 400 characters of the model's answer, for debugging
    seconds: float
    truncated: bool = False   # the model hit the token limit (answer may be cut off)


@dataclass(frozen=True)
class SuiteScore:
    suite: str
    score: float       # mean task score, 0..1
    passed: int        # tasks with a perfect score
    total: int


@dataclass(frozen=True)
class QualityResult:
    model: str
    overall: float     # mean of the suite scores
    seconds: float
    suites: list[SuiteScore]
    tasks: list[TaskResult]


def _generate(backend: Backend, model: str, prompt: str, num_predict: int) -> GenerationResult:
    kwargs = dict(num_predict=num_predict, temperature=0.0, seed=42)
    try:
        # think=False skips the (slow) thinking phase of reasoning models such as Qwen3.
        return backend.generate(model, prompt, think=False, **kwargs)
    except BackendError as e:
        if "think" in str(e).lower():        # model/server does not know the 'think' option
            return backend.generate(model, prompt, **kwargs)
        raise


def run_quality(backend: Backend, model: str, suites: dict[str, list[Task]], *, num_predict: int = 1024,
                on_progress: Callable[[str], None] | None = None) -> QualityResult:
    start = time.perf_counter()
    results: list[TaskResult] = []
    scores: list[SuiteScore] = []
    for name, tasks in suites.items():
        suite_results = []
        for i, task in enumerate(tasks, 1):
            if on_progress:
                on_progress(f"{name} {i}/{len(tasks)}")
            t0 = time.perf_counter()
            res = _generate(backend, model, task.prompt, num_predict)
            grade = grade_task(task.grader, task.spec, res.text)
            cut = res.done_reason == "length"
            detail = grade.detail + (" [hit token limit]" if cut and grade.score < 1.0 else "")
            suite_results.append(TaskResult(task.id, name, grade.score, detail,
                                            strip_think(res.text)[:400], round(time.perf_counter() - t0, 2), cut))
        results += suite_results
        mean = sum(r.score for r in suite_results) / len(suite_results)
        scores.append(SuiteScore(name, mean, sum(r.score >= 1.0 for r in suite_results), len(suite_results)))
    overall = sum(s.score for s in scores) / len(scores) if scores else 0.0
    return QualityResult(model, overall, round(time.perf_counter() - start, 1), scores, results)
