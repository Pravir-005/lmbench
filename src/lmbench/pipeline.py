"""One-command benchmark of a single model: speed + memory + offload, then context sweep and quality."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict

from .backends.base import Backend
from .bench.context import run_context_test
from .bench.memory import MemorySampler
from .bench.offload import offload_info
from .bench.speed import run_speed_test
from .quality.runner import run_quality
from .quality.suites import Task


def benchmark_model(backend: Backend, model: str, *, runs: int = 3, num_predict: int = 128,
                    ctx_sizes: list[int] | None = None, suites: dict[str, list[Task]] | None = None,
                    quality_tokens: int = 1024,
                    on_progress: Callable[[str], None] | None = None) -> dict:
    """Returns one result entry in the same shape the separate speed / context / quality commands save."""
    say = on_progress or (lambda _msg: None)
    entry: dict = {"model": model}
    backend.unload(model)  # make sure the model is not already loaded, so we can measure cold load time
    with MemorySampler() as mem:
        s = run_speed_test(backend, model, runs=runs, num_predict=num_predict,
                           on_progress=lambda m: say(f"speed: {m}"))
    off = offload_info(backend.running(), model)    # while the model is still loaded
    backend.unload(model)
    entry.update(speed=asdict(s), memory=asdict(mem.result), offload=asdict(off) if off else None)

    if ctx_sizes:
        points = run_context_test(backend, model, ctx_sizes, on_progress=lambda m: say(f"context: {m}"))
        backend.unload(model)
        entry["context"] = [asdict(p) for p in points]

    if suites:
        r = run_quality(backend, model, suites, num_predict=quality_tokens,
                        on_progress=lambda m: say(f"quality: {m}"))
        backend.unload(model)
        entry["quality"] = {"overall": r.overall, "seconds": r.seconds,
                            "suites": {x.suite: asdict(x) for x in r.suites},
                            "tasks": [asdict(x) for x in r.tasks]}
    return entry
