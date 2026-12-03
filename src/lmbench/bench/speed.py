from __future__ import annotations

import statistics
from dataclasses import dataclass

from ..backends.base import Backend, GenerationResult

# Fixed prompt so every model does the same work (reproducibility).
DEFAULT_PROMPT = (
    "Explain, in plain language, how a hash table works and why lookups are "
    "usually fast. Include a short example."
)


@dataclass(frozen=True)
class SpeedSample:
    gen_tps: float            # eval_count / eval_duration
    prompt_tps: float | None  # None if the prompt was cached
    ttft_s: float | None
    load_s: float
    output_tokens: int
    prompt_tokens: int


@dataclass(frozen=True)
class SpeedSummary:
    model: str
    runs: int
    gen_tps_median: float
    gen_tps_min: float
    gen_tps_max: float
    prompt_tps_median: float | None
    ttft_s_median: float | None
    load_s_cold: float
    output_tokens: int


def sample_from_result(r: GenerationResult) -> SpeedSample:
    gen_tps = r.output_tokens / r.eval_s if r.eval_s > 0 else 0.0
    # Ollama can report prompt_eval_count/duration as 0 when the prompt is cached.
    prompt_tps = r.prompt_tokens / r.prompt_eval_s if r.prompt_eval_s > 0 and r.prompt_tokens else None
    return SpeedSample(gen_tps, prompt_tps, r.ttft_s, r.load_s, r.output_tokens, r.prompt_tokens)


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def summarize(model: str, samples: list[SpeedSample], cold_load_s: float) -> SpeedSummary:
    tps = [s.gen_tps for s in samples]
    return SpeedSummary(
        model=model,
        runs=len(samples),
        gen_tps_median=statistics.median(tps),
        gen_tps_min=min(tps),
        gen_tps_max=max(tps),
        prompt_tps_median=_median([s.prompt_tps for s in samples if s.prompt_tps]),
        ttft_s_median=_median([s.ttft_s for s in samples if s.ttft_s is not None]),
        load_s_cold=cold_load_s,
        output_tokens=samples[-1].output_tokens,
    )


def run_speed_test(backend: Backend, model: str, *, runs: int = 3, prompt: str = DEFAULT_PROMPT,
                   num_predict: int = 128, num_ctx: int | None = None, seed: int = 42,
                   on_progress=None) -> SpeedSummary:
    kwargs = dict(num_ctx=num_ctx, num_predict=num_predict, seed=seed)
    if on_progress:
        on_progress("warm-up")
    warm = backend.generate(model, prompt, **kwargs)
    samples = []
    for i in range(runs):
        if on_progress:
            on_progress(f"run {i + 1}/{runs}")
        samples.append(sample_from_result(backend.generate(model, prompt, **kwargs)))
    return summarize(model, samples, cold_load_s=warm.load_s)
