"""Context scaling: how speed and memory change as the context window grows."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..backends.base import Backend, BackendError
from .memory import MemorySampler
from .offload import offload_info
from .speed import sample_from_result, summarize

FILLER = (
    "The quick brown fox jumps over the lazy dog while the rain falls softly on the quiet town. "
    "Engineers review the design, measure the results and write down what they learned. "
)
TOKENS_PER_WORD = 1.3  # rough; the real count is read back from Ollama


def build_prompt(target_tokens: int, run_id: int) -> str:
    """A prompt of roughly `target_tokens` tokens.

    The run id sits at the START so each prompt differs from the previous one;
    otherwise Ollama's prompt cache would make later runs look unrealistically fast.
    """
    words_needed = max(8, int(target_tokens / TOKENS_PER_WORD))
    base = FILLER.split()
    words = (base * (words_needed // len(base) + 1))[:words_needed]
    return f"[run {run_id}] " + " ".join(words) + "\n\nIn one sentence, what is this text about?"


@dataclass(frozen=True)
class ContextPoint:
    ctx: int
    prompt_tokens: int | None = None
    gen_tps: float | None = None
    prompt_tps: float | None = None
    ttft_s: float | None = None
    peak_ram_gb: float | None = None
    peak_vram_gb: float | None = None
    offload_pct: float | None = None
    error: str | None = None


def run_context_test(backend: Backend, model: str, ctx_sizes: list[int], *, runs: int = 2,
                     num_predict: int = 64, fill_ratio: float = 0.6, seed: int = 42,
                     on_progress: Callable[[str], None] | None = None,
                     sampler_factory: Callable[[], MemorySampler] = MemorySampler) -> list[ContextPoint]:
    points: list[ContextPoint] = []
    for ctx in ctx_sizes:
        if on_progress:
            on_progress(f"ctx {ctx}: loading")
        target = max(16, int(ctx * fill_ratio))
        kwargs = dict(num_ctx=ctx, num_predict=num_predict, seed=seed)
        try:
            backend.unload(model)  # force a fresh load at the new context size
            with sampler_factory() as mem:
                backend.generate(model, build_prompt(target, 0), **kwargs)  # warm-up = load
                samples = []
                for i in range(runs):
                    if on_progress:
                        on_progress(f"ctx {ctx}: run {i + 1}/{runs}")
                    samples.append(sample_from_result(
                        backend.generate(model, build_prompt(target, i + 1), **kwargs)))
            off = offload_info(backend.running(), model)
        except BackendError as e:
            points.append(ContextPoint(ctx=ctx, error=str(e)))
            break  # a bigger context will not fit either
        s = summarize(model, samples, cold_load_s=0.0)
        points.append(ContextPoint(
            ctx=ctx,
            prompt_tokens=samples[-1].prompt_tokens,
            gen_tps=s.gen_tps_median,
            prompt_tps=s.prompt_tps_median,
            ttft_s=s.ttft_s_median,
            peak_ram_gb=mem.result.peak_ram_gb,
            peak_vram_gb=mem.result.peak_vram_gb,
            offload_pct=off.offload_pct if off else None,
        ))
    return points
