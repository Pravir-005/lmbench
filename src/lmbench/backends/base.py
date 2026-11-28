from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

NS = 1_000_000_000  # Ollama reports durations in nanoseconds

class BackendError(RuntimeError):
    """Raised when a backend is unreachable or returns an error."""


@dataclass(frozen=True)
class ModelInfo:
    name: str
    size_bytes: int | None = None
    parameter_size: str | None = None   # e.g. "7.6B"
    quantization: str | None = None     # e.g. "Q4_K_M"
    family: str | None = None


@dataclass(frozen=True)
class GenerationResult:
    """Raw timings for one generation. Durations are in seconds."""
    model: str
    text: str
    prompt_tokens: int
    output_tokens: int
    total_s: float
    load_s: float
    prompt_eval_s: float
    eval_s: float
    ttft_s: float | None   # wall-clock time to first streamed token
    done_reason: str | None = None   # Ollama: 'stop' (finished) or 'length' (hit num_predict)


class Backend(Protocol):
    def list_models(self) -> list[ModelInfo]: ...

    def generate(self, model: str, prompt: str, *, num_ctx: int | None = None,
                num_predict: int = 128, seed: int = 42,
                temperature: float = 0.0, think: bool | None = None) -> GenerationResult: ...
    
    def running(self) -> list[dict]: ... 
    
    def unload(self, model: str) -> None: ...