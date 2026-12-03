"""CPU offload detection from Ollama's /api/ps (what is loaded and how much is in VRAM)."""
from __future__ import annotations

from dataclasses import dataclass

GIB = 1024 ** 3


@dataclass(frozen=True)
class OffloadInfo:
    total_gb: float     # model + KV cache as loaded by Ollama
    vram_gb: float      # part of it resident in GPU memory
    offload_pct: float  # share that lives outside VRAM (runs on CPU / in RAM)


def _norm(name: str) -> str:
    """'qwen2.5' and 'qwen2.5:latest' are the same model."""
    return name if ":" in name else f"{name}:latest"


def offload_info(loaded: list[dict], model: str) -> OffloadInfo | None:
    """Find `model` in the /api/ps list. None if it is not loaded."""
    target = _norm(model)
    for m in loaded:
        names = {_norm(m[k]) for k in ("name", "model") if m.get(k)}
        if target in names:
            size = m.get("size", 0)
            vram = m.get("size_vram", 0)
            if size <= 0:
                return None
            pct = max(0.0, (1 - vram / size) * 100)
            return OffloadInfo(round(size / GIB, 2), round(vram / GIB, 2), round(pct, 1))
    return None
