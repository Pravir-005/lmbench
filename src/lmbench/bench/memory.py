"""Peak RAM / VRAM sampling while a benchmark runs."""
from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass

import psutil

GIB = 1024 ** 3


def ollama_ram_bytes(prefix: str = "ollama") -> int:
    """Total resident memory (RSS) of all processes whose name starts with `prefix`.

    Ollama runs the model in a child process that is also called "ollama", so summing
    them captures the model's CPU-side memory. Returns 0 if none are visible
    (for example when Ollama runs inside Docker).
    """
    total = 0
    for p in psutil.process_iter(["name", "memory_info"]):
        try:
            name = (p.info.get("name") or "").lower()
            mem = p.info.get("memory_info")
            if name.startswith(prefix) and mem is not None:
                total += mem.rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return total


class GpuMemoryReader:
    """Reads used VRAM of one NVIDIA GPU through NVML. `available` is False without one."""

    def __init__(self, index: int = 0) -> None:
        self._nvml = None
        self._handle = None
        try:
            import pynvml  # provided by the nvidia-ml-py package
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            self._nvml = pynvml
        except Exception:
            self._handle = None

    @property
    def available(self) -> bool:
        return self._handle is not None

    def used_bytes(self) -> int | None:
        if not self.available:
            return None
        try:
            return int(self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used)
        except Exception:
            return None

    def close(self) -> None:
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = self._handle = None


@dataclass(frozen=True)
class MemoryPeak:
    peak_ram_gb: float | None    # peak Ollama RSS; None if no Ollama process was visible
    peak_vram_gb: float | None   # peak GPU memory used minus the baseline before the run
    samples: int


class MemorySampler:
    """Context manager: polls RAM and VRAM in a background thread and keeps the peaks.

    Readers are injectable so tests can run without Ollama or a GPU.
    """

    def __init__(self, interval: float = 0.2,
                 ram_reader: Callable[[], int] | None = None,
                 vram_reader: Callable[[], int | None] | None = None) -> None:
        self.interval = interval
        self._ram = ram_reader or ollama_ram_bytes
        self._gpu: GpuMemoryReader | None = None
        if vram_reader is None:
            self._gpu = GpuMemoryReader()
            vram_reader = self._gpu.used_bytes
        self._vram = vram_reader
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._baseline_vram: int | None = None
        self._peak_ram = 0
        self._peak_vram: int | None = None
        self._samples = 0
        self.result: MemoryPeak | None = None

    def _sample(self) -> None:
        self._peak_ram = max(self._peak_ram, self._ram())
        v = self._vram()
        if v is not None:
            self._peak_vram = v if self._peak_vram is None else max(self._peak_vram, v)
        self._samples += 1

    def start(self) -> None:
        self._baseline_vram = self._vram()   # what the desktop etc. already uses
        self._sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def stop(self) -> MemoryPeak:
        self._stop.set()
        if self._thread:
            self._thread.join()
        self._sample()                       # one last reading
        if self._gpu:
            self._gpu.close()
        vram = None
        if self._baseline_vram is not None and self._peak_vram is not None:
            vram = round(max(0, self._peak_vram - self._baseline_vram) / GIB, 2)
        self.result = MemoryPeak(
            peak_ram_gb=round(self._peak_ram / GIB, 2) if self._peak_ram > 0 else None,
            peak_vram_gb=vram,
            samples=self._samples,
        )
        return self.result

    def __enter__(self) -> MemorySampler:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
