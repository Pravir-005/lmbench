from __future__ import annotations

import os
import platform
from dataclasses import asdict, dataclass

import psutil

GIB = 1024 ** 3


@dataclass
class GpuInfo:
    name: str
    vram_total_gb: float


@dataclass
class HardwareInfo:
    os: str
    cpu: str
    cpu_cores_physical: int | None
    cpu_threads: int | None
    ram_total_gb: float
    gpus: list[GpuInfo]

    def to_dict(self) -> dict:
        return asdict(self)


def _cpu_name() -> str:
    try:  # Linux: the nicest human-readable name
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def _detect_gpus() -> list[GpuInfo]:
    try:
        import pynvml
        pynvml.nvmlInit()
    except Exception:
        return []  # no NVIDIA driver / no GPU
    gpus: list[GpuInfo] = []
    try:
        for i in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(h)
            if isinstance(name, bytes):
                name = name.decode()
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            gpus.append(GpuInfo(name=name, vram_total_gb=round(mem.total / GIB, 2)))
    except Exception:
        pass
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
    return gpus


def detect_hardware() -> HardwareInfo:
    return HardwareInfo(
        os=f"{platform.system()} {platform.release()}",
        cpu=_cpu_name(),
        cpu_cores_physical=psutil.cpu_count(logical=False),
        cpu_threads=os.cpu_count(),
        ram_total_gb=round(psutil.virtual_memory().total / GIB, 2),
        gpus=_detect_gpus(),
    )
