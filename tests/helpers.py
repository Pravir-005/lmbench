"""Builders for fake result entries, shaped like the files the CLI saves."""
from lmbench.bench.offload import GIB  # noqa: F401  (re-exported for convenience)


def suites_dict(score: float) -> dict:
    return {n: {"suite": n, "score": score, "passed": 0, "total": 5}
            for n in ("coding", "json", "reasoning", "instruct", "summarize")}


def entry(model, *, tps=20.0, total_gb=4.0, vram_gb=4.0, ram_gb=1.0, quality=0.8, truncated=0, ctx=None):
    e = {"model": model}
    if tps is not None:
        e["speed"] = {"gen_tps_median": tps}
        e["memory"] = {"peak_ram_gb": ram_gb, "peak_vram_gb": vram_gb}
        e["offload"] = {"total_gb": total_gb, "vram_gb": vram_gb,
                        "offload_pct": round(max(0, (1 - vram_gb / total_gb)) * 100, 1)}
    if quality is not None:
        e["quality"] = {"overall": quality, "suites": suites_dict(quality),
                        "tasks": [{"truncated": i < truncated} for i in range(5)]}
    if ctx:
        e["context"] = ctx
    return e


HARDWARE = {"cpu": "TestCPU", "cpu_cores_physical": 8, "cpu_threads": 16, "ram_total_gb": 16.0, "os": "Linux",
            "gpus": [{"name": "TestGPU", "vram_total_gb": 4.0}]}
