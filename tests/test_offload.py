from lmbench.bench.offload import GIB, offload_info


def ps(name, size_gb, vram_gb):
    return {"name": name, "model": name, "size": int(size_gb * GIB), "size_vram": int(vram_gb * GIB)}


def test_partial_offload_percentage():
    info = offload_info([ps("qwen2.5:7b", 8, 6)], "qwen2.5:7b")
    assert info.total_gb == 8.0 and info.vram_gb == 6.0 and info.offload_pct == 25.0


def test_fully_on_gpu_is_zero():
    assert offload_info([ps("m:latest", 3, 3)], "m").offload_pct == 0.0


def test_cpu_only_is_100():
    assert offload_info([ps("m:latest", 3, 0)], "m:latest").offload_pct == 100.0


def test_latest_tag_is_normalised_both_ways():
    assert offload_info([ps("m", 2, 1)], "m:latest") is not None
    assert offload_info([ps("m:latest", 2, 1)], "m") is not None


def test_not_loaded_returns_none():
    assert offload_info([ps("other:1b", 2, 1)], "m") is None
    assert offload_info([], "m") is None
