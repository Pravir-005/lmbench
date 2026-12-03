import threading

from lmbench.bench.memory import GIB, MemorySampler


class Seq:
    """Returns the given values in order, then repeats the last one."""
    def __init__(self, values):
        self.values = list(values)
        self.lock = threading.Lock()

    def __call__(self):
        with self.lock:
            return self.values.pop(0) if len(self.values) > 1 else self.values[0]


def test_peak_ram_is_the_maximum_seen():
    with MemorySampler(interval=0.01, ram_reader=Seq([1 * GIB, 5 * GIB, 2 * GIB]),
                       vram_reader=lambda: None) as m:
        pass
    assert m.result.peak_ram_gb == 5.0
    assert m.result.peak_vram_gb is None


def test_vram_is_peak_minus_baseline():
    # first call = baseline (2 GB), then readings rise to 5 GB and fall back
    with MemorySampler(interval=0.01, ram_reader=lambda: 0,
                       vram_reader=Seq([2 * GIB, 2 * GIB, 5 * GIB, 3 * GIB])) as m:
        pass
    assert m.result.peak_vram_gb == 3.0
    assert m.result.peak_ram_gb is None      # 0 bytes means "no Ollama process visible"


def test_vram_never_negative():
    with MemorySampler(interval=0.01, ram_reader=lambda: 1, vram_reader=Seq([4 * GIB, 1 * GIB])) as m:
        pass
    assert m.result.peak_vram_gb == 0.0


def test_samples_counted():
    with MemorySampler(interval=0.01, ram_reader=lambda: 1, vram_reader=lambda: None) as m:
        pass
    assert m.result.samples >= 2             # one at start, one at stop
