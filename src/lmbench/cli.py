from __future__ import annotations

import json as jsonlib

import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .backends.ollama import DEFAULT_URL, BackendError, OllamaBackend
from .bench.speed import run_speed_test
from .hardware import detect_hardware

app = typer.Typer(help="Benchmark your local LLMs on your own hardware.", no_args_is_help=True)
console = Console()


def _version(value: bool) -> None:
    if value:
        console.print(f"lmbench {__version__}")
        raise typer.Exit()


@app.callback()
def _main(version: bool = typer.Option(False, "--version", callback=_version, is_eager=True,
                                       help="Show version and exit.")) -> None:
    pass


@app.command()
def hardware(as_json: bool = typer.Option(False, "--json", help="Print JSON.")) -> None:
    """Show detected CPU, RAM and GPU."""
    hw = detect_hardware()
    if as_json:
        console.print_json(jsonlib.dumps(hw.to_dict()))
        return
    t = Table(title="Detected hardware", show_header=False)
    t.add_row("OS", hw.os)
    t.add_row("CPU", f"{hw.cpu} ({hw.cpu_cores_physical} cores / {hw.cpu_threads} threads)")
    t.add_row("RAM", f"{hw.ram_total_gb} GB")
    if hw.gpus:
        for i, g in enumerate(hw.gpus):
            t.add_row(f"GPU {i}", f"{g.name} ({g.vram_total_gb} GB VRAM)")
    else:
        t.add_row("GPU", "none detected (NVIDIA only for now)")
    console.print(t)


@app.command()
def models(url: str = typer.Option(DEFAULT_URL, help="Ollama base URL.")) -> None:
    """List models installed in Ollama."""
    try:
        found = OllamaBackend(url).list_models()
    except BackendError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)
    if not found:
        console.print("No models installed. Try: ollama pull qwen2.5:7b")
        return
    t = Table(title="Installed models")
    for col in ("Model", "Params", "Quant", "Size (GB)"):
        t.add_column(col)
    for m in found:
        size = f"{m.size_bytes / 1024**3:.1f}" if m.size_bytes else "?"
        t.add_row(m.name, m.parameter_size or "?", m.quantization or "?", size)
    console.print(t)


@app.command()
def speed(
    model: list[str] = typer.Option(None, "--model", "-m", help="Model(s) to test. Default: all installed."),
    runs: int = typer.Option(3, help="Timed runs per model (a warm-up run is added)."),
    num_predict: int = typer.Option(128, help="Tokens to generate per run."),
    ctx: int = typer.Option(None, help="Context window (num_ctx). Default: Ollama's default."),
    url: str = typer.Option(DEFAULT_URL, help="Ollama base URL."),
) -> None:
    """Measure tokens/sec, time to first token and cold-start load time."""
    backend = OllamaBackend(url)
    try:
        targets = model or [m.name for m in backend.list_models()]
        if not targets:
            console.print("No models found. Try: ollama pull qwen2.5:7b")
            raise typer.Exit(1)
        t = Table(title=f"Speed ({runs} runs, {num_predict} tokens, median)")
        for col in ("Model", "tok/s", "range", "prompt tok/s", "TTFT (s)", "cold load (s)"):
            t.add_column(col)
        for name in targets:
            with console.status(f"{name}: starting") as status:
                s = run_speed_test(backend, name, runs=runs, num_predict=num_predict, num_ctx=ctx,
                                   on_progress=lambda msg, n=name: status.update(f"{n}: {msg}"))
            backend.unload(name)  # free memory before the next model
            t.add_row(name, f"{s.gen_tps_median:.1f}", f"{s.gen_tps_min:.1f}-{s.gen_tps_max:.1f}",
                      f"{s.prompt_tps_median:.0f}" if s.prompt_tps_median else "-",
                      f"{s.ttft_s_median:.2f}" if s.ttft_s_median is not None else "-",
                      f"{s.load_s_cold:.1f}")
        console.print(t)
    except BackendError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)