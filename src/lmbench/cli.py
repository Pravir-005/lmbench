from __future__ import annotations

import json as jsonlib
from dataclasses import asdict
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .backends.base import BackendError
from .backends.ollama import DEFAULT_URL, OllamaBackend
from .bench.context import run_context_test
from .bench.memory import MemorySampler
from .bench.offload import offload_info
from .bench.speed import run_speed_test
from .hardware import detect_hardware
from .pipeline import benchmark_model
from .quality.runner import run_quality
from .quality.suites import SUITE_NAMES, load_suites
from .render import context_rows, ranking_rows, to_html, to_markdown, to_rich
from .results import build_report, load_results, save_report
from .scoring import PROFILES, Constraints, default_budget, explain, rank
from .scoring import recommend as select_models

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


def _fmt(value, spec: str = "", suffix: str = "") -> str:
    """Format a number, or '-' when the measurement is not available."""
    return "-" if value is None else f"{value:{spec}}{suffix}"


def _save(output: Path | None, backend: OllamaBackend, results: list[dict]) -> None:
    if output:
        report = build_report(detect_hardware(), "ollama", backend.version(), results)
        console.print(f"[green]Saved results to {save_report(report, output)}[/green]")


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
    output: Path = typer.Option(None, "--output", "-o", help="Save results as JSON."),
) -> None:
    """Measure tokens/sec, time to first token, memory use and CPU offload."""
    backend = OllamaBackend(url)
    results: list[dict] = []
    try:
        targets = model or [m.name for m in backend.list_models()]
        if not targets:
            console.print("No models found. Try: ollama pull qwen2.5:7b")
            raise typer.Exit(1)
        t = Table(title=f"Speed ({runs} runs, {num_predict} tokens, median)")
        for col in ("Model", "tok/s", "range", "TTFT (s)", "cold load (s)", "RAM (GB)", "VRAM (GB)", "offload"):
            t.add_column(col)
        for name in targets:
            backend.unload(name)  # load the model once before timing, so we can measure cold load time
            with console.status(f"{name}: starting") as status, MemorySampler() as mem:
                s = run_speed_test(backend, name, runs=runs, num_predict=num_predict, num_ctx=ctx,
                                   on_progress=lambda msg, n=name: status.update(f"{n}: {msg}"))
            off = offload_info(backend.running(), name)   # must happen while the model is loaded
            backend.unload(name)                          # free memory before the next model
            t.add_row(name, f"{s.gen_tps_median:.1f}", f"{s.gen_tps_min:.1f}-{s.gen_tps_max:.1f}",
                      _fmt(s.ttft_s_median, ".2f"), f"{s.load_s_cold:.1f}",
                      _fmt(mem.result.peak_ram_gb), _fmt(mem.result.peak_vram_gb),
                      _fmt(off.offload_pct if off else None, ".0f", "%"))
            results.append({"model": name, "speed": asdict(s), "memory": asdict(mem.result),
                            "offload": asdict(off) if off else None})
        console.print(t)
        _save(output, backend, results)
    except BackendError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)


@app.command()
def context(
    model: str = typer.Option(..., "--model", "-m", help="Model to test."),
    sizes: str = typer.Option("1024,2048,4096,8192", "--sizes", help="Comma-separated context sizes."),
    runs: int = typer.Option(2, help="Timed runs per context size (a warm-up run is added)."),
    num_predict: int = typer.Option(64, help="Tokens to generate per run."),
    url: str = typer.Option(DEFAULT_URL, help="Ollama base URL."),
    output: Path = typer.Option(None, "--output", "-o", help="Save results as JSON."),
) -> None:
    """Measure how speed and memory change as the context window grows."""
    try:
        ctx_sizes = [int(x) for x in sizes.split(",") if x.strip()]
    except ValueError:
        raise typer.BadParameter("use whole numbers separated by commas, e.g. 1024,4096,8192", param_hint="--sizes")
    if not ctx_sizes or min(ctx_sizes) < 256:
        raise typer.BadParameter("give at least one size, each 256 or more", param_hint="--sizes")

    backend = OllamaBackend(url)
    try:
        with console.status(f"{model}: starting") as status:
            points = run_context_test(backend, model, ctx_sizes, runs=runs, num_predict=num_predict,
                                      on_progress=lambda msg: status.update(f"{model}: {msg}"))
        backend.unload(model)
    except BackendError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)

    t = Table(title=f"Context scaling: {model} ({runs} runs, median)")
    for col in ("Context", "Prompt tok", "tok/s", "Prompt tok/s", "TTFT (s)", "RAM (GB)", "VRAM (GB)", "offload"):
        t.add_column(col)
    for p in points:
        if p.error:
            t.add_row(str(p.ctx), f"[red]failed: {p.error[:60]}[/red]", "", "", "", "", "", "")
            continue
        t.add_row(str(p.ctx), _fmt(p.prompt_tokens), _fmt(p.gen_tps, ".1f"), _fmt(p.prompt_tps, ".0f"),
                  _fmt(p.ttft_s, ".2f"), _fmt(p.peak_ram_gb), _fmt(p.peak_vram_gb),
                  _fmt(p.offload_pct, ".0f", "%"))
    console.print(t)

    ok = [p for p in points if not p.error and p.gen_tps]
    if len(ok) >= 2 and ok[0].gen_tps:
        drop = (1 - ok[-1].gen_tps / ok[0].gen_tps) * 100
        console.print(f"Generation speed at {ok[-1].ctx} context is {drop:.0f}% "
                      f"{'lower' if drop >= 0 else 'higher'} than at {ok[0].ctx}.")
    _save(output, backend, [{"model": model, "context": [asdict(p) for p in points]}])



@app.command()
def quality(
    model: list[str] = typer.Option(None, "--model", "-m", help="Model(s) to test. Default: all installed."),
    suite: str = typer.Option("all", "--suite", "-s", help=f"Comma-separated suites, or 'all': {', '.join(SUITE_NAMES)}."),
    limit: int = typer.Option(None, "--limit", help="Max tasks per suite (use 1-2 for a quick trial)."),
    num_predict: int = typer.Option(1024, help="Max tokens the model may write per task."),
    url: str = typer.Option(DEFAULT_URL, help="Ollama base URL."),
    output: Path = typer.Option(None, "--output", "-o", help="Save results as JSON."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show why tasks were not fully correct."),
) -> None:
    """Score models on small tasks with automatic graders (coding, json, reasoning, ...)."""
    names = SUITE_NAMES if suite == "all" else [s.strip() for s in suite.split(",") if s.strip()]
    try:
        suites = load_suites(names, limit)
    except ValueError as e:
        raise typer.BadParameter(str(e), param_hint="--suite")
    if "coding" in suites:
        console.print("[yellow]Note: the coding suite runs model-generated code on this machine "
                      "(time and memory limited, not network-isolated).[/yellow]")

    backend = OllamaBackend(url)
    try:
        targets = model or [m.name for m in backend.list_models()]
    except BackendError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)
    if not targets:
        console.print("No models found. Try: ollama pull qwen2.5:7b")
        raise typer.Exit(1)

    t = Table(title="Quality (share of tasks answered correctly; partial credit counts)")
    for col in ["Model", *suites.keys(), "overall", "time"]:
        t.add_column(col)
    results: list[dict] = []
    done = []
    for name in targets:
        try:
            with console.status(f"{name}: starting") as status:
                r = run_quality(backend, name, suites, num_predict=num_predict,
                                on_progress=lambda msg, n=name: status.update(f"{n}: {msg}"))
            backend.unload(name)
        except BackendError as e:
            console.print(f"[red]{name}: {e}[/red]")
            continue
        done.append(r)
        t.add_row(name, *[f"{s.score * 100:.0f}%" for s in r.suites], f"{r.overall * 100:.0f}%", f"{r.seconds:.0f}s")
        results.append({"model": name, "quality": {
            "overall": r.overall, "seconds": r.seconds,
            "suites": {s.suite: asdict(s) for s in r.suites}, "tasks": [asdict(x) for x in r.tasks]}})
    console.print(t)
    for r in done:
        cut = sum(x.truncated for x in r.tasks)
        if cut:
            console.print(f"[yellow]{r.model}: {cut} task(s) hit the {num_predict}-token limit, so the score may "
                        f"be too low. Try --num-predict {num_predict * 2}.[/yellow]")

    if verbose:
        for r in done:
            bad = [x for x in r.tasks if x.score < 1.0]
            console.print(f"\n[bold]{r.model}[/bold]: {len(bad)} task(s) not fully correct")
            for x in bad:
                console.print(f"  {x.task_id}: {x.score:.2f}  {x.detail}")
                console.print(f"    [dim]{x.output[:150]!r}[/dim]")
    _save(output, backend, results)


# ----------------------------------------------------------------------------- Phase 4: run / report / recommend
def _profile(name: str):
    if name not in PROFILES:
        raise typer.BadParameter(f"choose one of: {', '.join(PROFILES)}", param_hint="--profile")
    return PROFILES[name]


def _load(files: list[Path]):
    try:
        hardware, entries, warnings = load_results(files)
    except ValueError as e:
        raise typer.BadParameter(str(e))
    for w in warnings:
        console.print(f"[yellow]{w}[/yellow]")
    return hardware, entries


def _show_ranking(entries: dict, hardware: dict, profile, target_tps: float, max_vram: float | None):
    ranked = rank(entries, profile, target_tps=target_tps, budget_gb=default_budget(hardware, max_vram))
    console.print(to_rich(f"Ranking ({profile.name}: {profile.description})", *ranking_rows(ranked)))
    ctx = context_rows(entries)
    if ctx:
        console.print(to_rich("Generation speed by context size (tok/s; % = share offloaded to CPU)", *ctx))
    return ranked


@app.command()
def run(
    model: list[str] = typer.Option(None, "--model", "-m", help="Model(s) to test. Default: all installed."),
    runs: int = typer.Option(3, help="Timed speed runs per model."),
    sizes: str = typer.Option("1024,4096", "--sizes", help="Context sizes for the context test."),
    skip_context: bool = typer.Option(False, "--skip-context", help="Skip the context-scaling test."),
    skip_quality: bool = typer.Option(False, "--skip-quality", help="Skip the quality suites."),
    suite: str = typer.Option("all", "--suite", "-s", help="Quality suites to run (comma-separated) or 'all'."),
    limit: int = typer.Option(None, "--limit", help="Max quality tasks per suite."),
    quick: bool = typer.Option(False, "--quick", help="Fast trial: 2 runs, 1 task per suite, small contexts."),
    profile: str = typer.Option("balanced", "--profile", "-p", help=f"Ranking profile: {', '.join(PROFILES)}."),
    target_tps: float = typer.Option(30.0, help="Tokens/sec that counts as full speed score."),
    url: str = typer.Option(DEFAULT_URL, help="Ollama base URL."),
    output: Path = typer.Option(Path("lmbench-results.json"), "--output", "-o", help="Where to save results."),
) -> None:
    """Benchmark every model (speed, memory, context, quality), save the results and rank them."""
    prof = _profile(profile)
    if quick:
        runs, limit, sizes = 2, limit or 1, "1024,2048"
    try:
        ctx_sizes = [] if skip_context else [int(x) for x in sizes.split(",") if x.strip()]
    except ValueError:
        raise typer.BadParameter("use whole numbers separated by commas", param_hint="--sizes")
    if ctx_sizes and min(ctx_sizes) < 256:
        raise typer.BadParameter("each size must be 256 or more", param_hint="--sizes")
    names = SUITE_NAMES if suite == "all" else [s.strip() for s in suite.split(",") if s.strip()]
    try:
        suites = None if skip_quality else load_suites(names, limit)
    except ValueError as e:
        raise typer.BadParameter(str(e), param_hint="--suite")
    if suites and "coding" in suites:
        console.print("[yellow]Note: the coding suite runs model-generated code on this machine "
                      "(time and memory limited, not network-isolated).[/yellow]")

    backend = OllamaBackend(url)
    try:
        targets = model or [m.name for m in backend.list_models()]
    except BackendError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)
    if not targets:
        console.print("No models found. Try: ollama pull qwen2.5:7b")
        raise typer.Exit(1)

    results: list[dict] = []
    for name in targets:
        try:
            with console.status(f"{name}: starting") as status:
                entry = benchmark_model(backend, name, runs=runs, ctx_sizes=ctx_sizes, suites=suites,
                                        on_progress=lambda msg, n=name: status.update(f"{n}: {msg}"))
        except BackendError as e:
            console.print(f"[red]{name}: {e}[/red]")
            continue
        results.append(entry)
        console.print(f"[green]finished[/green] {name}")
    if not results:
        raise typer.Exit(1)

    doc = build_report(detect_hardware(), "ollama", backend.version(), results)
    console.print(f"[green]Saved results to {save_report(doc, output)}[/green]")
    _show_ranking({e["model"]: e for e in results}, doc["hardware"], prof, target_tps, None)


@app.command()
def report(
    files: list[Path] = typer.Argument(..., help="Result files from run / speed / context / quality."),
    profile: str = typer.Option("balanced", "--profile", "-p", help=f"Ranking profile: {', '.join(PROFILES)}."),
    target_tps: float = typer.Option(30.0, help="Tokens/sec that counts as full speed score."),
    max_vram: float = typer.Option(None, help="Memory budget in GB for the memory score (default: your GPU's VRAM)."),
    fmt: str = typer.Option("terminal", "--format", "-f", help="terminal, markdown or html."),
    output: Path = typer.Option(None, "--output", "-o", help="Write markdown/html to this file."),
) -> None:
    """Rank models from saved results. Files for the same model are merged."""
    prof = _profile(profile)
    if fmt not in ("terminal", "markdown", "html"):
        raise typer.BadParameter("choose terminal, markdown or html", param_hint="--format")
    hardware, entries = _load(files)
    if fmt == "terminal":
        _show_ranking(entries, hardware, prof, target_tps, max_vram)
        return
    ranked = rank(entries, prof, target_tps=target_tps, budget_gb=default_budget(hardware, max_vram))
    text = (to_markdown if fmt == "markdown" else to_html)(ranked, prof, hardware, entries)
    if output:
        output.write_text(text)
        console.print(f"[green]Wrote {output}[/green]")
    else:
        typer.echo(text)


@app.command()
def recommend(
    files: list[Path] = typer.Argument(..., help="Result files from run / speed / context / quality."),
    profile: str = typer.Option("balanced", "--profile", "-p", help=f"What matters: {', '.join(PROFILES)}."),
    max_vram: float = typer.Option(None, help="Model must fit entirely in this much VRAM (GB)."),
    max_ram: float = typer.Option(None, help="Peak RAM limit in GB."),
    min_tps: float = typer.Option(None, help="Minimum tokens per second."),
    min_quality: float = typer.Option(None, help="Minimum quality, in percent (for example 80)."),
    target_tps: float = typer.Option(30.0, help="Tokens/sec that counts as full speed score."),
) -> None:
    """Pick the best model for your needs from measured results, and explain why."""
    prof = _profile(profile)
    hardware, entries = _load(files)
    ranked = rank(entries, prof, target_tps=target_tps, budget_gb=default_budget(hardware, max_vram))
    cons = Constraints(max_vram, max_ram, min_tps, None if min_quality is None else min_quality / 100)
    eligible, rejected = select_models(ranked, cons)
    if not eligible:
        console.print("[red]No model meets your constraints.[/red]")
        for r, why in rejected:
            console.print(f"  {r.model}: {'; '.join(why)}")
        raise typer.Exit(1)
    best = eligible[0]
    console.print(f"[bold green]Recommended ({prof.name}):[/bold green] {explain(best)}")
    if best.notes:
        console.print(f"[dim]Note: {'; '.join(best.notes)}[/dim]")
    for r in eligible[1:3]:
        console.print(f"Next: {explain(r)}")
    if rejected:
        console.print("[dim]Ruled out:[/dim]")
        for r, why in rejected:
            console.print(f"[dim]  {r.model}: {'; '.join(why)}[/dim]")
