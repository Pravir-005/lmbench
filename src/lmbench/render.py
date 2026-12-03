"""Report rendering: the same rows go to the terminal, Markdown and HTML."""
from __future__ import annotations

from html import escape

from rich.table import Table

from .scoring import Profile, Ranked


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x * 100:.0f}%"


def ranking_rows(ranked: list[Ranked]) -> tuple[list[str], list[list[str]]]:
    headers = ["#", "Model", "Score", "Quality", "tok/s", "Loaded GB", "Offload", "Notes"]
    rows = []
    for i, r in enumerate(ranked, 1):
        rows.append([
            str(i), r.model,
            "-" if r.score is None else f"{r.score * 100:.0f}",
            _pct(r.quality),
            "-" if r.tps is None else f"{r.tps:.1f}",
            "-" if r.footprint_gb is None else f"{r.footprint_gb:.1f}",
            "-" if r.offload_pct is None else f"{r.offload_pct:.0f}%",
            "; ".join(r.notes),
        ])
    return headers, rows


def context_rows(entries: dict[str, dict]) -> tuple[list[str], list[list[str]]] | None:
    """tok/s (and CPU offload) at each tested context size, one row per model."""
    have = {m: e["context"] for m, e in entries.items() if e.get("context")}
    if not have:
        return None
    sizes = sorted({p["ctx"] for pts in have.values() for p in pts})
    headers = ["Model", *[f"{s} ctx" for s in sizes]]
    rows = []
    for model, pts in have.items():
        by_ctx = {p["ctx"]: p for p in pts}
        cells = []
        for s in sizes:
            p = by_ctx.get(s)
            if p is None:
                cells.append("-")
            elif p.get("error"):
                cells.append("failed")
            else:
                off = p.get("offload_pct")
                cells.append(f"{p['gen_tps']:.1f}" + (f" ({off:.0f}% off)" if off else ""))
        rows.append([model, *cells])
    return headers, rows


def to_rich(title: str, headers: list[str], rows: list[list[str]]) -> Table:
    t = Table(title=title)
    for h in headers:
        t.add_column(h)
    for r in rows:
        t.add_row(*r)
    return t


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(c.replace("|", "\\|") for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _html_table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _hardware_line(hw: dict) -> str:
    if not hw:
        return ""
    gpus = ", ".join(f"{g['name']} ({g['vram_total_gb']} GB VRAM)" for g in hw.get("gpus", [])) or "no NVIDIA GPU"
    return f"{hw.get('cpu', '?')} | {hw.get('ram_total_gb', '?')} GB RAM | {gpus}"


def to_markdown(ranked: list[Ranked], profile: Profile, hardware: dict, entries: dict[str, dict]) -> str:
    out = [f"# lmbench results ({profile.name} profile)", ""]
    if hardware:
        out += [f"**Hardware:** {_hardware_line(hardware)}", ""]
    out += [_markdown_table(*ranking_rows(ranked)), ""]
    ctx = context_rows(entries)
    if ctx:
        out += ["## Generation speed by context size (tok/s)", "", _markdown_table(*ctx), ""]
    return "\n".join(out)


def to_html(ranked: list[Ranked], profile: Profile, hardware: dict, entries: dict[str, dict]) -> str:
    parts = [f"<h1>lmbench results ({escape(profile.name)} profile)</h1>"]
    if hardware:
        parts.append(f"<p><b>Hardware:</b> {escape(_hardware_line(hardware))}</p>")
    parts.append(_html_table(*ranking_rows(ranked)))
    ctx = context_rows(entries)
    if ctx:
        parts += ["<h2>Generation speed by context size (tok/s)</h2>", _html_table(*ctx)]
    style = ("body{font-family:system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem}"
             "table{border-collapse:collapse;margin:1rem 0}th,td{border:1px solid #ccc;padding:.35rem .6rem;text-align:left}"
             "th{background:#1F3864;color:#fff}")
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>lmbench results</title>"
            f"<style>{style}</style></head><body>{''.join(parts)}</body></html>")
