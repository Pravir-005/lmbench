"""Turns raw measurements into one comparable score, and answers recommendation queries.

For every model:
    quality_score = weighted mean of the suite scores              (0..1)
    speed_score   = min(1, tokens_per_sec / target_tokens_per_sec) (0..1)
    memory_score  = 1 - footprint / budget, clamped                (0..1)
    score         = weighted mean of the scores that exist, using the profile's weights
    gate          = min(1, quality / QUALITY_FLOOR): below the floor, the score shrinks in proportion,
                    so a fast, small model that gets most tasks wrong cannot win on speed alone

A model with missing data (for example no quality run) is still ranked: the weights of the
missing parts are dropped and the rest are renormalised, and a note says what was missing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

QUALITY_FLOOR = 0.60   # quality at or above this is not penalised


@dataclass(frozen=True)
class Profile:
    name: str
    description: str
    w_quality: float
    w_speed: float
    w_memory: float
    suite_weights: dict[str, float] = field(default_factory=dict)   # empty = every suite counts equally


PROFILES: dict[str, Profile] = {p.name: p for p in [
    Profile("balanced", "General recommendation", 0.50, 0.30, 0.20),
    Profile("coding", "Code assistants and review", 0.65, 0.25, 0.10,
            {"coding": 0.50, "json": 0.10, "reasoning": 0.20, "instruct": 0.10, "summarize": 0.10}),
    Profile("interactive", "Chat where latency matters", 0.35, 0.50, 0.15),
    Profile("tight-memory", "Small VRAM or shared machines", 0.40, 0.20, 0.40),
]}


@dataclass(frozen=True)
class Ranked:
    model: str
    score: float | None          # 0..1, None if there was nothing to score
    quality: float | None
    speed: float | None
    memory: float | None
    tps: float | None            # measured tokens per second
    footprint_gb: float | None   # model + KV cache as loaded
    ram_gb: float | None         # peak RAM used by Ollama
    offload_pct: float | None
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Constraints:
    max_vram: float | None = None      # model must fit entirely in this much VRAM (GB)
    max_ram: float | None = None       # peak RAM limit (GB)
    min_tps: float | None = None       # minimum tokens per second
    min_quality: float | None = None   # minimum quality, 0..1


def quality_score(entry: dict, profile: Profile) -> float | None:
    suites = ((entry.get("quality") or {}).get("suites")) or {}
    if not suites:
        return None
    w = {n: (profile.suite_weights.get(n, 0.0) if profile.suite_weights else 1.0) for n in suites}
    total = sum(w.values())
    if total == 0:                                   # none of this profile's suites were run
        w, total = {n: 1.0 for n in suites}, float(len(suites))
    return sum(w[n] * suites[n]["score"] for n in suites) / total


def footprint_gb(entry: dict) -> float | None:
    off = entry.get("offload")
    if off and off.get("total_gb"):
        return off["total_gb"]
    mem = entry.get("memory") or {}
    return mem.get("peak_vram_gb") if mem.get("peak_vram_gb") else mem.get("peak_ram_gb")


def default_budget(hardware: dict, max_vram: float | None = None) -> float | None:
    """Memory the model is compared against: your VRAM limit, else the GPU's VRAM, else total RAM."""
    if max_vram:
        return max_vram
    gpus = hardware.get("gpus") or []
    if gpus:
        return gpus[0].get("vram_total_gb")
    return hardware.get("ram_total_gb")


def score_entry(entry: dict, profile: Profile, *, target_tps: float = 30.0,
                budget_gb: float | None = None, quality_floor: float = QUALITY_FLOOR) -> Ranked:
    notes: list[str] = []
    q = quality_score(entry, profile)
    if q is None:
        notes.append("no quality data")
    elif sum(t.get("truncated", False) for t in (entry["quality"].get("tasks") or [])):
        notes.append("quality is a lower bound (answers hit the token limit)")

    tps = (entry.get("speed") or {}).get("gen_tps_median")
    speed = min(1.0, tps / target_tps) if tps is not None and target_tps > 0 else None
    if speed is None:
        notes.append("no speed data")

    fp = footprint_gb(entry)
    memory = max(0.0, min(1.0, 1 - fp / budget_gb)) if fp is not None and budget_gb else None
    if memory is None:
        notes.append("no memory data")

    parts = [(profile.w_quality, q), (profile.w_speed, speed), (profile.w_memory, memory)]
    present = [(w, v) for w, v in parts if v is not None]
    score = sum(w * v for w, v in present) / sum(w for w, _ in present) if present else None
    if score is not None and q is not None and q < quality_floor:
        score *= q / quality_floor
        notes.append(f"score reduced: quality below {quality_floor * 100:.0f}%")

    off = entry.get("offload") or {}
    return Ranked(entry["model"], score, q, speed, memory, tps, fp,
                  (entry.get("memory") or {}).get("peak_ram_gb"), off.get("offload_pct"), tuple(notes))


def rank(entries: dict[str, dict], profile: Profile, *, target_tps: float = 30.0,
         budget_gb: float | None = None) -> list[Ranked]:
    ranked = [score_entry(e, profile, target_tps=target_tps, budget_gb=budget_gb) for e in entries.values()]
    return sorted(ranked, key=lambda r: (r.score is None, -(r.score or 0.0), r.model))


def violations(r: Ranked, c: Constraints) -> list[str]:
    """Why a model does not meet the constraints (empty list = it does)."""
    out: list[str] = []
    if c.max_vram is not None:
        if r.footprint_gb is None:
            out.append("no memory data to check --max-vram")
        elif r.footprint_gb > c.max_vram:
            out.append(f"needs {r.footprint_gb:.1f} GB to fit entirely in VRAM (limit {c.max_vram:g} GB)")
    if c.max_ram is not None:
        if r.ram_gb is None:
            out.append("no RAM data to check --max-ram")
        elif r.ram_gb > c.max_ram:
            out.append(f"uses {r.ram_gb:.1f} GB RAM (limit {c.max_ram:g} GB)")
    if c.min_tps is not None:
        if r.tps is None:
            out.append("no speed data to check --min-tps")
        elif r.tps < c.min_tps:
            out.append(f"runs at {r.tps:.1f} tok/s (minimum {c.min_tps:g})")
    if c.min_quality is not None:
        if r.quality is None:
            out.append("no quality data to check --min-quality")
        elif r.quality < c.min_quality:
            out.append(f"quality {r.quality * 100:.0f}% (minimum {c.min_quality * 100:.0f}%)")
    return out


def recommend(ranked: list[Ranked], c: Constraints) -> tuple[list[Ranked], list[tuple[Ranked, list[str]]]]:
    """Split the ranking into models that meet the constraints and models that do not (with reasons)."""
    eligible, rejected = [], []
    for r in ranked:
        why = violations(r, c)
        if not why and r.score is None:
            why = ["no data to score"]
        (rejected.append((r, why)) if why else eligible.append(r))
    return eligible, rejected


def explain(r: Ranked) -> str:
    """One sentence citing the measured numbers."""
    bits = []
    if r.quality is not None:
        bits.append(f"quality {r.quality * 100:.0f}%")
    if r.tps is not None:
        bits.append(f"{r.tps:.1f} tok/s")
    if r.footprint_gb is not None:
        bits.append(f"{r.footprint_gb:.1f} GB loaded")
    if r.offload_pct is not None:
        bits.append("fully on the GPU" if r.offload_pct < 1 else f"{r.offload_pct:.0f}% offloaded to the CPU")
    score = f"{r.score * 100:.0f}/100" if r.score is not None else "unscored"
    return f"{r.model} scores {score} ({', '.join(bits)})."
