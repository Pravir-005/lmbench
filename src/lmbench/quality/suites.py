"""Loads the task suites (JSON files in the suites/ folder)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files

SUITE_NAMES = ["coding", "json", "reasoning", "instruct", "summarize"]


@dataclass(frozen=True)
class Task:
    id: str
    suite: str
    prompt: str
    grader: str
    spec: dict


def load_suites(names: list[str] | None = None, limit: int | None = None) -> dict[str, list[Task]]:
    names = names or SUITE_NAMES
    unknown = [n for n in names if n not in SUITE_NAMES]
    if unknown:
        raise ValueError(f"unknown suite(s): {', '.join(unknown)}. Choose from: {', '.join(SUITE_NAMES)}")
    folder = files("lmbench.quality").joinpath("suites")
    out: dict[str, list[Task]] = {}
    for name in names:
        data = json.loads(folder.joinpath(f"{name}.json").read_text(encoding="utf-8"))
        tasks = [Task(t["id"], name, t["prompt"], t["grader"], t["spec"]) for t in data["tasks"]]
        out[name] = tasks[:limit] if limit else tasks
    return out
