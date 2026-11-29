"""Build and save the JSON result document."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .hardware import HardwareInfo


def build_report(hardware: HardwareInfo, backend_name: str, backend_version: str | None,
                 results: list[dict]) -> dict:
    return {
        "lmbench_version": __version__,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware": hardware.to_dict(),
        "backend": {"name": backend_name, "version": backend_version},
        "results": results,
    }


def save_report(report: dict, path: str | Path) -> Path:
    p = Path(path)
    p.write_text(json.dumps(report, indent=2) + "\n")
    return p


def load_results(paths: list[str | Path]) -> tuple[dict, dict[str, dict], list[str]]:
    """Read one or more result files (from speed / context / quality / run) and merge them per model.

    Returns (hardware, {model: merged entry}, warnings).
    """
    hardware: dict = {}
    entries: dict[str, dict] = {}
    warnings: list[str] = []
    for p in paths:
        try:
            data = json.loads(Path(p).read_text())
        except (OSError, ValueError) as e:
            raise ValueError(f"{p}: cannot read results ({e})") from e
        if not isinstance(data, dict) or "results" not in data:
            raise ValueError(f"{p}: not an lmbench results file")
        hw = data.get("hardware") or {}
        if hardware and hw and (hw.get("cpu") != hardware.get("cpu") or hw.get("gpus") != hardware.get("gpus")):
            warnings.append(f"{p} was recorded on different hardware than the first file; "
                            "numbers from different machines should not be compared.")
        hardware = hardware or hw
        for item in data["results"]:
            merged = entries.setdefault(item["model"], {"model": item["model"]})
            merged.update({k: v for k, v in item.items() if k != "model"})
    return hardware, entries, warnings