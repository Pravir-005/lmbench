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