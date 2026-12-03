"""Small parsers for ORCA/ASE driver outputs and ORCA logs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


ORCA_ERROR_MARKERS = (
    "ORCA finished by error termination",
    "SCF NOT CONVERGED",
    "SCF failed",
    "Error termination",
    "aborting the run",
    "not enough memory",
)


def read_json(path: str | Path) -> dict[str, Any]:
    """Read a structured JSON output file."""

    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    """Read a CSV output file as dictionaries."""

    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def extract_orca_error_lines(log_path: str | Path, *, context: int = 2) -> list[str]:
    """Return ORCA log lines around common failure markers."""

    lines = Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()
    selected: list[str] = []
    for index, line in enumerate(lines):
        if any(marker.lower() in line.lower() for marker in ORCA_ERROR_MARKERS):
            start = max(0, index - context)
            stop = min(len(lines), index + context + 1)
            selected.extend(lines[start:stop])
            selected.append("")
    return selected


def require_structured_success(summary: dict[str, Any], *, force_key: str | None = None) -> None:
    """Raise when a driver summary does not show successful scientific completion."""

    if not summary.get("converged", False):
        raise ValueError("Driver summary does not report convergence")
    if force_key is not None and force_key in summary and summary[force_key] is None:
        raise ValueError(f"Driver summary is missing {force_key}")
