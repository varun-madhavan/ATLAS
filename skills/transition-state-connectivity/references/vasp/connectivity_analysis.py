"""Deterministic helpers for native VASP IRC connectivity calculations.

The functions are intentionally composable references. They parse the VASP 6.x
VFA eigenvector layout, construct a clean POSCAR with one unstable-mode row per
atom, and summarize the compact ``IRC (A):`` energy records from an IRC OUTCAR.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Sequence


_FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"
_FREQUENCY_RE = re.compile(
    rf"^\s*(\d+)\s+(f/i|f)\s*=\s+{_FLOAT}\s+THz"
    rf".*?\s+({_FLOAT})\s+cm-1",
)
_EIGENVECTOR_ROW_RE = re.compile(
    rf"^\s*({_FLOAT})\s+({_FLOAT})\s+({_FLOAT})\s+"
    rf"({_FLOAT})\s+({_FLOAT})\s+({_FLOAT})\s*$"
)
_IRC_RE = re.compile(rf"IRC\s+\(A\):\s*({_FLOAT})\s+E\(eV\):\s*({_FLOAT})")


def _as_float(value: str) -> float:
    return float(value.replace("D", "E").replace("d", "e"))


def parse_vasp_modes(outcar_path: str | Path) -> list[dict[str, Any]]:
    """Parse VASP's frequency headers and ``X Y Z dx dy dz`` mode blocks."""

    lines = Path(outcar_path).read_text(encoding="utf-8", errors="replace").splitlines()
    modes: list[dict[str, Any]] = []
    for index, line in enumerate(lines):
        header = _FREQUENCY_RE.match(line)
        if header is None:
            continue

        row_start = index + 1
        while row_start < len(lines):
            normalized = " ".join(lines[row_start].split()).lower()
            if normalized == "x y z dx dy dz":
                row_start += 1
                break
            if _FREQUENCY_RE.match(lines[row_start]):
                row_start = len(lines)
                break
            row_start += 1

        displacements: list[list[float]] = []
        row_index = row_start
        while row_index < len(lines):
            row = _EIGENVECTOR_ROW_RE.match(lines[row_index])
            if row is None:
                break
            displacements.append([_as_float(row.group(i)) for i in range(4, 7)])
            row_index += 1

        if displacements:
            modes.append(
                {
                    "mode_index": int(header.group(1)),
                    "frequency_cm_inv": _as_float(header.group(3)),
                    "imaginary": header.group(2) == "f/i",
                    "displacements": displacements,
                }
            )
    return modes


def select_single_imaginary_mode(
    modes: Sequence[dict[str, Any]], *, threshold_cm_inv: float
) -> dict[str, Any]:
    """Return the sole imaginary mode above ``threshold_cm_inv``."""

    significant = [
        mode
        for mode in modes
        if bool(mode["imaginary"])
        and float(mode["frequency_cm_inv"]) >= threshold_cm_inv
    ]
    if len(significant) != 1:
        raise ValueError(
            "Expected exactly one significant imaginary mode, "
            f"found {len(significant)} above {threshold_cm_inv:g} cm^-1."
        )
    return significant[0]


def _parse_poscar_layout(lines: Sequence[str]) -> tuple[int, int, list[list[bool]]]:
    if len(lines) < 8:
        raise ValueError("POSCAR is too short.")

    species_or_counts = lines[5].split()
    if species_or_counts and all(
        token.lstrip("+-").isdigit() for token in species_or_counts
    ):
        counts_index = 5
    else:
        counts_index = 6
    try:
        counts = [int(token) for token in lines[counts_index].split()]
    except ValueError as exc:
        raise ValueError("Could not parse POSCAR atom counts.") from exc
    atom_count = sum(counts)
    if atom_count <= 0:
        raise ValueError("POSCAR contains no atoms.")

    coordinate_type_index = counts_index + 1
    selective = lines[coordinate_type_index].strip().lower().startswith("s")
    if selective:
        coordinate_type_index += 1
    coordinate_start = coordinate_type_index + 1
    coordinate_end = coordinate_start + atom_count
    if len(lines) < coordinate_end:
        raise ValueError("POSCAR ends before all atomic coordinates are present.")

    mobile_mask: list[list[bool]] = []
    for line in lines[coordinate_start:coordinate_end]:
        tokens = line.split()
        if len(tokens) < 3:
            raise ValueError(f"Malformed POSCAR coordinate row: {line!r}")
        if selective:
            if len(tokens) < 6:
                raise ValueError(
                    f"Selective-Dynamics POSCAR row lacks three T/F flags: {line!r}"
                )
            mobile_mask.append([token.upper().startswith("T") for token in tokens[3:6]])
        else:
            mobile_mask.append([True, True, True])
    return atom_count, coordinate_end, mobile_mask


def prepare_mode_for_poscar(
    displacements: Sequence[Sequence[float]],
    mobile_mask: Sequence[Sequence[bool]],
) -> list[list[float]]:
    """Project out constrained components and normalize the remaining vector."""

    if len(displacements) != len(mobile_mask):
        raise ValueError(
            "Mode/structure atom-count mismatch: "
            f"{len(displacements)} mode rows versus {len(mobile_mask)} atoms."
        )

    prepared: list[list[float]] = []
    norm_sq = 0.0
    for atom_index, (row, flags) in enumerate(zip(displacements, mobile_mask)):
        if len(row) != 3 or len(flags) != 3:
            raise ValueError(f"Expected three components for atom {atom_index}.")
        projected: list[float] = []
        for value, mobile in zip(row, flags):
            component = float(value)
            if not math.isfinite(component):
                raise ValueError(
                    f"Mode contains a non-finite value at atom {atom_index}."
                )
            component = component if mobile else 0.0
            projected.append(component)
            norm_sq += component * component
        prepared.append(projected)

    if norm_sq <= 0.0:
        raise ValueError(
            "Mode is zero after constrained degrees of freedom are removed."
        )
    norm = math.sqrt(norm_sq)
    return [[component / norm for component in row] for row in prepared]


def write_irc_poscar(
    ts_poscar_path: str | Path,
    displacements: Sequence[Sequence[float]],
    output_path: str | Path,
) -> None:
    """Write a clean TS POSCAR followed by the normalized unstable-mode block."""

    source_lines = (
        Path(ts_poscar_path).read_text(encoding="utf-8", errors="strict").splitlines()
    )
    atom_count, coordinate_end, mobile_mask = _parse_poscar_layout(source_lines)
    if len(displacements) != atom_count:
        raise ValueError(
            f"Expected {atom_count} mode rows, received {len(displacements)}."
        )
    mode = prepare_mode_for_poscar(displacements, mobile_mask)
    output_lines = list(source_lines[:coordinate_end])
    output_lines.append("")
    output_lines.extend(f" {dx: .10E} {dy: .10E} {dz: .10E}" for dx, dy, dz in mode)
    Path(output_path).write_text("\n".join(output_lines) + "\n", encoding="utf-8")


def parse_irc_profile(outcar_path: str | Path) -> list[dict[str, float | int]]:
    """Return the ordered IRC coordinate/energy records from one OUTCAR."""

    text = Path(outcar_path).read_text(encoding="utf-8", errors="replace")
    return [
        {
            "step_index": index,
            "coordinate_A": _as_float(match.group(1)),
            "energy_eV": _as_float(match.group(2)),
        }
        for index, match in enumerate(_IRC_RE.finditer(text))
    ]


def summarize_irc_branch(outcar_path: str | Path) -> dict[str, Any]:
    """Summarize one IRC branch and identify its lowest-energy profile record."""

    profile = parse_irc_profile(outcar_path)
    if not profile:
        raise ValueError(f"No 'IRC (A):' records found in {outcar_path}.")
    minimum = min(profile, key=lambda record: float(record["energy_eV"]))
    return {
        "outcar_path": str(outcar_path),
        "num_profile_points": len(profile),
        "lowest_energy_record": minimum,
        "first_record": profile[0],
        "last_record": profile[-1],
        "profile": profile,
    }


def write_irc_summary(
    negative_outcar: str | Path,
    positive_outcar: str | Path,
    output_path: str | Path,
) -> None:
    """Write compact bidirectional IRC metadata for downstream analysis."""

    payload = {
        "method": "native_vasp_irc",
        "branches": {
            "negative": summarize_irc_branch(negative_outcar),
            "positive": summarize_irc_branch(positive_outcar),
        },
    }
    Path(output_path).write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
