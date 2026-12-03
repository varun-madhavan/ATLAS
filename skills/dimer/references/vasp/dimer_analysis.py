"""
Dimer Calculation Analysis Helpers

Composable functions for reading and diagnosing VASP dimer method output
(ICHAIN=2, IBRION=3 with VTST). Import and call whichever functions are
relevant — there is no fixed workflow. Adapt freely for your situation.

Dependencies: re, pathlib, matplotlib (optional for plotting)
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# OUTCAR parsing
# ---------------------------------------------------------------------------


def get_final_energy(outcar_path: str | Path) -> float:
    """
    Return the last energy(sigma->0) value (eV) from a completed ionic step.

    Scans in reverse and validates the block header before accepting the value.
    VASP writes energy(sigma->0) in two blocks per ionic step:
      - "Free energy of the ion-electron system"  (lowercase) — written mid-step,
        present even if the job crashed before finishing that iteration.
      - "FREE ENERGIE OF THE ION-ELECTRON SYSTEM" (uppercase) — written only after
        the ionic step completes successfully.

    Only the uppercase block is accepted. A job that crashed mid-step will not
    return a spurious energy from an incomplete iteration.
    Raises ValueError if no valid completed-step energy is found.
    """
    pattern = re.compile(r"energy\s*\(\s*sigma\s*->\s*0\s*\)\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?)")
    lines = Path(outcar_path).read_text(errors="replace").splitlines()
    candidate: float | None = None
    for line in reversed(lines):
        if candidate is None:
            m = pattern.search(line)
            if m:
                candidate = float(m.group(1).replace("D", "E").replace("d", "e"))
        else:
            if "FREE ENERGIE OF THE ION-ELECTRON SYSTEM" in line:
                return candidate          # uppercase = completed step, accept
            if "Free energy of the ion-electron system" in line:
                candidate = None          # lowercase = crashed step, discard and keep scanning
    raise ValueError(f"No valid completed-step energy(sigma->0) found in {outcar_path}")


def get_max_force(outcar_path: str | Path) -> float:
    """
    Return the maximum ionic force (eV/Å) from the last ionic step in OUTCAR.

    Tries three patterns in order:
    1. Standard VASP line "FORCES: max atom, RMS   X.XXX  Y.YYY" — parts[-2] is max.
    2. VTST summary line "FORCES: max(|F|) = X.XXX".
    3. Largest force norm across atoms in the last TOTAL-FORCE block (slowest fallback).
    Raises ValueError if none match.
    """
    vasp_pat = re.compile(r"FORCES:\s+max\s+atom,\s+RMS")
    vtst_pat = re.compile(r"FORCES:\s+max\(?\|?F\|?\)?\s*=\s*([\d.E+e-]+)")
    fline_pat = re.compile(
        r"^\s+([-\d.E+e-]+)\s+([-\d.E+e-]+)\s+([-\d.E+e-]+)"
        r"\s+([-\d.E+e-]+)\s+([-\d.E+e-]+)\s+([-\d.E+e-]+)"
    )
    lines = Path(outcar_path).read_text(errors="replace").splitlines()

    last_force: float | None = None
    for line in lines:
        if vasp_pat.search(line):
            parts = line.split()
            try:
                last_force = float(parts[-2])
            except (ValueError, IndexError):
                pass
        m = vtst_pat.search(line)
        if m:
            last_force = float(m.group(1))
    if last_force is not None:
        return last_force

    # Fallback: compute force norms from the last TOTAL-FORCE block
    in_block = False
    block_forces: list[float] = []
    all_blocks: list[list[float]] = []
    for line in lines:
        if "TOTAL-FORCE" in line:
            if block_forces:
                all_blocks.append(block_forces)
            in_block = True
            block_forces = []
            continue
        if in_block:
            m = fline_pat.match(line)
            if m:
                fx, fy, fz = float(m.group(4)), float(m.group(5)), float(m.group(6))
                block_forces.append(math.sqrt(fx**2 + fy**2 + fz**2))
            elif line.strip() and "---" not in line:
                in_block = False
    if block_forces:
        all_blocks.append(block_forces)
    if all_blocks:
        return max(all_blocks[-1])

    raise ValueError(f"Could not parse max force from {outcar_path}")


def check_converged(outcar_path: str | Path, ediffg: float = 0.05) -> bool:
    """
    Return True when VASP has converged the dimer ionic optimization.

    Require VASP's ionic-convergence marker, normal job completion, and the
    final OUTCAR maximum atomic force at or below |ediffg|.  DIMCAR force and
    curvature are dimer diagnostics, not VASP's EDIFFG convergence quantity;
    inspect them separately before accepting the result as a transition state.
    """
    outcar = Path(outcar_path)
    if not check_job_completed(outcar):
        return False
    text = outcar.read_text(errors="replace")
    if "reached required accuracy" not in text:
        return False
    try:
        return get_max_force(outcar) <= abs(ediffg)
    except ValueError:
        return False


def check_job_completed(outcar_path: str | Path) -> bool:
    """
    Return True if VASP finished cleanly (not killed or crashed mid-run).

    Checks for the timing markers VASP writes at the very end of a normal run.
    A job that hit the SLURM walltime or segfaulted will not have these lines.
    """
    markers = ("Elapsed time", "General timing and accounting informations")
    text = Path(outcar_path).read_text(errors="replace")
    tail = text[-50_000:] if len(text) > 50_000 else text
    return any(m in tail for m in markers)


def detect_scf_non_convergence(outcar_path: str | Path) -> bool:
    """
    Return True if the OUTCAR contains SCF (electronic) non-convergence markers.

    Returns False immediately if 'reached required accuracy' is present — ionic
    convergence implies SCF succeeded at every step. Otherwise scans the tail
    for known VASP error strings.
    """
    failure_markers = (
        "edddav: call to zhegv failed",
        "davidson failed",
        "brmix: very serious problems",
        "failed to converge",
        "too many bands are not converged",
    )
    text = Path(outcar_path).read_text(errors="replace")
    tail = text[-200_000:] if len(text) > 200_000 else text
    tail_lower = tail.lower()
    if "reached required accuracy" in tail_lower:
        return False
    return any(m in tail_lower for m in failure_markers)


# ---------------------------------------------------------------------------
# Dimer-specific diagnostics
# ---------------------------------------------------------------------------


def _optional_float(token: str) -> tuple[float | None, bool]:
    if token == "---":
        return None, False
    try:
        value = float(token.replace("D", "E").replace("d", "e"))
    except ValueError:
        return None, True
    return (value, not math.isfinite(value))


def parse_dimcar(dimcar_path: str | Path) -> list[dict]:
    """
    Parse VTST DIMCAR rows.

    Each row is a force evaluation/rotation. Repeated ``step`` values belong to
    one translation. ``---`` is a legitimate missing diagnostic and becomes
    None; NaN/Inf or malformed numeric fields set ``nonfinite``.
    """
    path = Path(dimcar_path)
    if not path.is_file():
        return []
    rows: list[dict] = []
    for line in path.read_text(errors="replace").splitlines():
        fields = line.split()
        if len(fields) != 6:
            continue
        try:
            step = int(fields[0])
        except ValueError:
            continue
        values = [_optional_float(token) for token in fields[1:]]
        rows.append(
            {
                "step": step,
                "force": values[0][0],
                "torque": values[1][0],
                "energy": values[2][0],
                "curvature": values[3][0],
                "rotation_angle": values[4][0],
                "nonfinite": any(nonfinite for _, nonfinite in values),
            }
        )
    return rows


def get_dimer_rotation_history(path: str | Path) -> list[dict]:
    """Return VTST rotation rows from DIMCAR, a calculation directory, or OUTCAR."""
    source = Path(path)
    if source.is_dir():
        source = source / "DIMCAR"
    elif source.name != "DIMCAR":
        source = source.with_name("DIMCAR")
    return parse_dimcar(source)


def get_effective_vtst_settings(outcar_path: str | Path) -> dict[str, float | str]:
    """Parse the VTST version and effective dimer controls echoed by OUTCAR."""
    patterns: dict[str, re.Pattern[str]] = {
        "vtst_version": re.compile(r"VTST:\s+version\s+([^,\s]+)"),
        "ichain": re.compile(r"CHAIN:\s+Read ICHAIN\s+([-+\d.Ee]+)"),
        "DRotMax": re.compile(r"Dimer:\s+RotMax\s+([-+\d.Ee]+)"),
        "DdR": re.compile(r"Dimer:\s+dR\s+([-+\d.Ee]+)"),
        "DFNMax": re.compile(r"Dimer:\s+FNMax\s+([-+\d.Ee]+)"),
        "DFNMin": re.compile(r"Dimer:\s+FNMin\s+([-+\d.Ee]+)"),
    }
    settings: dict[str, float | str] = {}
    with Path(outcar_path).open(errors="replace") as handle:
        for line in handle:
            for key, pattern in patterns.items():
                if key in settings:
                    continue
                match = pattern.search(line)
                if match:
                    settings[key] = (
                        match.group(1) if key == "vtst_version" else float(match.group(1))
                    )
            if len(settings) == len(patterns):
                break
    return settings


def validate_effective_vtst_settings(
    outcar_path: str | Path,
    expected: dict[str, float],
    *,
    tolerance: float = 1e-8,
) -> dict[str, float | str]:
    """Return echoed settings or raise when VTST did not honor the request."""
    actual = get_effective_vtst_settings(outcar_path)
    required = ("vtst_version", "ichain", "DRotMax", "DdR", "DFNMax", "DFNMin")
    missing = [key for key in required if key not in actual]
    if missing:
        raise ValueError(f"OUTCAR does not echo required VTST settings: {', '.join(missing)}")
    mismatches = []
    for key, requested in expected.items():
        observed = actual.get(key)
        if not isinstance(observed, float) or not math.isclose(
            observed, float(requested), rel_tol=tolerance, abs_tol=tolerance
        ):
            mismatches.append(f"{key}: requested {requested}, observed {observed}")
    if mismatches:
        raise ValueError("VTST effective-setting mismatch: " + "; ".join(mismatches))
    return actual


def summarize_dimer(dimcar_path: str | Path, outcar_path: str | Path) -> dict:
    """Summarize DIMCAR diagnostics, translations, and rotation cap hits."""
    rows = parse_dimcar(dimcar_path)
    translations = sorted({row["step"] for row in rows})
    with Path(outcar_path).open(errors="replace") as handle:
        cap_hits = sum("Dimer: RotNum > RotMax" in line for line in handle)
    last_force = next(
        (row["force"] for row in reversed(rows) if row["force"] is not None), None
    )
    last_curvature = next(
        (row["curvature"] for row in reversed(rows) if row["curvature"] is not None),
        None,
    )
    saddle_direction_status = (
        "unavailable"
        if last_curvature is None
        else "negative_curvature"
        if last_curvature < 0
        else "nonnegative_curvature"
    )
    return {
        "raw_force_evaluations": len(get_force_history(outcar_path)),
        "dimer_history_rows": len(rows),
        "translation_steps": len(translations),
        "rotation_cap_hits": cap_hits,
        "rotation_cap_hit_fraction": cap_hits / len(translations) if translations else None,
        "final_force": last_force,
        "final_curvature": last_curvature,
        "saddle_direction_status": saddle_direction_status,
        "has_nonfinite_values": any(row["nonfinite"] for row in rows),
        "effective_settings": get_effective_vtst_settings(outcar_path),
    }


def get_force_history(outcar_path: str | Path) -> list[float]:
    """
    Return the max force at each ionic step within the dimer OUTCAR.

    Useful for passing to a plateau/oscillation check or for plotting
    intra-run convergence.
    """
    vasp_pat = re.compile(r"FORCES:\s+max\s+atom,\s+RMS")
    vtst_pat = re.compile(r"FORCES:\s+max\(?\|?F\|?\)?\s*=\s*([\d.E+e-]+)")
    iter_pat = re.compile(r"Iteration\s+(\d+)\s*\(")
    forces_per_step: dict[int, float] = {}
    current_step = 0
    for line in Path(outcar_path).read_text(errors="replace").splitlines():
        m_i = iter_pat.search(line)
        if m_i:
            current_step = int(m_i.group(1))
        if vasp_pat.search(line):
            parts = line.split()
            try:
                forces_per_step[current_step] = float(parts[-2])
            except (ValueError, IndexError):
                pass
        m_v = vtst_pat.search(line)
        if m_v:
            forces_per_step[current_step] = float(m_v.group(1))
    return [forces_per_step[s] for s in sorted(forces_per_step)]


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_dimer_convergence(outcar_path: str | Path, output_path: str | Path) -> None:
    """
    Two-panel plot: DIMCAR force diagnostic (top) and dimer curvature (bottom).

    A well-behaved dimer run shows:
      - a stable rotation history
      - curvature negative and stable (confirming the soft mode is tracked)

    DIMCAR force is not the OUTCAR maximum atomic force used by EDIFFG. If
    DIMCAR is unavailable, the top panel falls back to the OUTCAR force history.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dimer_history = get_dimer_rotation_history(outcar_path)
    forces = [row["force"] for row in dimer_history if row["force"] is not None]
    uses_dimcar_force = bool(forces)
    if not forces:
        forces = get_force_history(outcar_path)

    n_panels = 2 if dimer_history else 1
    fig, axes = plt.subplots(n_panels, 1, figsize=(7, 4 * n_panels), constrained_layout=True)
    if n_panels == 1:
        axes = [axes]

    # Force panel
    if forces:
        steps = [row["step"] for row in dimer_history if row["force"] is not None]
        if len(steps) != len(forces):
            steps = list(range(1, len(forces) + 1))
        axes[0].plot(steps, forces, marker="o", markersize=3, color="steelblue", linewidth=1.2)
        axes[0].set_yscale("log")
        axes[0].set_ylabel(
            "DIMCAR force (eV/Å)" if uses_dimcar_force else "Max atomic force (eV/Å)"
        )
        axes[0].set_title(
            "Dimer force diagnostic" if uses_dimcar_force else "OUTCAR force history"
        )
    else:
        axes[0].text(0.5, 0.5, "No per-step force data found", ha="center", va="center")

    # Curvature panel
    if dimer_history:
        finite_curvature_rows = [
            row for row in dimer_history if row["curvature"] is not None
        ]
        dim_steps = [d["step"] for d in finite_curvature_rows]
        curvatures = [d["curvature"] for d in finite_curvature_rows]
        axes[1].plot(dim_steps, curvatures, marker="s", markersize=3,
                     color="darkorange", linewidth=1.2)
        axes[1].axhline(0, color="black", linestyle="-", linewidth=0.5)
        axes[1].set_ylabel("Curvature (eV/Å²)")
        axes[1].set_xlabel("Ionic step")
        axes[1].set_title("Dimer curvature (negative = tracking soft mode)")

    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    print(f"Saved dimer convergence plot to {output_path}")
