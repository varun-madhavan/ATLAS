"""
Geometry Optimization (GO) Analysis Helpers

Composable functions for reading and diagnosing VASP geometry optimization
output. Import and call whichever functions are relevant — there is no fixed
workflow. Adapt the implementations freely for your specific situation.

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
    Return True if the GO step converged.

    Checks for the 'reached required accuracy' marker AND that the final
    max force is below |ediffg|. Both must be satisfied.
    """
    text = Path(outcar_path).read_text(errors="replace")
    if "reached required accuracy" not in text:
        return False
    try:
        return get_max_force(outcar_path) <= abs(ediffg)
    except ValueError:
        return False


def check_job_completed(outcar_path: str | Path) -> bool:
    """
    Return True if VASP finished cleanly (not killed or crashed mid-run).

    Checks for the timing markers VASP writes at the very end of a normal run.
    A job that hit the SLURM walltime or segfaulted will not have these lines.
    Use this together with check_converged() to distinguish:
      - completed + converged: normal success
      - completed + not converged: hit NSW limit, may need more steps
      - not completed: walltime kill or crash — restart from CONTCAR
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


def get_ionic_step_count(outcar_path: str | Path) -> int:
    """
    Return the number of completed ionic steps recorded in OUTCAR.

    Useful for distinguishing a walltime cutoff (many steps, not converged)
    from a diverging run (few steps, large or growing energy/force).
    """
    pattern = re.compile(r"Iteration\s+(\d+)\s*\(")
    count = 0
    for line in Path(outcar_path).read_text(errors="replace").splitlines():
        m = pattern.search(line)
        if m:
            step = int(m.group(1))
            if step > count:
                count = step
    return count


def get_force_history(outcar_path: str | Path) -> list[float]:
    """
    Return the max force at each ionic step within a single OUTCAR.

    Useful for passing to a plateau/oscillation check or for plotting
    convergence history. Uses the same two-pattern approach as get_max_force().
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


def plot_force_convergence(outcar_path: str | Path, output_path: str | Path) -> None:
    """
    Plot max ionic force vs. ionic step number and save to output_path.

    Uses get_force_history() to extract per-step forces. Saves a PNG (or
    whatever extension output_path uses). Useful for visually distinguishing
    a diverging run from a slow-but-converging one.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    forces = get_force_history(outcar_path)
    if not forces:
        raise ValueError(f"No per-step force data found in {outcar_path}")

    steps = list(range(1, len(forces) + 1))
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.plot(steps, forces, marker="o", markersize=3, linewidth=1.2, color="steelblue")
    ax.set_xlabel("Ionic step")
    ax.set_ylabel("Max force (eV/Å)")
    ax.set_title(f"GO force convergence — {Path(outcar_path).parent.name}")
    ax.axhline(0.05, color="red", linestyle="--", linewidth=0.8, label="EDIFFG = 0.05")
    ax.legend(fontsize=8)
    ax.set_yscale("log")
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    print(f"Saved force convergence plot to {output_path}")
