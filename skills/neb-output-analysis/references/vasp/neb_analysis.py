"""
Nudged Elastic Band (NEB) Analysis Helpers

Composable functions for reading and diagnosing a completed or failed VASP NEB
run. Import and call whichever functions are relevant — there is no fixed
workflow. Adapt the implementations freely for your specific situation.

Assumes the standard NEB directory layout:
    neb_dir/
        00/OUTCAR   (IS endpoint)
        01/OUTCAR
        ...
        NN/OUTCAR   (FS endpoint)

Dependencies: re, pathlib, matplotlib
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Single-image OUTCAR parsing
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


def check_job_completed(outcar_path: str | Path) -> bool:
    """
    Return True if VASP finished cleanly (not killed or crashed mid-run).

    Checks for the timing markers VASP writes at the very end of a normal run.
    A job that hit the SLURM walltime or segfaulted will not have these lines.
    Use together with check_all_converged() to distinguish:
      - completed + converged: normal success
      - completed + not converged: hit NSW limit, may need more steps
      - not completed: walltime kill or crash — restart from current image geometries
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
    Return the number of completed ionic steps recorded in a single image OUTCAR.

    Useful for diagnosing walltime cutoffs (many steps, not converged) vs.
    early crashes (very few steps).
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

    Useful for passing to detect_plateau_or_oscillation() or for plotting
    intra-run convergence. Uses the same two-pattern approach as get_max_force().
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
# NEB batch parsing (across all images)
# ---------------------------------------------------------------------------


def _find_image_dirs(neb_dir: str | Path) -> list[Path]:
    """Return sorted image subdirectories (00, 01, ...) that contain an OUTCAR."""
    neb_dir = Path(neb_dir)
    return sorted(
        d for d in neb_dir.iterdir()
        if d.is_dir() and d.name.isdigit() and (d / "OUTCAR").exists()
    )


def parse_neb_energies(neb_dir: str | Path) -> list[float]:
    """
    Return absolute energies (eV) for each image, ordered by image index.

    Raises ValueError for any image whose OUTCAR cannot be parsed.
    """
    image_dirs = _find_image_dirs(neb_dir)
    if not image_dirs:
        raise ValueError(f"No image directories with OUTCAR found in {neb_dir}")
    return [get_final_energy(d / "OUTCAR") for d in image_dirs]


def parse_neb_forces(neb_dir: str | Path) -> list[float]:
    """
    Return max forces (eV/Å) for each image, ordered by image index.
    """
    image_dirs = _find_image_dirs(neb_dir)
    if not image_dirs:
        raise ValueError(f"No image directories with OUTCAR found in {neb_dir}")
    return [get_max_force(d / "OUTCAR") for d in image_dirs]


def compute_relative_energies(energies: list[float]) -> list[float]:
    """
    Subtract the first image energy (IS) from all energies.
    Returns a list in eV relative to image 00.
    """
    ref = energies[0]
    return [e - ref for e in energies]


def compute_barrier_heights(relative_energies: list[float]) -> tuple[float, float]:
    """
    Return (forward_barrier, reverse_barrier) in eV.

    forward_barrier = max(relative_energies)            (relative to IS = 0)
    reverse_barrier = max(relative_energies) - relative_energies[-1]
    """
    peak = max(relative_energies)
    return peak - relative_energies[0], peak - relative_energies[-1]


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def identify_ts_image(relative_energies: list[float]) -> int:
    """
    Return the index of the highest-energy interior image (candidate TS).
    Excludes endpoint images (index 0 and N-1).
    """
    interior = relative_energies[1:-1]
    if not interior:
        raise ValueError("Need at least one interior image to identify TS.")
    return interior.index(max(interior)) + 1


def detect_intermediate_minimum(
    relative_energies: list[float],
    forces: list[float],
    force_threshold: float = 0.2,
    trough_threshold: float = 0.2,
) -> tuple[bool, int | None]:
    """
    Detect a stable intermediate minimum in the NEB energy profile.

    The check only runs when ALL per-image forces are below force_threshold
    (eV/Å). An unconverged path produces a noisy energy profile that cannot
    reliably distinguish a true intermediate from numerical noise.

    A minimum at index i is flagged when:
      - i is in range(2, N-2): strictly interior, excluding images adjacent to
        endpoints (indices 1 and N-2 are excluded to prevent false positives
        from endpoint ENCUT mismatches seeping into the neighbouring images).
      - relative_energies[i] is below both its neighbours.
      - the dip depth below both neighbours exceeds trough_threshold (eV).

    If multiple dips are found, returns the one with the lowest absolute energy.
    Returns (False, None) when no intermediate minimum is found or forces have
    not converged.
    """
    if not forces or any(f > force_threshold for f in forces):
        return False, None

    n = len(relative_energies)
    if n < 5:
        return False, None  # need at least indices 2 .. N-3

    best_idx: int | None = None
    best_energy: float | None = None

    for i in range(2, n - 2):
        left_rise = relative_energies[i - 1] - relative_energies[i]
        right_rise = relative_energies[i + 1] - relative_energies[i]
        if left_rise > 0 and right_rise > 0 and min(left_rise, right_rise) >= trough_threshold:
            if best_energy is None or relative_energies[i] < best_energy:
                best_energy = relative_energies[i]
                best_idx = i

    if best_idx is not None:
        return True, best_idx
    return False, None


def detect_exploding_images(
    forces: list[float], threshold: float = 3.0
) -> list[int]:
    """
    Return indices of images whose max force exceeds threshold (eV/Å).

    Forces above ~3.0 eV/Å after many ionic steps strongly suggest an image
    has reached an unphysical geometry. Do not restart from such geometries —
    re-interpolate the path from scratch instead.
    """
    return [i for i, f in enumerate(forces) if f > threshold]


def check_all_converged(forces: list[float], ediffg: float = 0.05) -> bool:
    """
    Return True if every image's max force is below |ediffg| (eV/Å).
    """
    return all(f <= abs(ediffg) for f in forces)


def detect_plateau_or_oscillation(
    forces_within_run: list[float],
    delta_threshold: float = 0.01,
) -> bool:
    """
    Return True if the per-step max forces within a single run have plateaued
    or are oscillating rather than decreasing.

    forces_within_run: list of max forces at each ionic step for one attempt
    (e.g. from get_force_history()). This is an intra-run diagnostic — use
    check_forces_trending_down() for comparing across separate restarts.

    A plateau or oscillation is detected when:
      - at least 2 consecutive step-to-step deltas are smaller than
        delta_threshold (eV/Å) in absolute value, OR
      - at least 2 sign flips occur in the delta sequence (forces alternating
        up/down without net decrease).
    """
    finite = [float(f) for f in forces_within_run if f is not None and f >= 0]
    if len(finite) < 3:
        return False
    deltas = [finite[i + 1] - finite[i] for i in range(len(finite) - 1)]
    small = sum(1 for d in deltas if abs(d) < delta_threshold)
    flips = sum(
        1 for i in range(len(deltas) - 1)
        if deltas[i] != 0 and deltas[i + 1] != 0 and deltas[i] * deltas[i + 1] < 0
    )
    return small >= 2 or flips >= 2


def check_forces_trending_down(forces_by_restart: list[list[float]]) -> bool:
    """
    Heuristic: return True if per-image forces are generally decreasing across
    separate restart attempts.

    forces_by_restart: list where each element is the final per-image force
    list from one restart, e.g. [[f00_r1, f01_r1, ...], [f00_r2, ...]].
    Uses mean max force per restart as the summary statistic.

    This is an inter-restart diagnostic — use detect_plateau_or_oscillation()
    for checking convergence behaviour within a single run.
    """
    if len(forces_by_restart) < 2:
        return False
    means = [sum(fs) / len(fs) for fs in forces_by_restart if fs]
    return means[-1] < means[-2]


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_neb_profile(
    energies: list[float],
    forces: list[float],
    output_path: str | Path,
) -> None:
    """
    Two-panel plot of the NEB energy and force profiles.

    Top panel:    absolute energy (eV) vs image index; marks the TS image.
    Bottom panel: max force (eV/Å) vs image index with EDIFFG and explosion
                  threshold reference lines.

    energies: absolute energies (eV) per image. Subtract energies[0] before
              passing in if you want a relative-energy plot instead.
    forces:   max forces (eV/Å) per image.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    indices = list(range(len(energies)))
    try:
        ts_idx = identify_ts_image(energies)
    except ValueError:
        ts_idx = None

    fig, (ax_e, ax_f) = plt.subplots(2, 1, figsize=(7, 6), constrained_layout=True)

    ax_e.plot(indices, energies, marker="o", color="steelblue", linewidth=1.5, markersize=5)
    if ts_idx is not None:
        ax_e.axvline(ts_idx, color="red", linestyle="--", linewidth=0.8, label=f"TS image {ts_idx}")
        ax_e.plot(ts_idx, energies[ts_idx], "r*", markersize=10)
        ax_e.legend(fontsize=8)
    ax_e.set_ylabel("Energy (eV)")
    ax_e.set_title("NEB energy profile")
    ax_e.set_xticks(indices)

    ax_f.plot(indices, forces, marker="s", color="darkorange", linewidth=1.5, markersize=5)
    ax_f.axhline(0.05, color="red", linestyle="--", linewidth=0.8, label="EDIFFG = 0.05")
    ax_f.axhline(3.0, color="darkred", linestyle=":", linewidth=0.8, label="Explosion threshold (3.0)")
    ax_f.set_ylabel("Max force (eV/Å)")
    ax_f.set_xlabel("Image index")
    ax_f.set_title("NEB force profile")
    ax_f.set_xticks(indices)
    ax_f.legend(fontsize=8)

    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    print(f"Saved NEB profile plot to {output_path}")
