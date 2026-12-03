"""Composable ORCA/ASE dimer (minimum-mode saddle search) examples.

Reference building blocks for an agent-authored ``run_calculation.py`` that
refines a near-saddle seed (typically a CI-NEB climbing image) to a first-order
saddle using ASE's dimer method with an ORCA calculator. Copy and adapt — do not
treat as a monolithic driver.

Always verify the converged geometry with a frequency calculation (exactly one
imaginary mode, aligned with the reaction coordinate) before accepting it as a
transition state — this is universal dimer practice, not optional.

KNOWN UNVALIDATED STEP: the initial-mode seeding inside ``run_dimer`` (the
``displace`` call) has not been exercised against a real ORCA dimer run; see the
inline CAUTION there before relying on it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from orca_ase_driver_utils import atomic_write_json, max_force, write_atoms


def mode_from_neighbor_images(prev_atoms: Any, next_atoms: Any) -> np.ndarray:
    """Initial dimer mode from the climbing image's two NEB neighbors.

    Returns the normalized per-atom displacement ``(R_next - R_prev)`` as an
    (N, 3) array. This is the recommended seed for the dimer axis (see the skill
    body): the direction connecting the climbing image's neighbors approximates
    the negative-curvature / reaction-coordinate mode at the saddle. Intended for
    molecular (non-periodic) systems, so plain Cartesian displacements are used.
    """
    displacement = next_atoms.get_positions() - prev_atoms.get_positions()
    norm = np.linalg.norm(displacement)
    if norm == 0.0:
        raise ValueError("Neighbor images are identical; cannot define a mode.")
    return displacement / norm


def run_dimer(
    atoms: Any,
    calculator: Any,
    initial_mode: Any,
    *,
    fmax: float = 0.05,
    steps: int = 200,
    trajectory_path: str | Path = "dimer.traj",
    logfile_path: str | Path = "dimer.log",
) -> dict[str, Any]:
    """Run an ASE dimer (minimum-mode) saddle search and return a result dict.

    ``atoms`` is the near-saddle seed (e.g. the CI-NEB climbing image) and
    ``initial_mode`` an (N, 3) array giving the initial dimer axis, e.g. from
    ``mode_from_neighbor_images``. The dimer rotates this axis toward the true
    lowest-curvature mode and translates uphill along it toward the saddle.
    """
    from ase.mep import DimerControl, MinModeAtoms, MinModeTranslate

    atoms.calc = calculator
    control = DimerControl(
        initial_eigenmode_method="displacement",
        displacement_method="vector",
        logfile=None,
    )
    dimer_atoms = MinModeAtoms(atoms, control)

    mode = np.asarray(initial_mode, dtype=float)
    mode = mode / np.linalg.norm(mode)
    # ⚠️ CAUTION — UNVALIDATED STEP. This initial-mode seeding is the least-tested
    # part of this example and has NOT been verified against a real ORCA dimer
    # run. ``displace`` both seeds the initial dimer axis AND perturbs the
    # geometry, and the perturbation magnitude depends on DimerControl settings
    # (e.g. dimer_separation, maximal_translation) and the installed ASE version.
    # Before trusting results: (1) confirm the seed geometry is not moved far off
    # the near-saddle region (compare positions before/after this call), (2) sanity
    # check the displace() semantics for your ASE version, and (3) always verify
    # the converged saddle with a frequency calculation. Tune the displacement
    # magnitude / control parameters if the run drifts off the saddle.
    dimer_atoms.displace(displacement_vector=mode)

    optimizer = MinModeTranslate(
        dimer_atoms,
        trajectory=str(trajectory_path),
        logfile=str(logfile_path),
    )
    converged = bool(optimizer.run(fmax=fmax, steps=steps))
    return {
        "atoms": atoms,
        "converged": converged,
        "fmax_target": fmax,
        "max_force_eV_per_Angstrom": max_force(atoms),
        "energy_eV": float(atoms.get_potential_energy()),
    }


def write_dimer_outputs(
    result: dict[str, Any],
    *,
    summary_path: str | Path = "dimer_summary.json",
    geometry_path: str | Path = "saddle.xyz",
    metadata: dict[str, Any] | None = None,
) -> None:
    """Write a parseable dimer summary and the converged saddle geometry."""

    atoms = result["atoms"]
    write_atoms(geometry_path, atoms)
    summary = {
        "calculation_type": "dimer",
        "converged": result["converged"],
        "fmax_target": result["fmax_target"],
        "max_force_eV_per_Angstrom": result["max_force_eV_per_Angstrom"],
        "energy_eV": result["energy_eV"],
        "saddle_geometry": str(geometry_path),
    }
    if metadata:
        summary["metadata"] = metadata
    atomic_write_json(summary_path, summary)
