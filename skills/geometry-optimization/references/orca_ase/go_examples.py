"""Composable ORCA/ASE geometry optimization examples."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from orca_ase_driver_utils import atomic_write_json, max_force, write_atoms


def run_bfgs_optimization(
    atoms: Any,
    calculator: Any,
    *,
    fmax: float = 0.05,
    steps: int = 200,
    maxstep: float = 0.2,
    trajectory_path: str | Path = "opt.traj",
    logfile_path: str | Path = "opt.log",
    restart_path: str | Path | None = "opt_hessian.pckl",
    append_trajectory: bool = False,
) -> dict[str, Any]:
    """Run an ASE BFGS geometry optimization and return a small result dict.

    Parameters worth tuning when debugging convergence:
    - ``fmax``: force convergence threshold (eV/Å).
    - ``steps``: maximum ionic steps before giving up.
    - ``maxstep``: maximum displacement per atom per step (Å). Reduce this
      (e.g. to 0.1) when forces are large or oscillating.
    - ``restart_path``: BFGS Hessian pickle. Persisting it lets a later restart
      resume with accumulated curvature instead of a cold Hessian. Set to
      ``None`` to disable.
    - ``append_trajectory``: append to an existing trajectory instead of
      overwriting it. Used when continuing a previous run.
    """

    from ase.optimize import BFGS

    atoms.calc = calculator
    if append_trajectory:
        from ase.io.trajectory import Trajectory

        trajectory: Any = Trajectory(str(trajectory_path), "a", atoms)
    else:
        trajectory = str(trajectory_path)
    optimizer = BFGS(
        atoms,
        trajectory=trajectory,
        logfile=str(logfile_path),
        maxstep=maxstep,
        restart=str(restart_path) if restart_path else None,
    )
    converged = bool(optimizer.run(fmax=fmax, steps=steps))
    return {
        "atoms": atoms,
        "converged": converged,
        "fmax_target": fmax,
        "max_force_eV_per_Angstrom": max_force(atoms),
        "energy_eV": float(atoms.get_potential_energy()),
    }


def restart_bfgs_optimization(
    calculator: Any,
    *,
    fmax: float = 0.05,
    steps: int = 200,
    maxstep: float = 0.2,
    trajectory_path: str | Path = "opt.traj",
    logfile_path: str | Path = "opt.log",
    restart_path: str | Path | None = "opt_hessian.pckl",
) -> dict[str, Any]:
    """Continue a GO from the last frame of an existing trajectory.

    Reads the most recent geometry from ``trajectory_path`` and resumes the
    optimization, appending new steps to the same trajectory so the full
    force/energy history is preserved. Pair with the ``restart_path`` Hessian
    written by the prior run to resume warm.

    Use after a walltime timeout instead of starting from scratch. If the last
    geometry is unphysical, do not restart — reinterpret from a clean structure.
    """

    from ase.io import read

    atoms = read(str(trajectory_path), index=-1)
    return run_bfgs_optimization(
        atoms,
        calculator,
        fmax=fmax,
        steps=steps,
        maxstep=maxstep,
        trajectory_path=trajectory_path,
        logfile_path=logfile_path,
        restart_path=restart_path,
        append_trajectory=True,
    )


def read_force_history(trajectory_path: str | Path = "opt.traj") -> list[float]:
    """Return the maximum per-atom force (eV/Å) at each recorded step.

    Reads every frame written to the optimization trajectory and computes the
    max force for each. Use this to judge whether forces are trending downward,
    plateauing, or diverging when debugging convergence.
    """

    from ase.io import read

    images = read(str(trajectory_path), index=":")
    return [max_force(image) for image in images]


def write_go_outputs(
    result: dict[str, Any],
    *,
    summary_path: str | Path = "go_summary.json",
    geometry_path: str | Path = "optimized.xyz",
    metadata: dict[str, Any] | None = None,
) -> None:
    """Write a parseable GO summary and final geometry."""

    atoms = result["atoms"]
    write_atoms(geometry_path, atoms)
    summary = {
        "calculation_type": "geometry_optimization",
        "converged": result["converged"],
        "fmax_target": result["fmax_target"],
        "max_force_eV_per_Angstrom": result["max_force_eV_per_Angstrom"],
        "energy_eV": result["energy_eV"],
        "final_geometry": str(geometry_path),
    }
    if metadata:
        summary["metadata"] = metadata
    atomic_write_json(summary_path, summary)
