from __future__ import annotations

import json
import traceback
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from ase.io import read, write
from ase.io.trajectory import Trajectory
from ase.optimize import BFGS

INPUT = "candidate_ts.traj"  # Edit.
IRC_FMAX = 0.10
IRC_STEPS = 300
ENDPOINT_FMAX = 0.05
ENDPOINT_STEPS = 500
VASP_SETTINGS = {}  # Edit and keep consistent with the accepted saddle.

# Edit these before using the template for a connectivity claim. The helper is
# copied from references/common/connectivity_classification.py.
KNOWN_MINIMA = {"IS": "initial_minimum.traj", "FS": "final_minimum.traj"}
EXPECTED_PAIR = ("IS", "FS")
REACTIVE_INDICES: tuple[int, ...] = ()
SURFACE_INDICES: tuple[int, ...] = ()
VFA_MODE_PROVENANCE: dict[str, Any] = {}  # Geometry, mode index/path, and alignment.


def select_lowest_energy_frame(path: str | Path):
    """Return a calculator-free copy of the lowest finite-energy path frame."""

    frames = read(path, index=":")
    candidates: list[tuple[float, int, Any]] = []
    for index, frame in enumerate(frames):
        try:
            energy = float(frame.get_potential_energy())
        except Exception:
            continue
        if np.isfinite(energy):
            candidates.append((energy, index, frame))
    if not candidates:
        raise RuntimeError(f"no finite stored energies in IRC trajectory: {path}")

    energy, index, frame = min(candidates, key=lambda item: item[0])
    return frame.copy(), {
        "trajectory": str(path),
        "frame_count": len(frames),
        "selected_frame_index": index,
        "selected_energy_eV": energy,
    }


def append_progress(direction: str, phase: str, dynamics, atoms) -> None:
    forces = atoms.get_forces(apply_constraint=True)
    record = {
        "branch": direction,
        "phase": phase,
        "step": dynamics.nsteps,
        "energy_eV": float(atoms.get_potential_energy()),
        "max_force_eV_per_A": float(np.linalg.norm(forces, axis=1).max()),
    }
    with Path("progress.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def main() -> None:
    from calculator_factory import (
        calculator_mode,
        load_mlip_resource,
        make_calculator,
    )
    from connectivity_classification import classify_branches
    from sella import IRC

    saddle = read(INPUT)
    mlip_resource = load_mlip_resource() if calculator_mode() == "mlip" else None
    irc_atoms = saddle.copy()
    irc_atoms.calc = make_calculator(
        "calculators/irc", vasp_settings=VASP_SETTINGS, mlip_resource=mlip_resource
    )

    directions = ("forward", "reverse")
    writers = {
        direction: Trajectory(f"irc_{direction}.traj", "w", irc_atoms)
        for direction in directions
    }
    open_writers = set(directions)
    active_direction = {"value": "forward"}
    results: dict[str, dict[str, Any]] = {}
    endpoints = {}

    # Sella computes its own lowest mass-weighted Hessian eigenvector. Reusing
    # this object makes reverse restore the same saddle/Hessian and negate that
    # stored direction instead of independently solving for another mode.
    irc = IRC(
        irc_atoms,
        logfile="sella_irc.log",
        keep_going=False,
    )

    def record_irc_frame() -> None:
        direction = active_direction["value"]
        append_progress(direction, "irc", irc, irc_atoms)
        writers[direction].write(irc_atoms)

    irc.attach(record_irc_frame, 1)

    try:
        # Preserve the common saddle as frame zero in each branch trajectory.
        irc_atoms.get_potential_energy()
        irc_atoms.get_forces(apply_constraint=True)
        for writer in writers.values():
            writer.write(irc_atoms)

        for direction in directions:
            active_direction["value"] = direction
            branch_result: dict[str, Any] = {
                "irc_trajectory": f"irc_{direction}.traj",
                "irc_path_trustworthy": False,
            }
            results[direction] = branch_result
            try:
                irc_converged = irc.run(
                    fmax=IRC_FMAX,
                    steps=IRC_STEPS,
                    direction=direction,
                )
            except Exception as exc:
                branch_result.update(
                    {
                        "error_phase": "irc",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                Path(f"{direction}_traceback.txt").write_text(
                    traceback.format_exc(), encoding="utf-8"
                )
                continue
            finally:
                writers[direction].close()
                open_writers.discard(direction)

            branch_result.update(
                {
                    "irc_path_trustworthy": True,
                    "irc_converged": bool(irc_converged),
                }
            )
            try:
                endpoint, selected = select_lowest_energy_frame(
                    f"irc_{direction}.traj"
                )
                branch_result["selected_path_frame"] = selected
                endpoint.set_constraint(deepcopy(saddle.constraints))
                endpoint.calc = make_calculator(
                    f"calculators/endpoint_{direction}",
                    vasp_settings=VASP_SETTINGS,
                    mlip_resource=mlip_resource,
                )
                optimizer = BFGS(
                    endpoint,
                    trajectory=f"endpoint_{direction}.traj",
                    logfile=f"endpoint_{direction}.log",
                )
                optimizer.attach(
                    append_progress, 1, direction, "endpoint", optimizer, endpoint
                )
                endpoint_converged = optimizer.run(
                    fmax=ENDPOINT_FMAX, steps=ENDPOINT_STEPS
                )
                forces = endpoint.get_forces(apply_constraint=True)
                endpoint_path = f"endpoint_{direction}_optimized.traj"
                write(endpoint_path, endpoint)
                endpoints[direction] = endpoint.copy()
                branch_result.update(
                    {
                        "endpoint_path": endpoint_path,
                        "endpoint_converged": bool(endpoint_converged),
                        "endpoint_energy_eV": float(endpoint.get_potential_energy()),
                        "endpoint_max_force_eV_per_A": float(
                            np.linalg.norm(forces, axis=1).max()
                        ),
                    }
                )
            except Exception as exc:
                branch_result.update(
                    {
                        "error_phase": "path_selection_or_endpoint_relaxation",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                Path(f"{direction}_traceback.txt").write_text(
                    traceback.format_exc(), encoding="utf-8"
                )
    finally:
        for direction in open_writers:
            writers[direction].close()

    ready = all(
        results.get(direction, {}).get("irc_path_trustworthy")
        and results[direction].get("irc_converged")
        and results[direction].get("endpoint_converged")
        for direction in directions
    )
    if ready:
        try:
            known_minima = {
                label: read(path) for label, path in KNOWN_MINIMA.items()
            }
            classification = classify_branches(
                endpoints["reverse"],
                endpoints["forward"],
                known_minima,
                expected_pair=EXPECTED_PAIR,
                reactive_indices=REACTIVE_INDICES,
                surface_indices=SURFACE_INDICES,
            )
        except Exception as exc:
            classification = {
                "verdict": "inconclusive",
                "reason": "endpoint classification failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
            Path("classification_traceback.txt").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
    else:
        classification = {
            "verdict": "inconclusive",
            "reason": "both trustworthy IRC paths and relaxed endpoints are required",
        }

    Path("connectivity_summary.json").write_text(
        json.dumps(
            {
                "method": "sella_bidirectional_irc",
                "saddle": INPUT,
                "mode_provenance": {
                    "vfa": VFA_MODE_PROVENANCE,
                    "sella": (
                        "one shared IRC object; forward uses Sella's stored direction "
                        "and reverse negates it from the restored saddle/Hessian"
                    ),
                },
                "classification_branch_mapping": {
                    "negative": "reverse",
                    "positive": "forward",
                },
                "branches": results,
                "classification": classification,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
