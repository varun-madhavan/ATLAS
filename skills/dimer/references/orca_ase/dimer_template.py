"""Runnable ORCA/ASE dimer template for refining a near-saddle geometry.

Copy this file to an attempt directory as ``run_calculation.py``. The preferred
seed is a high-energy CI-NEB image plus neighboring images that define the
reaction-coordinate direction.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


SEED_XYZ = "ts_seed.xyz"
PREV_XYZ = "prev_image.xyz"
NEXT_XYZ = "next_image.xyz"
METHOD = "wB97X 6-31G(d) TightSCF"
CHARGE = 0
MULTIPLICITY = 1
FMAX = 0.03
STEPS = 200


def orca_command(default: str = "orca") -> str:
    # Full path is required for parallel ORCA; fall back to the bare name when
    # the executable is not yet on PATH.
    command = os.environ.get("ATLAS_ORCA_COMMAND", default).strip() or default
    if os.path.isabs(command):
        return command
    return shutil.which(command) or command


def orca_nprocs(default: int = 1) -> int:
    raw = os.environ.get("ATLAS_ORCA_NPROCS")
    return int(raw) if raw else default


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    destination = Path(path)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=destination.parent, delete=False
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        tmp_name = handle.name
    Path(tmp_name).replace(destination)


def max_force(atoms: Any) -> float:
    forces = atoms.get_forces()
    return float(np.linalg.norm(forces, axis=1).max()) if len(forces) else 0.0


def mode_from_neighbors(prev_atoms: Any, next_atoms: Any) -> np.ndarray:
    mode = next_atoms.get_positions() - prev_atoms.get_positions()
    norm = np.linalg.norm(mode)
    if norm == 0.0:
        raise ValueError("Neighbor images are identical; cannot seed dimer mode.")
    return mode / norm


def gradient_simple_input() -> str:
    return METHOD if "engrad" in METHOD.lower().split() else f"{METHOD} EnGrad"


def build_calculator(label: str):
    from ase.calculators.orca import ORCA, OrcaProfile

    nprocs = orca_nprocs()
    return ORCA(
        profile=OrcaProfile(command=orca_command()),
        directory=label,
        charge=CHARGE,
        mult=MULTIPLICITY,
        orcasimpleinput=gradient_simple_input(),
        orcablocks=f"%pal nprocs {nprocs} end\n\n%scf\n  MaxIter 300\nend",
    )


def main() -> None:
    from ase.io import read, write
    from ase.mep import DimerControl, MinModeAtoms, MinModeTranslate

    atoms = read(SEED_XYZ)
    atoms.calc = build_calculator("orca_dimer")
    mode = mode_from_neighbors(read(PREV_XYZ), read(NEXT_XYZ))
    control = DimerControl(
        initial_eigenmode_method="displacement",
        displacement_method="vector",
        logfile=None,
    )
    dimer_atoms = MinModeAtoms(atoms, control)
    dimer_atoms.displace(displacement_vector=mode)
    optimizer = MinModeTranslate(
        dimer_atoms,
        trajectory="dimer.traj",
        logfile="dimer.log",
    )
    converged = bool(optimizer.run(fmax=FMAX, steps=STEPS))
    energy = float(atoms.get_potential_energy())
    force = max_force(atoms)
    write("saddle.xyz", atoms)

    # The converged dimer axis is the transition vector (the negative-curvature
    # mode). Write it so downstream VFA / IRC steps can consume it.
    transition_mode = np.asarray(dimer_atoms.get_eigenmode(), dtype=float).reshape(-1, 3)
    with Path("transition_mode.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["atom_index", "dx", "dy", "dz"])
        writer.writeheader()
        for atom_index, (dx, dy, dz) in enumerate(transition_mode):
            writer.writerow({"atom_index": atom_index, "dx": dx, "dy": dy, "dz": dz})

    atomic_write_json(
        "dimer_summary.json",
        {
            "calculation_type": "dimer",
            "seed_geometry": SEED_XYZ,
            "saddle_geometry": "saddle.xyz",
            "transition_mode_file": "transition_mode.csv",
            "transition_mode": transition_mode.tolist(),
            "curvature_eV_per_Angstrom2": float(dimer_atoms.get_curvature()),
            "converged": converged,
            "energy_eV": energy,
            "max_force_eV_per_Angstrom": force,
            "fmax_target": FMAX,
            "metadata": {
                "method": METHOD,
                "charge": CHARGE,
                "multiplicity": MULTIPLICITY,
                "orca_command": orca_command(),
                "orca_nprocs": orca_nprocs(),
            },
        },
    )


if __name__ == "__main__":
    main()
