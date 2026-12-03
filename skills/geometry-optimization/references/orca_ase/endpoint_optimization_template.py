"""Runnable ORCA/ASE endpoint optimization template for ATLAS jobs.

Copy this file to an attempt directory as ``run_calculation.py`` and set
INPUT_XYZ to the endpoint geometry for the job. It is intentionally plain
Python so the ATLAS agent can adapt method, charge, multiplicity, and
convergence settings for a specific reaction.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any


INPUT_XYZ = "reactant.xyz"
OUTPUT_XYZ = "optimized.xyz"
METHOD = "wB97X 6-31G(d) TightSCF"
CHARGE = 0
MULTIPLICITY = 1
FMAX = 0.01
STEPS = 300
MAXSTEP = 0.03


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
    import numpy as np

    forces = atoms.get_forces()
    return float(np.linalg.norm(forces, axis=1).max()) if len(forces) else 0.0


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
    from ase.optimize import BFGS

    atoms = read(INPUT_XYZ)
    atoms.calc = build_calculator("orca_opt")
    optimizer = BFGS(
        atoms,
        trajectory="opt.traj",
        logfile="opt.log",
        restart="opt_hessian.pckl",
        maxstep=MAXSTEP,
    )
    converged = bool(optimizer.run(fmax=FMAX, steps=STEPS))
    energy = float(atoms.get_potential_energy())
    force = max_force(atoms)
    write(OUTPUT_XYZ, atoms)
    atomic_write_json(
        "go_summary.json",
        {
            "calculation_type": "geometry_optimization",
            "input_geometry": INPUT_XYZ,
            "final_geometry": OUTPUT_XYZ,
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
