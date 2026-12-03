from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from ase.io import read, write
from ase.optimize import BFGS

from calculator_factory import make_calculator

INPUT = "endpoint.traj"  # Edit.
FMAX = 0.05
STEPS = 500
VASP_SETTINGS = {}  # Edit: xc, encut, kpts, setups, electronic settings, etc.

atoms = read(INPUT)
atoms.calc = make_calculator("calculator", vasp_settings=VASP_SETTINGS)
optimizer = BFGS(atoms, trajectory="optimization.traj", logfile="optimization.log")
converged = optimizer.run(fmax=FMAX, steps=STEPS)
forces = atoms.get_forces(apply_constraint=True)
write("optimized.traj", atoms)
Path("go_summary.json").write_text(
    json.dumps(
        {
            "converged": bool(converged),
            "energy_eV": float(atoms.get_potential_energy()),
            "max_force_eV_per_A": float(np.linalg.norm(forces, axis=1).max()),
            "fmax_target_eV_per_A": FMAX,
            "steps": optimizer.nsteps,
            "calculator_mode": __import__("os").environ["ATLAS_CALCULATOR_MODE"],
        },
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)
