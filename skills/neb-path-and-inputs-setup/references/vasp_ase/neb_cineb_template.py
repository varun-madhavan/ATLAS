from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
from ase.io import read, write
from ase.mep import NEB
from ase.optimize import BFGS

from calculator_factory import (
    calculator_mode,
    load_mlip_resource,
    make_calculator,
    mlip_runtime,
)

PATH_FILE = "initial_path.traj"  # Contains endpoints and moving images. Edit.
CLIMB = True
FMAX = 0.05
STEPS = 500
SPRING = 0.1
VASP_SETTINGS = {}  # Edit and keep consistent with final endpoint theory.

images = read(PATH_FILE, ":")
if len(images) < 3:
    raise ValueError("an NEB path requires two endpoints and at least one moving image")
mlip_resource = load_mlip_resource() if calculator_mode() == "mlip" else None
for index, image in enumerate(images):
    image.calc = make_calculator(
        f"calculators/image_{index:02d}",
        vasp_settings=VASP_SETTINGS,
        mlip_resource=mlip_resource,
    )

neb = NEB(
    images,
    k=SPRING,
    climb=CLIMB,
    method="improvedtangent",
    parallel=False,
    allow_shared_calculator=(
        calculator_mode() == "mlip" and mlip_runtime() == "fairchem_v1"
    ),
)
optimizer = BFGS(neb, trajectory="neb_optimization.traj", logfile="neb.log")
converged = optimizer.run(fmax=FMAX, steps=STEPS)
energies = [float(image.get_potential_energy()) for image in images]
projected = np.asarray(neb.get_forces())
max_projected_force = float(np.linalg.norm(projected, axis=1).max())
write("neb_path.traj", images)
with Path("neb_energies.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerow(["image", "energy_eV", "relative_energy_eV"])
    writer.writerows((i, e, e - energies[0]) for i, e in enumerate(energies))
Path("neb_summary.json").write_text(
    json.dumps(
        {
            "converged": bool(converged),
            "climb": CLIMB,
            "energies_eV": energies,
            "max_projected_force_eV_per_A": max_projected_force,
            "fmax_target_eV_per_A": FMAX,
            "peak_image": int(np.argmax(energies)),
            "calculator_mode": os.environ["ATLAS_CALCULATOR_MODE"],
        },
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)
