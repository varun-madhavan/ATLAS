"""Editable ASE dimer entrypoint for the ``vasp_ase`` backend.

Copy this file and the vasp-ase calculator factory into an attempt directory,
rename this file to ``run_calculation.py``, and adapt all scientific settings.
The expected seed is a near-saddle NEB image with its two neighboring images.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from ase.geometry import find_mic
from ase.io import read, write
from ase.mep import DimerControl, MinModeAtoms, MinModeTranslate

from calculator_factory import calculator_mode, make_calculator


SEED_FILE = "dimer_seed.traj"
PREVIOUS_IMAGE_FILE = "previous_image.traj"
NEXT_IMAGE_FILE = "next_image.traj"

ACTIVE_INDICES = None  # Edit, or leave None to seed the mode from all atoms.
INITIAL_DISPLACEMENT_A = 0.001
FMAX = 0.05
STEPS = 300

VASP_SETTINGS = {}  # Edit: xc, encut, kpts, setups, electronic settings, etc.
MLIP_MODEL_NAME = "uma-s-1p2"
MLIP_TASK_NAME = "oc20"
MLIP_DEVICE = "cuda"

# Edit only when the observed rotation/translation behavior justifies it.
DIMER_CONTROL_SETTINGS = {
    "initial_eigenmode_method": "displacement",
    "displacement_method": "vector",
}


def active_mask(number_of_atoms: int) -> np.ndarray:
    mask = np.ones(number_of_atoms, dtype=bool)
    if ACTIVE_INDICES is not None:
        mask[:] = False
        mask[np.asarray(ACTIVE_INDICES, dtype=int)] = True
    return mask


def mode_from_neighbors(seed, previous, following, mask: np.ndarray) -> np.ndarray:
    """Return a normalized, minimum-image NEB tangent on the active atoms."""
    for image, name in ((previous, "previous"), (following, "next")):
        if image.get_chemical_symbols() != seed.get_chemical_symbols():
            raise ValueError(f"{name} image does not preserve seed atom ordering")
        if not np.array_equal(image.pbc, seed.pbc) or not np.allclose(
            image.cell, seed.cell
        ):
            raise ValueError(f"{name} image does not preserve the seed cell/PBC")

    displacement = following.positions - previous.positions
    displacement = find_mic(displacement, seed.cell, seed.pbc)[0]
    displacement[~mask] = 0.0
    norm = float(np.linalg.norm(displacement))
    if norm == 0.0:
        raise ValueError("neighbor images do not define a nonzero active-atom mode")
    return displacement / norm


def maximum_force(forces: np.ndarray) -> float:
    return float(np.linalg.norm(forces, axis=1).max()) if len(forces) else 0.0


def write_mode(path: str | Path, mode: np.ndarray) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["atom_index", "dx", "dy", "dz"])
        for atom_index, vector in enumerate(mode):
            writer.writerow([atom_index, *map(float, vector)])


def main() -> None:
    mode_name = calculator_mode()
    seed = read(SEED_FILE)
    previous = read(PREVIOUS_IMAGE_FILE)
    following = read(NEXT_IMAGE_FILE)
    mask = active_mask(len(seed))
    initial_mode = mode_from_neighbors(seed, previous, following, mask)
    write_mode("initial_mode.csv", initial_mode)

    seed.calc = make_calculator(
        "calculator",
        vasp_settings=VASP_SETTINGS,
        model_name=MLIP_MODEL_NAME,
        task_name=MLIP_TASK_NAME,
        device=MLIP_DEVICE,
    )
    control = DimerControl(
        logfile="dimer_rotation.log",
        eigenmode_logfile="dimer_modes.log",
        mask=mask.tolist(),
        **DIMER_CONTROL_SETTINGS,
    )
    dimer_atoms = MinModeAtoms(seed, control)

    # The normalized tangent supplies direction only. Keep the initialization
    # displacement independently small so the seed remains near the saddle.
    dimer_atoms.displace(
        displacement_vector=initial_mode * INITIAL_DISPLACEMENT_A
    )
    optimizer = MinModeTranslate(
        dimer_atoms,
        trajectory="dimer_optimization.traj",
        logfile="dimer_translation.log",
    )
    converged = bool(optimizer.run(fmax=FMAX, steps=STEPS))

    transition_mode = np.asarray(dimer_atoms.get_eigenmode(), dtype=float)
    curvature = float(dimer_atoms.get_curvature())
    physical_forces = np.asarray(dimer_atoms.get_forces(real=True), dtype=float)
    projected_forces = np.asarray(dimer_atoms.get_projected_forces(), dtype=float)
    write_mode("transition_mode.csv", transition_mode)
    write("candidate_ts.traj", seed)

    Path("dimer_summary.json").write_text(
        json.dumps(
            {
                "calculation_type": "ase_dimer",
                "calculator_mode": mode_name,
                "converged": converged,
                "negative_curvature": curvature < 0.0,
                "curvature_eV_per_A2": curvature,
                "projected_max_force_eV_per_A": maximum_force(projected_forces),
                "physical_max_force_eV_per_A": maximum_force(physical_forces),
                "fmax_target_eV_per_A": FMAX,
                "optimizer_steps": optimizer.nsteps,
                "initial_displacement_A": INITIAL_DISPLACEMENT_A,
                "active_indices": ACTIVE_INDICES,
                "seed_file": SEED_FILE,
                "neighbor_files": [PREVIOUS_IMAGE_FILE, NEXT_IMAGE_FILE],
                "candidate_geometry": "candidate_ts.traj",
                "initial_mode_file": "initial_mode.csv",
                "transition_mode_file": "transition_mode.csv",
                "trajectory": "dimer_optimization.traj",
                "calculator": {
                    "vasp_settings": VASP_SETTINGS if mode_name == "vasp" else None,
                    "mlip_model": MLIP_MODEL_NAME if mode_name == "mlip" else None,
                    "mlip_task": MLIP_TASK_NAME if mode_name == "mlip" else None,
                    "mlip_device": MLIP_DEVICE if mode_name == "mlip" else None,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
