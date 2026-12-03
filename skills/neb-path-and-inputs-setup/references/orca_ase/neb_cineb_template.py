"""Runnable ORCA/ASE NEB/CI-NEB template for ATLAS jobs.

Copy this file to an attempt directory as ``run_calculation.py``. Provide
reactant and product geometries in the same directory, or edit REACTANT_XYZ and
PRODUCT_XYZ to point at prior optimized endpoint outputs.

Staging the Transition1x NEB -> CI-NEB recipe is two runs of this driver:
  run 1 (coarse): CLIMB=False, FMAX=0.5, leave INITIAL_PATH_XYZ empty;
  run 2 (refine): INITIAL_PATH_XYZ="neb_path.xyz" (from run 1), CLIMB=True,
                  FMAX=0.05.
The CI-NEB phase must start from the relaxed coarse path, so run 2 reads that
path instead of re-interpolating from the endpoints.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any


REACTANT_XYZ = "reactant.xyz"
PRODUCT_XYZ = "product.xyz"
# Optional multi-image path to resume from (e.g. a converged coarse-NEB
# "neb_path.xyz"). When set, images are read from this file instead of being
# re-interpolated from the endpoints. Required for the CI-NEB refinement phase.
INITIAL_PATH_XYZ = ""
METHOD = "wB97X 6-31G(d) TightSCF"
CHARGE = 0
MULTIPLICITY = 1
# Moving/interior NEB images. This is deliberately required: it controls both
# the path length and how the total ORCA process budget is split across images.
N_ACTIVE_IMAGES = 8
CLIMB = False
FMAX = 0.05
STEPS = 200
MAXSTEP = 0.03  # BFGS max step (A); matches the Transition1x optimizer settings


def orca_command(default: str = "orca") -> str:
    # Full path is required for parallel ORCA; fall back to the bare name when
    # the executable is not yet on PATH.
    command = os.environ.get("ATLAS_ORCA_COMMAND", default).strip() or default
    if os.path.isabs(command):
        return command
    return shutil.which(command) or command


def total_cores(default: int = 1) -> int:
    raw = os.environ.get("ATLAS_ORCA_NPROCS")
    return int(raw) if raw else default


def orca_nprocs_per_image() -> int:
    if N_ACTIVE_IMAGES <= 0:
        raise ValueError(f"N_ACTIVE_IMAGES must be positive, got {N_ACTIVE_IMAGES}")
    total = total_cores()
    if total < N_ACTIVE_IMAGES:
        raise ValueError(
            f"ATLAS_ORCA_NPROCS={total} is smaller than "
            f"N_ACTIVE_IMAGES={N_ACTIVE_IMAGES}; reduce the image count or "
            "request more ORCA processes"
        )
    if total % N_ACTIVE_IMAGES != 0:
        raise ValueError(
            f"ATLAS_ORCA_NPROCS={total} is not divisible by "
            f"N_ACTIVE_IMAGES={N_ACTIVE_IMAGES}; choose a total process budget "
            "that splits evenly across active NEB images"
        )
    return total // N_ACTIVE_IMAGES


def parallel_metadata() -> dict[str, int]:
    per_image = orca_nprocs_per_image()
    used = per_image * N_ACTIVE_IMAGES
    total = total_cores()
    return {
        "total_orca_nprocs": total,
        "n_active_images": N_ACTIVE_IMAGES,
        "orca_nprocs_per_image": per_image,
        "used_orca_nprocs": used,
        "unused_orca_nprocs": total - used,
    }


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


def neb_projected_max_forces(neb: Any, images: list[Any]) -> list[float | None]:
    import numpy as np

    projected_forces = neb.get_forces()
    values: list[float | None] = [None]
    offset = 0
    for image in images[1:-1]:
        next_offset = offset + len(image)
        image_forces = projected_forces[offset:next_offset]
        values.append(
            float(np.linalg.norm(image_forces, axis=1).max())
            if len(image_forces)
            else 0.0
        )
        offset = next_offset
    values.append(None)
    return values


def gradient_simple_input() -> str:
    return METHOD if "engrad" in METHOD.lower().split() else f"{METHOD} EnGrad"


def build_calculator(label: str):
    from ase.calculators.orca import ORCA, OrcaProfile

    nprocs = orca_nprocs_per_image()
    return ORCA(
        profile=OrcaProfile(command=orca_command()),
        directory=label,
        charge=CHARGE,
        mult=MULTIPLICITY,
        orcasimpleinput=gradient_simple_input(),
        orcablocks=f"%pal nprocs {nprocs} end\n\n%scf\n  MaxIter 300\nend",
    )


def build_neb(images: list[Any]):
    from ase.mep import NEB

    actual_active_images = len(images) - 2
    if actual_active_images != N_ACTIVE_IMAGES:
        raise ValueError(
            f"N_ACTIVE_IMAGES={N_ACTIVE_IMAGES} does not match "
            f"the {actual_active_images} moving images in the path"
        )
    return NEB(images, climb=CLIMB, parallel=True)


def main() -> None:
    from ase.io import read, write
    from ase.mep import NEB
    from ase.optimize import BFGS

    if INITIAL_PATH_XYZ:
        images = read(INITIAL_PATH_XYZ, index=":")
    else:
        initial = read(REACTANT_XYZ)
        final = read(PRODUCT_XYZ)
        images = [initial.copy()]
        images.extend(initial.copy() for _ in range(N_ACTIVE_IMAGES))
        images.append(final.copy())
        idpp = NEB(images)
        idpp.interpolate(method="idpp")
        write("initial_idpp_path.xyz", images)

    last_index = len(images) - 1
    # Every image, endpoints included, needs a calculator before the band runs:
    # ASE's NEB.get_forces() evaluates the fixed endpoint energies on every
    # optimizer step to build the tangents, even though the endpoint forces are
    # excluded from the convergence check. Attaching them afterwards raises
    # "Atoms object has no calculator." on the first force evaluation.
    images[0].calc = build_calculator("orca_image_reactant")
    for image_index in range(1, last_index):
        images[image_index].calc = build_calculator(f"orca_image_{image_index:02d}")
    images[last_index].calc = build_calculator("orca_image_product")

    neb = build_neb(images)
    optimizer = BFGS(neb, trajectory="neb.traj", logfile="neb.log", maxstep=MAXSTEP)
    converged = bool(optimizer.run(fmax=FMAX, steps=STEPS))

    # Endpoints are fixed during the band optimization; reuse their single-point
    # energies so a barrier height can be reported.
    reactant_energy = float(images[0].get_potential_energy())
    product_energy = float(images[last_index].get_potential_energy())

    energies: list[float] = []
    raw_forces: list[float | None] = []
    projected_forces = neb_projected_max_forces(neb, images)
    for image_index, image in enumerate(images):
        energies.append(float(image.get_potential_energy()))
        raw_forces.append(None if image_index in (0, last_index) else max_force(image))

    interior = [
        (idx, energy)
        for idx, energy in enumerate(energies)
        if idx not in (0, last_index)
    ]
    ts_image_index, ts_energy = (
        max(interior, key=lambda item: item[1]) if interior else (None, None)
    )
    barrier_eV = None if ts_energy is None else ts_energy - reactant_energy

    write("neb_path.xyz", images)
    with Path("neb_energies.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image",
                "energy_eV",
                "raw_image_max_force_eV_per_Angstrom",
                "neb_projected_max_force_eV_per_Angstrom",
            ],
        )
        writer.writeheader()
        for image_index, (energy, raw_force, projected_force) in enumerate(
            zip(energies, raw_forces, projected_forces)
        ):
            writer.writerow(
                {
                    "image": image_index,
                    "energy_eV": energy,
                    "raw_image_max_force_eV_per_Angstrom": raw_force,
                    "neb_projected_max_force_eV_per_Angstrom": projected_force,
                }
            )
    atomic_write_json(
        "neb_summary.json",
        {
            "calculation_type": "neb",
            "climb": CLIMB,
            "converged": converged,
            "fmax_target": FMAX,
            "ts_image_index": ts_image_index,
            "barrier_eV": barrier_eV,
            "reactant_energy_eV": reactant_energy,
            "product_energy_eV": product_energy,
            "energies_eV": energies,
            "raw_image_max_forces_eV_per_Angstrom": raw_forces,
            "neb_projected_max_forces_eV_per_Angstrom": projected_forces,
            "final_neb_projected_fmax_eV_per_Angstrom": max(
                force for force in projected_forces if force is not None
            ),
            "path_geometry": "neb_path.xyz",
            "energy_table": "neb_energies.csv",
            "metadata": {
                "method": METHOD,
                "charge": CHARGE,
                "multiplicity": MULTIPLICITY,
                "n_active_images": N_ACTIVE_IMAGES,
                "maxstep": MAXSTEP,
                "initial_path": INITIAL_PATH_XYZ or "idpp",
                "orca_command": orca_command(),
                **parallel_metadata(),
            },
        },
    )


if __name__ == "__main__":
    main()
