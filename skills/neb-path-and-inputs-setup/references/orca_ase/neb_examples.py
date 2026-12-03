"""Composable ORCA/ASE NEB and CI-NEB examples."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Callable

from orca_ase_driver_utils import atomic_write_json, max_force, orca_nprocs, write_atoms


def neb_nprocs_per_image(n_active_images: int, *, total_nprocs: int | None = None) -> int:
    """Return ORCA processes per moving image for threaded NEB parallelism.

    ``ATLAS_ORCA_NPROCS`` is treated as the total process budget for this NEB
    job. The returned value is the per-image ``%pal nprocs`` count.
    """

    if n_active_images <= 0:
        raise ValueError(f"n_active_images must be positive, got {n_active_images}")
    total = total_nprocs if total_nprocs is not None else orca_nprocs()
    if total <= 0:
        raise ValueError(f"total_nprocs must be positive, got {total}")
    if total < n_active_images:
        raise ValueError(
            f"total_nprocs={total} is smaller than n_active_images={n_active_images}; "
            "reduce the image count or request more ORCA processes"
        )
    if total % n_active_images != 0:
        raise ValueError(
            f"total_nprocs={total} is not divisible by "
            f"n_active_images={n_active_images}; choose a total process budget "
            "that splits evenly across active NEB images"
        )
    return total // n_active_images


def neb_parallel_metadata(n_active_images: int, *, total_nprocs: int | None = None) -> dict[str, int]:
    """Describe the NEB image-level split used for ORCA parallelism."""

    total = total_nprocs if total_nprocs is not None else orca_nprocs()
    per_image = neb_nprocs_per_image(n_active_images, total_nprocs=total)
    used = per_image * n_active_images
    return {
        "total_orca_nprocs": int(total),
        "n_active_images": int(n_active_images),
        "orca_nprocs_per_image": int(per_image),
        "used_orca_nprocs": int(used),
        "unused_orca_nprocs": int(total - used),
    }


def make_idpp_images(initial: Any, final: Any, *, n_intermediate: int) -> list[Any]:
    """Create IDPP-interpolated NEB images from endpoint Atoms objects."""

    from ase.mep import NEB

    images = [initial.copy()]
    images.extend(initial.copy() for _ in range(n_intermediate))
    images.append(final.copy())
    neb = NEB(images)
    neb.interpolate(method="idpp")
    return images


def attach_image_calculators(
    images: list[Any],
    calculator_factory: Callable[[int], Any],
    *,
    include_endpoints: bool = False,
) -> None:
    """Attach independent calculators to NEB images.

    Use a different ORCA label and directory per image. Reusing one ORCA
    calculator across images can corrupt scratch files and outputs.
    """

    start = 0 if include_endpoints else 1
    stop = len(images) if include_endpoints else len(images) - 1
    for image_index in range(start, stop):
        images[image_index].calc = calculator_factory(image_index)


def run_neb(
    images: list[Any],
    *,
    n_active_images: int,
    trajectory_path: str | Path = "neb.traj",
    logfile_path: str | Path = "neb.log",
    fmax: float = 0.05,
    steps: int = 200,
    climb: bool = False,
    endpoint_energies_eV: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Run ASE NEB/CI-NEB and return a small result dictionary."""

    from ase.mep import NEB
    from ase.optimize import BFGS

    actual_active_images = len(images) - 2
    if actual_active_images != n_active_images:
        raise ValueError(
            f"n_active_images={n_active_images} does not match "
            f"the {actual_active_images} moving images in the path"
        )

    neb = NEB(images, climb=climb, parallel=True)
    optimizer = BFGS(
        neb,
        trajectory=str(trajectory_path),
        logfile=str(logfile_path),
    )
    converged = bool(optimizer.run(fmax=fmax, steps=steps))
    energies = collect_image_energies(images, endpoint_energies_eV=endpoint_energies_eV)
    raw_forces = collect_image_forces(images)
    projected_forces = collect_neb_projected_forces(neb, images)
    return {
        "images": images,
        "converged": converged,
        "climb": climb,
        "fmax_target": fmax,
        "parallel": True,
        "n_active_images": n_active_images,
        "neb_parallel": neb_parallel_metadata(n_active_images),
        "energies_eV": energies,
        "raw_image_max_forces_eV_per_Angstrom": raw_forces,
        "neb_projected_max_forces_eV_per_Angstrom": projected_forces,
        "final_neb_projected_fmax_eV_per_Angstrom": max(
            force for force in projected_forces if force is not None
        ),
    }


def collect_image_energies(
    images: list[Any],
    *,
    endpoint_energies_eV: tuple[float, float] | None = None,
) -> list[float | None]:
    """Collect per-image energies, tolerating fixed endpoints without calcs."""

    energies: list[float | None] = []
    last_index = len(images) - 1
    for image_index, image in enumerate(images):
        if endpoint_energies_eV is not None and image_index == 0:
            energies.append(float(endpoint_energies_eV[0]))
        elif endpoint_energies_eV is not None and image_index == last_index:
            energies.append(float(endpoint_energies_eV[1]))
        elif image.calc is None:
            energies.append(None)
        else:
            energies.append(float(image.get_potential_energy()))
    return energies


def collect_image_forces(images: list[Any]) -> list[float | None]:
    """Collect raw per-image max forces, tolerating fixed endpoints without calcs."""

    forces: list[float | None] = []
    for image in images:
        if image.calc is None:
            forces.append(None)
        else:
            forces.append(max_force(image))
    return forces


def collect_neb_projected_forces(neb: Any, images: list[Any]) -> list[float | None]:
    """Collect per-image max NEB-projected forces used by ASE convergence."""

    import numpy as np

    projected_forces = neb.get_forces()
    forces: list[float | None] = [None]
    offset = 0
    for image in images[1:-1]:
        next_offset = offset + len(image)
        image_forces = projected_forces[offset:next_offset]
        forces.append(
            float(np.linalg.norm(image_forces, axis=1).max())
            if len(image_forces)
            else 0.0
        )
        offset = next_offset
    forces.append(None)
    return forces


def relative_energies(energies: list[float | None]) -> list[float | None]:
    """Return energies relative to the first image when possible."""

    if not energies:
        return []
    reference = energies[0]
    if reference is None:
        return [None for _ in energies]
    if any(energy is None for energy in energies):
        return [None if energy is None else energy - reference for energy in energies]
    return [energy - reference for energy in energies]


def write_neb_outputs(
    result: dict[str, Any],
    *,
    summary_path: str | Path = "neb_summary.json",
    energies_path: str | Path = "neb_energies.csv",
    path_xyz: str | Path = "neb_path.xyz",
    metadata: dict[str, Any] | None = None,
) -> None:
    """Write structured NEB outputs for later ATLAS turns."""

    images = result["images"]
    energies = result["energies_eV"]
    rel = relative_energies(energies)
    raw_forces = result["raw_image_max_forces_eV_per_Angstrom"]
    projected_forces = result["neb_projected_max_forces_eV_per_Angstrom"]

    write_atoms(path_xyz, images)
    with Path(energies_path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image",
                "energy_eV",
                "relative_energy_eV",
                "raw_image_max_force_eV_per_Angstrom",
                "neb_projected_max_force_eV_per_Angstrom",
            ],
        )
        writer.writeheader()
        for image_index, (energy, relative, raw_force, projected_force) in enumerate(
            zip(energies, rel, raw_forces, projected_forces)
        ):
            writer.writerow(
                {
                    "image": image_index,
                    "energy_eV": energy,
                    "relative_energy_eV": relative,
                    "raw_image_max_force_eV_per_Angstrom": raw_force,
                    "neb_projected_max_force_eV_per_Angstrom": projected_force,
                }
            )

    interior = [(index, energy) for index, energy in enumerate(rel[1:-1], start=1) if energy is not None]
    ts_image_index = max(interior, key=lambda item: item[1])[0] if interior else None
    summary = {
        "calculation_type": "neb",
        "converged": result["converged"],
        "climb": result["climb"],
        "fmax_target": result["fmax_target"],
        "parallel": result.get("parallel", False),
        "n_active_images": result.get("n_active_images"),
        "neb_parallel": result.get("neb_parallel"),
        "ts_image_index": ts_image_index,
        "energies_eV": energies,
        "relative_energies_eV": rel,
        "raw_image_max_forces_eV_per_Angstrom": raw_forces,
        "neb_projected_max_forces_eV_per_Angstrom": projected_forces,
        "final_neb_projected_fmax_eV_per_Angstrom": result[
            "final_neb_projected_fmax_eV_per_Angstrom"
        ],
        "path_geometry": str(path_xyz),
        "energy_table": str(energies_path),
    }
    if metadata:
        summary["metadata"] = metadata
    atomic_write_json(summary_path, summary)
