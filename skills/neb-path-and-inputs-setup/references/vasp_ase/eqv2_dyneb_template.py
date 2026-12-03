"""Editable FairChem v1 EqV2 20-image DyNEB starting point.

Copy and adapt this file as the attempt-local ``run_calculation.py`` when the
run instructions request this protocol. It is reference material, not a
backend-selected entrypoint or a mandatory TS-search workflow.

How to read the result. ``DyNEB.get_residual()`` is the maximum NEB force over
the *whole band*. With energy-weighted springs and dynamic relaxation the
flank images (steep ascent, flat product basin) routinely stay above the
target long after the climbing image has converged, so a stage that exhausts
its step limit is not by itself a failed search. The summary therefore also
records the climbing image's own physical force and a
``saddle_region_converged`` flag. That flag only says the highest-energy image
is interior and its physical force is below ``CLIMB_FMAX``; it does not require
the complete band to have exactly one interior maximum. Lower-energy extrema
outside the chemically defined transition region are allowed when
``band_fidelity.py`` still passes the single-step and energy criteria.
Global-profile extrema are recorded only as descriptive diagnostics. Conversely,
``converged`` is the optimizer's canonical numerical result and must not be
overridden solely because the raw whole-band residual is larger than the
target. Neither convergence signal says anything about chemical fidelity,
which remains a separate check (``band_fidelity.py``).

The optimizer is stopped early when its logged fmax has taken at most two
distinct values for ``OSCILLATION_STEPS`` consecutive steps (the check the
static NEBscape workflow uses). See the NEBscape license in
``THIRD_PARTY_NOTICES.md`` at the root of the repository.

Every ``CHECKPOINT_INTERVAL`` steps the current band is written to
``<stage>_band_latest.traj`` with a ``<stage>_progress.json`` beside it, so a
job killed at its wall-time limit still leaves a band to analyse. When
``neb_summary.json`` is absent, read the progress file: ``complete`` is false
and ``band_file`` names the last checkpoint.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.mep import DyNEB
from ase.mep.neb import idpp_interpolate, interpolate
from ase.optimize import FIRE


INITIAL_FILE = "initial.traj"
FINAL_FILE = "final.traj"
N_INTERMEDIATE_IMAGES = 18
USE_TAG_ZERO_CONSTRAINT = True  # Recommended starting choice; edit if justified.

METHOD = "eb"
DYNAMIC_RELAXATION = True
SCALE_FMAX = 1.0
INITIAL_SPRING = 1.0
SPRING_MIN = 0.1
SPRING_MAX = 4.0
SPRING_UPDATE_INTERVAL = 40

IDPP_FMAX = 0.1
IDPP_STEPS = 100
NONCLIMB_FMAX = 0.2
NONCLIMB_STEPS = 300
CLIMB_FMAX = 0.05
CLIMB_STEPS = 500
OSCILLATION_STEPS = 15  # abort a stage whose fmax repeats for this many steps
CHECKPOINT_INTERVAL = 10  # write the current band and progress every N steps


class Checkpoint:
    """Write ``<stage>_band_latest.traj`` and ``<stage>_progress.json`` periodically.

    A wall-time kill then leaves a usable band and a partial summary instead of
    only the raw optimizer trajectory. Attach with ``interval=CHECKPOINT_INTERVAL``.
    """

    def __init__(self, neb: DyNEB, optimizer, name: str, fixed: np.ndarray):
        self.neb = neb
        self.optimizer = optimizer
        self.name = name
        self.fixed = fixed

    def __call__(self) -> None:
        images = self.neb.images
        energies = np.array([image.get_potential_energy() for image in images])
        peak = int(np.argmax(energies))
        write(f"{self.name}_band_latest.traj", images)
        progress = {
            "stage": self.name,
            "optimizer_steps": int(self.optimizer.get_number_of_steps()),
            "max_neb_force_eV_per_A": float(self.neb.get_residual()),
            "energies_eV": energies.tolist(),
            "peak_image": peak,
            "band_file": f"{self.name}_band_latest.traj",
            "complete": False,
        }
        Path(f"{self.name}_progress.json").write_text(
            json.dumps(progress, indent=2) + "\n", encoding="utf-8"
        )


class OscillationAbort(RuntimeError):
    """Raised by the observer when the optimizer has stopped making progress."""


class AbortOnOscillation:
    """Stop FIRE when its fmax has taken <= 2 distinct values for N steps.

    Mirrors the abort check in the NEBscape reference workflow. Attach with
    ``optimizer.attach(check, interval=1)``; the observer raises
    ``OscillationAbort`` from inside ``optimizer.run`` so the caller can record
    the stage as ``oscillation_abort`` and still write the band.
    """

    def __init__(self, neb: DyNEB, n_failed_steps: int = OSCILLATION_STEPS):
        self.neb = neb
        self.n_failed_steps = n_failed_steps
        self.history: list[float] = []

    def __call__(self) -> None:
        forces = self.neb.get_forces()
        fmax = float(np.sqrt((forces**2).sum(axis=1).max()))
        self.history.append(round(fmax, 8))
        recent = self.history[-self.n_failed_steps :]
        if len(self.history) > self.n_failed_steps and len(set(recent)) <= 2:
            raise OscillationAbort(
                f"fmax has taken {len(set(recent))} distinct values over the last "
                f"{self.n_failed_steps} steps ({recent[-1]:.4f} eV/A)"
            )


def per_image_physical_fmax(images, fixed: np.ndarray) -> list[float]:
    """Max physical force per image over the mobile atoms (not NEB-projected)."""
    mobile = np.ones(len(images[0]), dtype=bool)
    mobile[fixed] = False
    values = []
    for image in images:
        forces = np.asarray(image.get_forces(apply_constraint=False))
        values.append(float(np.linalg.norm(forces[mobile], axis=1).max()))
    return values


def _same_endpoint_geometry(left, right) -> bool:
    return bool(
        np.array_equal(left.numbers, right.numbers)
        and np.array_equal(left.positions, right.positions)
        and np.array_equal(left.cell.array, right.cell.array)
        and np.array_equal(left.pbc, right.pbc)
    )


def _fixed_indices(initial, final) -> np.ndarray:
    if not USE_TAG_ZERO_CONSTRAINT:
        return np.empty(0, dtype=int)
    if "tags" not in initial.arrays or "tags" not in final.arrays:
        raise ValueError("tag-zero constraints requested but endpoint tags are absent")
    if not np.array_equal(initial.get_tags(), final.get_tags()):
        raise ValueError("endpoint tags differ despite the fixed index mapping")
    return np.flatnonzero(initial.get_tags() == 0)


def build_images(initial, final) -> tuple[list, np.ndarray]:
    """Build 20 images without modifying the supplied endpoint geometries."""
    if len(initial) != len(final) or not np.array_equal(initial.numbers, final.numbers):
        raise ValueError("the endpoints must have the same index-aligned atoms")
    if not np.array_equal(initial.cell.array, final.cell.array):
        raise ValueError("the endpoint cells must match")
    if not np.array_equal(initial.pbc, final.pbc):
        raise ValueError("the endpoint PBC flags must match")

    fixed = _fixed_indices(initial, final)
    images = [initial.copy()]
    images.extend(initial.copy() for _ in range(N_INTERMEDIATE_IMAGES))
    images.append(final.copy())

    if USE_TAG_ZERO_CONSTRAINT:
        for image in images:
            image.set_constraint(FixAtoms(indices=fixed))

    interpolate(images, mic=True, apply_constraint=False)
    idpp_interpolate(
        images,
        mic=True,
        fmax=IDPP_FMAX,
        steps=IDPP_STEPS,
        traj="idpp_optimization.traj",
        log="idpp.log",
    )
    return images, fixed


def attach_calculators(images) -> None:
    """Attach the one shared FairChem v1 calculator required by this protocol."""
    from calculator_factory import (  # Copy the factory beside this entrypoint.
        calculator_mode,
        load_mlip_resource,
        make_calculator,
        mlip_runtime,
    )

    if calculator_mode() != "mlip" or mlip_runtime() != "fairchem_v1":
        raise RuntimeError("this template requires vasp_ase MLIP/FairChem v1 mode")
    calculator = load_mlip_resource()
    for index, image in enumerate(images):
        image.calc = make_calculator(
            f"calculators/image_{index:02d}", mlip_resource=calculator
        )


def energy_weighted_springs(
    energies: np.ndarray, *, k_min: float = SPRING_MIN, k_max: float = SPRING_MAX
) -> list[float]:
    """Return one energy-weighted spring constant per neighboring image pair."""
    energies = np.asarray(energies, dtype=float)
    if energies.ndim != 1 or len(energies) < 2:
        raise ValueError("at least two image energies are required")
    if not np.all(np.isfinite(energies)):
        raise ValueError("cannot update springs from non-finite energies")

    reference = float(max(energies[0], energies[-1]))
    maximum = float(np.max(energies))
    span = maximum - reference
    delta_k = k_max - k_min
    springs = []
    for left, right in zip(energies[:-1], energies[1:]):
        pair_energy = float(max(left, right))
        if pair_energy > reference and span > 0.0:
            spring = k_max - delta_k * (maximum - pair_energy) / span
        else:
            spring = k_min
        springs.append(float(spring))
    return springs


def update_springs(neb: DyNEB) -> None:
    energies = np.array([image.get_potential_energy() for image in neb.images])
    neb.k = energy_weighted_springs(energies)


def make_neb(images, *, climb: bool, fmax: float) -> DyNEB:
    # ASE requires DyNEB.fmax to match the optimizer's stage-specific target.
    return DyNEB(
        images,
        k=INITIAL_SPRING,
        fmax=fmax,
        climb=climb,
        parallel=False,
        dynamic_relaxation=DYNAMIC_RELAXATION,
        scale_fmax=SCALE_FMAX,
        method=METHOD,
        allow_shared_calculator=True,
    )


def run_stage(
    images, fixed: np.ndarray, *, name: str, climb: bool, fmax: float, steps: int
) -> tuple[DyNEB, dict]:
    neb = make_neb(images, climb=climb, fmax=fmax)
    optimizer = FIRE(
        neb,
        trajectory=f"{name}_optimization.traj",
        logfile=f"{name}.log",
    )
    # Bind with a closure rather than attach(..., neb=neb): an adapted copy that
    # drops the keyword fails only once the band is already running.
    optimizer.attach(lambda: update_springs(neb), interval=SPRING_UPDATE_INTERVAL)
    optimizer.attach(AbortOnOscillation(neb), interval=1)
    optimizer.attach(
        Checkpoint(neb, optimizer, name, fixed), interval=CHECKPOINT_INTERVAL
    )
    stage_status = "completed"
    converged = False
    try:
        converged = optimizer.run(fmax=fmax, steps=steps)
    except OscillationAbort as exc:
        stage_status = f"oscillation_abort: {exc}"
    write(f"{name}_band.traj", images)
    Checkpoint(neb, optimizer, name, fixed)()
    progress_path = Path(f"{name}_progress.json")
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    progress.update({"complete": True, "stage_status": stage_status, "band_file": f"{name}_band.traj"})
    progress_path.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")

    energies = np.array([image.get_potential_energy() for image in images])
    peak = int(np.argmax(energies))
    physical_fmax = per_image_physical_fmax(images, fixed)
    residuals = getattr(neb, "residuals", None)
    interior_maxima = [
        i for i in range(1, len(images) - 1)
        if energies[i] >= energies[i - 1] and energies[i] >= energies[i + 1]
    ]
    saddle_region_force_converged = bool(
        0 < peak < len(images) - 1 and physical_fmax[peak] < CLIMB_FMAX
    )
    return neb, {
        "converged": bool(converged),
        "stage_status": stage_status,
        "optimizer_steps": int(optimizer.get_number_of_steps()),
        "fmax_target_eV_per_A": fmax,
        "step_limit": steps,
        "max_neb_force_eV_per_A": float(neb.get_residual()),
        "neb_residual_per_image_eV_per_A": (
            [float(value) for value in residuals] if residuals is not None else None
        ),
        "physical_fmax_per_image_eV_per_A": physical_fmax,
        "peak_image": peak,
        "peak_image_physical_fmax_eV_per_A": physical_fmax[peak],
        "global_profile_interior_maxima": interior_maxima,
        "saddle_region_force_converged": saddle_region_force_converged,
        # Backward-compatible name. Chemical fidelity is evaluated separately.
        "saddle_region_converged": saddle_region_force_converged,
    }


def write_results(images, neb: DyNEB, summary: dict) -> None:
    energies = [float(image.get_potential_energy()) for image in images]
    write("neb_path.traj", images)
    with Path("neb_energies.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "energy_eV", "relative_energy_eV"])
        writer.writerows(
            (i, energy, energy - energies[0]) for i, energy in enumerate(energies)
        )

    summary.update(
        {
            "energies_eV": energies,
            "peak_image": int(np.argmax(energies)),
            "final_max_neb_force_eV_per_A": float(neb.get_residual()),
        }
    )
    Path("neb_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    initial = read(INITIAL_FILE)
    final = read(FINAL_FILE)
    initial_reference = initial.copy()
    final_reference = final.copy()

    images, fixed = build_images(initial, final)
    attach_calculators(images)
    _, nonclimbing = run_stage(
        images,
        fixed,
        name="nonclimbing",
        climb=False,
        fmax=NONCLIMB_FMAX,
        steps=NONCLIMB_STEPS,
    )
    final_neb, climbing = run_stage(
        images,
        fixed,
        name="climbing",
        climb=True,
        fmax=CLIMB_FMAX,
        steps=CLIMB_STEPS,
    )
    endpoints_preserved = _same_endpoint_geometry(
        images[0], initial_reference
    ) and _same_endpoint_geometry(images[-1], final_reference)
    if not endpoints_preserved:
        raise RuntimeError("the fixed endpoint geometry changed during the protocol")

    write_results(
        images,
        final_neb,
        {
            "protocol": "fairchem_v1_eqv2_20_image_dyneb_starting_point",
            "image_count": len(images),
            "interior_image_count": N_INTERMEDIATE_IMAGES,
            "endpoints_preserved": endpoints_preserved,
            "tag_zero_constraint_used": USE_TAG_ZERO_CONSTRAINT,
            "fixed_atom_indices": fixed.tolist(),
            "settings": {
                "method": METHOD,
                "dynamic_relaxation": DYNAMIC_RELAXATION,
                "scale_fmax": SCALE_FMAX,
                "spring_min_eV_per_A2": SPRING_MIN,
                "spring_max_eV_per_A2": SPRING_MAX,
                "spring_update_interval": SPRING_UPDATE_INTERVAL,
                "idpp_fmax_eV_per_A": IDPP_FMAX,
                "idpp_step_limit": IDPP_STEPS,
                "parallel": False,
                "allow_shared_calculator": True,
            },
            "nonclimbing": nonclimbing,
            "climbing": climbing,
        },
    )


if __name__ == "__main__":
    main()
