"""Starter entrypoint for an agent-authored bond-aware Sella/VASP attempt.

Copy this file into a fresh attempt as ``run_calculation.py`` and review it together
with the calculation-specific VASP inputs and ``sella_settings.json``. ATLAS
launches this file; it is not imported by the VASP backend.

On August 4, 2026, we adapted the bond-aware Hessian observer from ARKIMEDE commit
3024e6800abf168e72246e576f35264569c14371, ``arkimede/workflow/sella.py``,
https://github.com/raffaelecheula/arkimede, licensed under GPL-3.0. The complete
license is bundled with the Sella skill.
"""

# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SELLA_VARIANT = "bond_aware"
DRIVER_CONTRACT_VERSION = "atlas-sella-driver-v1"
SETTINGS_FILE = "sella_settings.json"
BA_ALGORITHM_VERSION = "arkimede-ba-sella-3024e680"
BA_SOURCE_COMMIT = "3024e6800abf168e72246e576f35264569c14371"
BA_CURVATURE_DECREMENT = 1.0
BA_OVERLAP_TARGET = 0.5
BA_MAX_UPDATES = 10_000
BA_SMOOTH_THRESHOLD = True

EXIT_CODES = {
    "converged": 0,
    "optimizer_step_limit": 20,
    "force_evaluation_budget": 21,
    "vasp_failure": 30,
    "driver_error": 40,
}
VASP_OUTPUTS = (
    "OUTCAR",
    "vasprun.xml",
    "OSZICAR",
    "CONTCAR",
    "XDATCAR",
    "vasp_eval.stdout",
    "vasp_eval.stderr",
)
MPI_IDENTITY_PREFIXES = ("OMPI_", "PMI_", "PMIX_", "PRTE_", "SLURM_")


class ForceEvaluationBudgetExceeded(RuntimeError):
    pass


class VaspEvaluationError(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def append_durable_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def child_mpi_environment() -> dict[str, str]:
    return {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(MPI_IDENTITY_PREFIXES)
        and key not in {"MPI_LOCALRANKID", "MPI_LOCALNRANKS"}
    }


def required_vasp_command() -> str:
    value = os.environ.get("ATLAS_VASP_COMMAND", "")
    path = Path(value)
    if not value or not path.is_absolute() or ".." in path.parts:
        raise ValueError("ATLAS_VASP_COMMAND must be an absolute executable path")
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"ATLAS_VASP_COMMAND is not executable: {value}")
    return value


def load_settings(root: Path) -> dict[str, Any]:
    path = root / SETTINGS_FILE
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("sella_settings.json must contain a JSON object")
    if set(payload) != {
        "variant",
        "fmax_eV_A",
        "max_optimizer_steps",
        "max_force_evaluations",
        "target_bonds",
        "bond_provenance_file",
    }:
        raise ValueError(
            "bond-aware Sella settings contain missing or unexpected fields"
        )
    if payload["variant"] != SELLA_VARIANT:
        raise ValueError("Sella settings variant does not match this driver")
    fmax = payload["fmax_eV_A"]
    if isinstance(fmax, bool) or not isinstance(fmax, (int, float)):
        raise ValueError("fmax_eV_A must be a positive finite number")
    if not math.isfinite(float(fmax)) or float(fmax) <= 0:
        raise ValueError("fmax_eV_A must be a positive finite number")
    for name in (
        "max_optimizer_steps",
        "max_force_evaluations",
    ):
        value = payload[name]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    payload["target_bonds"] = validate_target_bonds(payload["target_bonds"])
    provenance_file = payload["bond_provenance_file"]
    if not isinstance(provenance_file, str) or not provenance_file.strip():
        raise ValueError("bond_provenance_file must be a nonempty relative path")
    provenance_path = Path(provenance_file)
    if provenance_path.is_absolute() or ".." in provenance_path.parts:
        raise ValueError("bond_provenance_file must stay inside the attempt")
    return payload


def validate_target_bonds(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ValueError("target_bonds must be a nonempty list")
    normalized: list[dict[str, Any]] = []
    provenance_ids: set[str] = set()
    pairs: set[tuple[int, int]] = set()
    for item in value:
        if not isinstance(item, dict) or set(item) != {
            "provenance_id",
            "atom_indices",
            "change",
        }:
            raise ValueError("each target bond must contain the closed bond schema")
        provenance_id = item["provenance_id"]
        if not isinstance(provenance_id, str) or not provenance_id.strip():
            raise ValueError("target-bond provenance_id must be nonempty")
        if provenance_id in provenance_ids:
            raise ValueError(f"duplicate target-bond provenance_id: {provenance_id}")
        provenance_ids.add(provenance_id)
        indices = item["atom_indices"]
        if (
            not isinstance(indices, list)
            or len(indices) != 2
            or any(isinstance(index, bool) or not isinstance(index, int) for index in indices)
            or any(index < 0 for index in indices)
            or indices[0] == indices[1]
        ):
            raise ValueError("target-bond atom_indices must be two distinct nonnegative integers")
        pair = tuple(sorted(indices))
        if pair in pairs:
            raise ValueError(f"duplicate or conflicting target-bond pair: {pair}")
        pairs.add(pair)
        change = item["change"]
        if change not in {"form", "break"}:
            raise ValueError("target-bond change must be 'form' or 'break'")
        normalized.append(
            {
                "provenance_id": provenance_id,
                "atom_indices": list(indices),
                "change": change,
            }
        )
    return normalized


def read_poscar_free_dofs(path: Path) -> tuple[int, tuple[bool, ...]]:
    lines = [line.split() for line in path.read_text(encoding="utf-8").splitlines()]
    if len(lines) < 8:
        raise ValueError("POSCAR is too short")
    count_index = 5 if all(token.lstrip("+-").isdigit() for token in lines[5]) else 6
    try:
        counts = [int(token) for token in lines[count_index]]
    except ValueError as exc:
        raise ValueError("POSCAR atom counts are invalid") from exc
    atom_count = sum(counts)
    if atom_count <= 0:
        raise ValueError("POSCAR contains no atoms")
    cursor = count_index + 1
    selective = lines[cursor] and lines[cursor][0].lower().startswith("s")
    if selective:
        cursor += 1
    cursor += 1  # coordinate-system line
    coordinates = lines[cursor : cursor + atom_count]
    if len(coordinates) != atom_count:
        raise ValueError("POSCAR coordinate count does not match atom counts")
    free: list[bool] = []
    for tokens in coordinates:
        if len(tokens) < 3:
            raise ValueError("POSCAR coordinate row is incomplete")
        if not selective:
            free.extend((True, True, True))
            continue
        if len(tokens) < 6:
            raise ValueError("selective-dynamics row lacks three flags")
        flags = tuple(token.lower() == "t" for token in tokens[3:6])
        if any(token.lower() not in {"t", "f"} for token in tokens[3:6]):
            raise ValueError("selective-dynamics flags must be T or F")
        free.extend(flags)
    return atom_count, tuple(free)


def read_modecar(path: Path, atom_count: int) -> list[float]:
    try:
        values = [float(token) for token in path.read_text(encoding="utf-8").split()]
    except ValueError as exc:
        raise ValueError("MODECAR contains a nonnumeric value") from exc
    if len(values) != 3 * atom_count:
        raise ValueError(f"MODECAR must contain exactly {3 * atom_count} values")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("MODECAR contains nonfinite values")
    return values


def safe_attempt_input(root: Path, relative_path: str, label: str) -> Path:
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError(f"{label} must be a nonempty relative path")
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{label} must be a relative path inside the attempt")
    path = root / relative
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be a non-symlinked regular file")
    try:
        inside = path.resolve().is_relative_to(root.resolve())
    except OSError:
        inside = False
    if not inside:
        raise ValueError(f"{label} escapes the attempt directory")
    return path


def load_bond_provenance(
    root: Path,
    settings: dict[str, Any],
    current_atoms: Any,
) -> dict[str, Any]:
    import numpy as np
    from ase.io import read

    path = safe_attempt_input(
        root, settings["bond_provenance_file"], "bond provenance file"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected_fields = {
        "algorithm_version",
        "index_convention",
        "reviewed",
        "selection_rationale",
        "endpoints",
        "mapping",
        "atom_roles",
        "selected_bonds",
    }
    if not isinstance(payload, dict) or set(payload) != expected_fields:
        raise ValueError("bond provenance contains missing or unexpected fields")
    if payload["algorithm_version"] != BA_ALGORITHM_VERSION:
        raise ValueError("bond provenance names the wrong BA algorithm version")
    if payload["index_convention"] != "poscar_zero_based":
        raise ValueError("bond provenance must use zero-based POSCAR indices")
    if payload["reviewed"] is not True:
        raise ValueError("bond provenance must be explicitly agent-reviewed")
    rationale = payload["selection_rationale"]
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("bond provenance requires a selection rationale")

    endpoints = payload["endpoints"]
    if not isinstance(endpoints, dict) or set(endpoints) != {"initial", "final"}:
        raise ValueError("bond provenance requires initial and final endpoints")
    loaded_endpoints: dict[str, Any] = {}
    for endpoint_name in ("initial", "final"):
        endpoint = endpoints[endpoint_name]
        if not isinstance(endpoint, dict) or set(endpoint) != {"path", "sha256"}:
            raise ValueError(f"{endpoint_name} endpoint record is invalid")
        expected_hash = endpoint["sha256"]
        if (
            not isinstance(expected_hash, str)
            or len(expected_hash) != 64
            or any(character not in "0123456789abcdef" for character in expected_hash)
        ):
            raise ValueError(f"{endpoint_name} endpoint SHA-256 is invalid")
        endpoint_path = safe_attempt_input(
            root, endpoint["path"], f"{endpoint_name} bond endpoint"
        )
        if sha256_file(endpoint_path) != expected_hash:
            raise ValueError(f"{endpoint_name} bond endpoint hash does not match")
        loaded_endpoints[endpoint_name] = read(endpoint_path, format="vasp")

    initial = loaded_endpoints["initial"]
    final = loaded_endpoints["final"]
    atom_count = len(current_atoms)
    if len(initial) != atom_count or len(final) != atom_count:
        raise ValueError("bond endpoints and POSCAR must have the same atom count")
    initial_symbols = initial.get_chemical_symbols()
    if current_atoms.get_chemical_symbols() != initial_symbols:
        raise ValueError("POSCAR ordered species differ from the initial bond endpoint")
    for label, atoms in (("initial", initial), ("final", final)):
        if not np.array_equal(atoms.pbc, current_atoms.pbc):
            raise ValueError(f"{label} endpoint PBC differs from POSCAR")
        if not np.allclose(atoms.cell.array, current_atoms.cell.array, rtol=0.0, atol=1e-8):
            raise ValueError(f"{label} endpoint cell differs from POSCAR")

    mapping = payload["mapping"]
    if not isinstance(mapping, dict) or set(mapping) != {
        "method",
        "version",
        "initial_to_final",
        "ambiguous",
        "reviewed",
        "rationale",
    }:
        raise ValueError("bond provenance mapping record is invalid")
    if mapping["ambiguous"] is not False or mapping["reviewed"] is not True:
        raise ValueError("BA-Sella requires an unambiguous reviewed atom mapping")
    if any(
        not isinstance(mapping[field], str) or not mapping[field].strip()
        for field in ("method", "version", "rationale")
    ):
        raise ValueError("bond mapping method, version, and rationale are required")
    permutation = mapping["initial_to_final"]
    if (
        not isinstance(permutation, list)
        or any(isinstance(index, bool) or not isinstance(index, int) for index in permutation)
        or sorted(permutation) != list(range(atom_count))
    ):
        raise ValueError("initial_to_final must be a complete atom permutation")
    final_symbols = final.get_chemical_symbols()
    if any(
        initial_symbols[index] != final_symbols[permutation[index]]
        for index in range(atom_count)
    ):
        raise ValueError("atom mapping pairs different species")

    roles = payload["atom_roles"]
    if not isinstance(roles, list) or len(roles) != atom_count:
        raise ValueError("bond provenance requires one role per atom")
    role_by_index: dict[int, str] = {}
    for record in roles:
        if not isinstance(record, dict) or set(record) != {
            "atom_index",
            "role",
            "source",
            "rationale",
        }:
            raise ValueError("atom-role record is invalid")
        index = record["atom_index"]
        role = record["role"]
        if isinstance(index, bool) or not isinstance(index, int) or index in role_by_index:
            raise ValueError("atom-role indices must be unique integers")
        if role not in {"surface", "adsorbate_or_reactant"}:
            raise ValueError("BA-Sella does not accept unknown atom roles")
        if any(
            not isinstance(record[field], str) or not record[field].strip()
            for field in ("source", "rationale")
        ):
            raise ValueError("atom roles require source and rationale")
        role_by_index[index] = role
    if set(role_by_index) != set(range(atom_count)):
        raise ValueError("atom-role indices must cover the full POSCAR")

    selected = validate_target_bonds(payload["selected_bonds"])
    if selected != settings["target_bonds"]:
        raise ValueError("settings target_bonds differ from reviewed provenance")
    for bond in selected:
        roles_for_bond: list[str] = []
        for index in bond["atom_indices"]:
            if index >= atom_count:
                raise ValueError("target-bond atom index is outside POSCAR")
            roles_for_bond.append(role_by_index[index])
        if roles_for_bond == ["surface", "surface"]:
            raise ValueError(
                "BA-Sella excludes target bonds between two surface atoms"
            )
    return payload


def build_constraints(atoms: Any, free_dofs: tuple[bool, ...]) -> Any:
    from sella import Constraints

    atoms.set_constraint()
    constraints = Constraints(atoms)
    for flat_index, is_free in enumerate(free_dofs):
        if not is_free:
            atom_index, dimension = divmod(flat_index, 3)
            constraints.fix_translation(atom_index, dim=dimension)
    return constraints


def project_mode(mode: list[float], constraints: Any) -> tuple[Any, int]:
    import numpy as np
    from scipy.linalg import qr

    jacobian = constraints.jacobian()
    q, r, _ = qr(jacobian.T, mode="full", pivoting=True, check_finite=False)
    diagonal = np.abs(np.diag(r))
    constrained = 0
    if diagonal.size and diagonal[0] > 0:
        constrained = int(np.sum(diagonal > 1e-6 * diagonal[0]))
    free_basis = q[:, constrained:]
    projected = free_basis.T @ np.asarray(mode, dtype=float)
    norm = float(np.linalg.norm(projected))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("MODECAR is zero after fixed-DOF projection")
    return projected / norm, int(free_basis.shape[1])


def build_bond_direction(
    atoms: Any,
    target_bonds: list[dict[str, Any]],
    free_dofs: tuple[bool, ...],
) -> tuple[Any, list[dict[str, Any]]]:
    """Build ARKIMEDE's signed collective bond vector in Cartesian space."""
    import numpy as np

    vector = np.zeros((len(atoms), 3), dtype=float)
    distances: list[dict[str, Any]] = []
    for bond in target_bonds:
        index_a, index_b = bond["atom_indices"]
        displacement = np.asarray(
            atoms.get_distance(index_b, index_a, mic=True, vector=True),
            dtype=float,
        )
        distance = float(np.linalg.norm(displacement))
        if not math.isfinite(distance) or distance <= 1e-12:
            raise ValueError(
                f"target bond {bond['provenance_id']} has a zero/nonfinite MIC vector"
            )
        direction = displacement / distance
        sign = 1.0 if bond["change"] == "break" else -1.0
        vector[index_a] += direction * sign
        vector[index_b] -= direction * sign
        distances.append(
            {
                "provenance_id": bond["provenance_id"],
                "atom_indices": list(bond["atom_indices"]),
                "change": bond["change"],
                "distance_A": distance,
            }
        )
    flattened = vector.ravel()
    if flattened.shape != (len(free_dofs),):
        raise ValueError("bond vector and POSCAR free-DOF mask differ in size")
    flattened[np.logical_not(np.asarray(free_dofs, dtype=bool))] = 0.0
    norm = float(np.linalg.norm(flattened))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("collective bond vector cancels after fixed-DOF projection")
    return flattened / norm, distances


def apply_bond_aware_hessian_update(
    hessian: Any,
    bond_direction: Any,
    *,
    curvature_decrement: float = BA_CURVATURE_DECREMENT,
    overlap_target: float = BA_OVERLAP_TARGET,
    max_updates: int = BA_MAX_UPDATES,
    smooth_threshold: bool = BA_SMOOTH_THRESHOLD,
) -> tuple[Any, dict[str, Any]]:
    """Apply ARKIMEDE's bounded rank-one BA-Sella Hessian modification."""
    import numpy as np

    matrix = np.asarray(hessian, dtype=float).copy()
    direction = np.asarray(bond_direction, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Sella Hessian must be square")
    if direction.shape != (matrix.shape[0],):
        raise ValueError("bond vector dimension does not match Sella Hessian")
    if not np.isfinite(matrix).all() or not np.isfinite(direction).all():
        raise ValueError("BA-Sella Hessian inputs must be finite")
    if curvature_decrement <= 0 or not math.isfinite(curvature_decrement):
        raise ValueError("BA curvature decrement must be positive and finite")
    if not 0 <= overlap_target < 1 or not math.isfinite(overlap_target):
        raise ValueError("BA overlap target must be finite and in [0, 1)")
    if isinstance(max_updates, bool) or not isinstance(max_updates, int) or max_updates <= 0:
        raise ValueError("BA maximum update count must be a positive integer")

    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    overlap_before = float(abs(eigenvectors[:, 0] @ direction))
    effective_target = overlap_target
    if smooth_threshold:
        exponent = 2.0 + 1.0 / (1.0 - overlap_target) ** 2
        effective_target = float(
            (overlap_before**exponent + overlap_target**exponent)
            ** (1.0 / exponent)
        )
    outer = np.outer(direction, direction)
    overlap_after = overlap_before
    updates = 0
    while overlap_after < effective_target and updates < max_updates:
        matrix -= curvature_decrement * outer
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        overlap_after = float(abs(eigenvectors[:, 0] @ direction))
        updates += 1
    if overlap_after < effective_target:
        raise RuntimeError(
            "BA-Sella Hessian update did not reach its overlap target within "
            f"{max_updates} updates"
        )
    diagnostics = {
        "overlap_before": overlap_before,
        "overlap_after": overlap_after,
        "effective_overlap_target": effective_target,
        "rank_one_updates": updates,
        "total_curvature_decrement": updates * curvature_decrement,
        "lowest_eigenvalue_after": float(eigenvalues[0]),
    }
    return matrix, diagnostics


def bond_aware_hessian_observer(
    optimizer: Any,
    target_bonds: list[dict[str, Any]],
    free_dofs: tuple[bool, ...],
    summary: dict[str, Any],
    root: Path,
) -> None:
    hessian = optimizer.pes.H.B
    if hessian is None:
        return
    direction, distances = build_bond_direction(
        optimizer.atoms, target_bonds, free_dofs
    )
    updated, diagnostics = apply_bond_aware_hessian_update(hessian, direction)
    optimizer.pes.set_H(target=updated)
    ba = summary["ba_diagnostics"]
    ba["observer_calls"] += 1
    ba["total_rank_one_updates"] += diagnostics["rank_one_updates"]
    ba["last"] = {
        "optimizer_step": int(getattr(optimizer, "nsteps", 0)),
        "target_bond_distances": distances,
        **diagnostics,
    }
    record = {
        "algorithm_version": BA_ALGORITHM_VERSION,
        "timestamp": utc_now(),
        **ba["last"],
    }
    append_durable_jsonl(root / "ba_sella_updates.jsonl", record)
    summary["updated_at"] = record["timestamp"]
    atomic_write_json(root / "sella_summary.json", summary)


def patch_incar(path: Path, key: str, value: str) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    replacement = f"{key} = {value}"
    found = False
    updated: list[str] = []
    for line in lines:
        before_comment = line.split("!", 1)[0].split("#", 1)[0]
        if "=" in before_comment and before_comment.split("=", 1)[0].strip().upper() == key:
            if not found:
                updated.append(replacement)
                found = True
            continue
        updated.append(line)
    if not found:
        updated.append(replacement)
    path.write_text("\n".join(updated) + "\n", encoding="utf-8")


def prepare_single_point_incar(root: Path) -> None:
    wavecar = root / "WAVECAR"
    values = {
        "IBRION": "-1",
        "NSW": "0",
        "NCORE": "1",
        "LUSENCCL": ".FALSE.",
        "NSIM": "8",
        "LWAVE": ".TRUE.",
        "ISTART": "1" if wavecar.is_file() and wavecar.stat().st_size > 0 else "0",
    }
    for key, value in values.items():
        patch_incar(root / "INCAR", key, value)


def rotate_outputs(root: Path, retain_previous_success: bool) -> None:
    if retain_previous_success:
        retained = root / "sella_last_successful_raw"
        if retained.exists():
            shutil.rmtree(retained)
        retained.mkdir()
        for name in VASP_OUTPUTS:
            source = root / name
            if source.is_file():
                shutil.copy2(source, retained / name)
    for name in VASP_OUTPUTS:
        path = root / name
        if path.is_symlink():
            raise ValueError(f"refusing symlinked VASP output: {name}")
        if path.is_file():
            path.unlink()


def package_versions() -> dict[str, str]:
    versions = {"driver_contract": DRIVER_CONTRACT_VERSION}
    for package in ("sella", "ase", "numpy", "scipy", "jax", "jaxlib"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "missing"
    return versions


def make_calculator(
    root: Path,
    vasp_command: str,
    settings: dict[str, Any],
    summary: dict[str, Any],
    free_dofs: tuple[bool, ...],
) -> Any:
    import numpy as np
    from ase.calculators.calculator import Calculator, all_changes
    from ase.io import read, write

    class SequentialVaspCalculator(Calculator):
        implemented_properties = ["energy", "free_energy", "forces"]

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            Calculator.calculate(self, atoms, properties, system_changes)
            if summary["attempted_force_evaluations"] >= settings["max_force_evaluations"]:
                raise ForceEvaluationBudgetExceeded("force-evaluation budget reached")
            evaluation = summary["attempted_force_evaluations"] + 1
            geometry_dir = root / "sella_geometries"
            geometry_dir.mkdir(exist_ok=True)
            geometry_name = f"eval_{evaluation:04d}.vasp"
            geometry = geometry_dir / geometry_name
            write(geometry, atoms, format="vasp", direct=True, vasp5=True)
            write(root / "POSCAR", atoms, format="vasp", direct=True, vasp5=True)
            prepare_single_point_incar(root)
            rotate_outputs(root, summary["successful_force_evaluations"] > 0)

            started_at = utc_now()
            started = time.monotonic()
            return_code: int | None = None
            energy: float | None = None
            forces: Any = None
            error: str | None = None
            outcome = "success"
            try:
                try:
                    proc = subprocess.run(
                        ["mpirun", "-np", "1", "--bind-to", "none", vasp_command],
                        cwd=root,
                        env=child_mpi_environment(),
                        check=False,
                        capture_output=True,
                        text=True,
                    )
                except Exception as exc:
                    raise VaspEvaluationError(f"could not launch child VASP: {exc}") from exc
                return_code = proc.returncode
                (root / "vasp_eval.stdout").write_text(proc.stdout or "", encoding="utf-8")
                (root / "vasp_eval.stderr").write_text(proc.stderr or "", encoding="utf-8")
                if return_code != 0:
                    raise VaspEvaluationError(f"child VASP exited with code {return_code}")
                output = root / "vasprun.xml"
                if not output.is_file() or output.stat().st_size == 0:
                    raise VaspEvaluationError("child VASP produced no fresh vasprun.xml")
                evaluated = read(output, index=-1, format="vasp-xml")
                energy = float(evaluated.get_potential_energy())
                forces = np.asarray(evaluated.get_forces(), dtype=float)
                if forces.shape != (len(atoms), 3) or not np.isfinite(forces).all():
                    raise VaspEvaluationError("VASP returned invalid forces")
                if not math.isfinite(energy):
                    raise VaspEvaluationError("VASP returned a nonfinite energy")
                projected = forces.reshape(-1).copy()
                projected[np.logical_not(np.asarray(free_dofs))] = 0.0
                summary["successful_force_evaluations"] += 1
                summary["energy_eV"] = energy
                summary["constrained_max_force_eV_A"] = float(
                    np.linalg.norm(projected.reshape((-1, 3)), axis=1).max()
                )
                summary["last_successful_geometry"] = {
                    "path": f"sella_geometries/{geometry_name}",
                    "sha256": sha256_file(geometry),
                }
                self.results = {"energy": energy, "free_energy": energy, "forces": forces}
            except Exception as exc:
                outcome = "failure"
                error = str(exc)
                summary["failed_force_evaluations"] += 1
                retained = root / "sella_first_failure_raw"
                if not retained.exists():
                    retained.mkdir()
                    for name in VASP_OUTPUTS:
                        source = root / name
                        if source.is_file():
                            shutil.copy2(source, retained / name)
                if isinstance(exc, VaspEvaluationError):
                    raise
                raise VaspEvaluationError(str(exc)) from exc
            finally:
                summary["attempted_force_evaluations"] += 1
                summary["updated_at"] = utc_now()
                append_durable_jsonl(
                    root / "sella_evaluations.jsonl",
                    {
                        "evaluation": evaluation,
                        "geometry_path": f"sella_geometries/{geometry_name}",
                        "geometry_sha256": sha256_file(geometry),
                        "started_at": started_at,
                        "ended_at": utc_now(),
                        "duration_seconds": time.monotonic() - started,
                        "return_code": return_code,
                        "outcome": outcome,
                        "energy_eV": energy,
                        "forces_eV_A": forces.tolist() if forces is not None else None,
                        "error": error,
                    },
                )
                atomic_write_json(root / "sella_summary.json", summary)

    return SequentialVaspCalculator()


def main() -> int:
    os.environ["JAX_PLATFORMS"] = "cpu"
    root = Path.cwd().resolve()
    now = utc_now()
    driver_path = Path(__file__).resolve()
    summary: dict[str, Any] = {
        "driver_contract_version": DRIVER_CONTRACT_VERSION,
        "driver_filename": driver_path.name,
        "driver_sha256": sha256_file(driver_path),
        "variant": SELLA_VARIANT,
        "validated_settings": None,
        "status": "running",
        "attempted_force_evaluations": 0,
        "successful_force_evaluations": 0,
        "failed_force_evaluations": 0,
        "optimizer_steps": 0,
        "started_at": now,
        "updated_at": now,
        "package_versions": package_versions(),
        "vasp_command": None,
        "ba_diagnostics": {
            "algorithm_version": BA_ALGORITHM_VERSION,
            "source_commit": BA_SOURCE_COMMIT,
            "curvature_decrement": BA_CURVATURE_DECREMENT,
            "overlap_target": BA_OVERLAP_TARGET,
            "max_updates_per_observer_call": BA_MAX_UPDATES,
            "smooth_threshold": BA_SMOOTH_THRESHOLD,
            "observer_calls": 0,
            "total_rank_one_updates": 0,
            "last": None,
        },
    }
    atomic_write_json(root / "sella_summary.json", summary)

    optimizer: Any = None
    status = "driver_error"
    try:
        from ase.io import read, write
        from sella import Sella

        settings = load_settings(root)
        summary["validated_settings"] = settings
        atom_count, free_dofs = read_poscar_free_dofs(root / "POSCAR")
        mode = read_modecar(root / "MODECAR", atom_count)
        vasp_command = required_vasp_command()
        summary["vasp_command"] = vasp_command
        original = root / "POSCAR.original"
        if original.exists():
            raise ValueError(
                "POSCAR.original already exists; use a fresh attempt directory"
            )
        shutil.copy2(root / "POSCAR", original)
        summary["original_geometry"] = {
            "path": original.name,
            "sha256": sha256_file(original),
        }
        atomic_write_json(root / "sella_summary.json", summary)

        atoms = read(root / "POSCAR", format="vasp")
        provenance = load_bond_provenance(root, settings, atoms)
        provenance_path = safe_attempt_input(
            root, settings["bond_provenance_file"], "bond provenance file"
        )
        summary["bond_provenance"] = {
            "path": str(provenance_path.relative_to(root)),
            "sha256": sha256_file(provenance_path),
            "selection_rationale": provenance["selection_rationale"],
        }
        constraints = build_constraints(atoms, free_dofs)
        projected_mode, projected_dimension = project_mode(mode, constraints)
        if projected_dimension != sum(free_dofs):
            raise ValueError(
                "Sella free-basis dimension differs from the POSCAR free-DOF count"
            )
        summary["projected_initial_mode_dimension"] = projected_dimension
        atomic_write_json(root / "sella_summary.json", summary)
        atoms.calc = make_calculator(
            root,
            vasp_command,
            settings,
            summary,
            free_dofs,
        )
        optimizer = Sella(
            atoms,
            order=1,
            eig=True,
            internal=False,
            proj_trans=False,
            proj_rot=False,
            constraints=constraints,
            v0=projected_mode,
            logfile=str(root / "sella.log"),
            trajectory=str(root / "sella.traj"),
        )
        optimizer.attach(
            bond_aware_hessian_observer,
            interval=1,
            optimizer=optimizer,
            target_bonds=settings["target_bonds"],
            free_dofs=free_dofs,
            summary=summary,
            root=root,
        )
        converged = bool(
            optimizer.run(
                fmax=float(settings["fmax_eV_A"]),
                steps=settings["max_optimizer_steps"],
            )
        )
        status = "converged" if converged else "optimizer_step_limit"
        final_geometry = root / "POSCAR.final_optimizer"
        write(final_geometry, atoms, format="vasp", direct=True, vasp5=True)
        summary["final_optimizer_geometry"] = {
            "path": final_geometry.name,
            "sha256": sha256_file(final_geometry),
        }
    except ForceEvaluationBudgetExceeded as exc:
        status = "force_evaluation_budget"
        summary["error"] = {"type": type(exc).__name__, "message": str(exc)}
    except VaspEvaluationError as exc:
        status = "vasp_failure"
        summary["error"] = {"type": type(exc).__name__, "message": str(exc)}
    except Exception as exc:
        status = "driver_error"
        summary["error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        if optimizer is not None:
            summary["optimizer_steps"] = int(getattr(optimizer, "nsteps", 0))
            try:
                optimizer.close()
            except Exception:
                pass
        summary["status"] = status
        summary["ended_at"] = utc_now()
        summary["updated_at"] = summary["ended_at"]
        atomic_write_json(root / "sella_summary.json", summary)
    return EXIT_CODES[status]


if __name__ == "__main__":
    raise SystemExit(main())
