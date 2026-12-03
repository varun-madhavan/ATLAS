"""Starter entrypoint for an agent-authored regular Sella/VASP attempt.

Copy this file into a fresh attempt as ``run_calculation.py`` and review it together
with the calculation-specific VASP inputs and ``sella_settings.json``. ATLAS
launches this file; it is not imported by the VASP backend.
"""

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


SELLA_VARIANT = "regular"
DRIVER_CONTRACT_VERSION = "atlas-sella-driver-v1"
SETTINGS_FILE = "sella_settings.json"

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
    }:
        raise ValueError("regular Sella settings contain missing or unexpected fields")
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
    return payload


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
        "ba_diagnostics": "not_applicable",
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
