"""Composable helpers for ATLAS ORCA/ASE driver scripts.

These helpers are references for agent-authored ``run_calculation.py`` files.
Copy and adapt the functions that fit the calculation. They intentionally do
not define a complete workflow.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable


def get_env_int(name: str, default: int) -> int:
    """Read a positive integer environment variable with a safe default."""

    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    parsed = int(value)
    if parsed < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return parsed


def orca_command(default: str = "orca") -> str:
    """Return the ORCA command advertised by ATLAS, resolved to a full path.

    ORCA requires the full executable path when running in parallel
    (``%pal nprocs > 1``): a bare ``orca`` name cannot launch its MPI workers.
    Resolve the configured command to an absolute path when possible, falling
    back to the bare string when the executable is not yet on PATH (e.g. when
    authoring the driver before the scheduler module is loaded).
    """

    command = os.environ.get("ATLAS_ORCA_COMMAND", default).strip() or default
    if os.path.isabs(command):
        return command
    return shutil.which(command) or command


def orca_nprocs(default: int = 1) -> int:
    """Return the ORCA process count advertised by ATLAS."""

    return get_env_int("ATLAS_ORCA_NPROCS", default)


def configure_orca_environment(command: str | None = None) -> None:
    """Configure ASE's ORCA command environment from ATLAS hints."""

    os.environ.setdefault("ASE_ORCA_COMMAND", command or orca_command())
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def pal_block(nprocs: int | None = None) -> str:
    """Build an ORCA parallel block using the ATLAS process-count hint."""

    return f"%pal nprocs {nprocs or orca_nprocs()} end"


def scf_block(maxiter: int = 300) -> str:
    """Build a conservative ORCA SCF iteration block."""

    return f"%scf\n  MaxIter {maxiter}\nend"


def gradient_simple_input(method: str) -> str:
    """Add ORCA's gradient route keyword when ASE forces will be requested."""

    return method if "engrad" in method.lower().split() else f"{method} EnGrad"


def merge_orca_blocks(*blocks: str | None) -> str:
    """Join non-empty ORCA block strings with blank-line separation."""

    return "\n\n".join(block.strip() for block in blocks if block and block.strip())


def build_orca_calculator(
    *,
    label: str,
    directory: str | Path = ".",
    charge: int = 0,
    mult: int = 1,
    orcasimpleinput: str = "wB97X 6-31G(d) TightSCF EnGrad",
    orcablocks: str | None = None,
    nprocs: int | None = None,
):
    """Construct an ASE ORCA calculator with ATLAS parallel defaults.

    ASE's ORCA interface writes fixed filenames such as ``orca.inp`` and
    ``orca.out`` inside the calculator directory. Use ``label`` to create a
    distinct subdirectory for each independent calculation.
    """

    from ase.calculators.orca import ORCA, OrcaProfile

    configure_orca_environment()
    blocks = merge_orca_blocks(pal_block(nprocs), orcablocks)
    calculator_dir = Path(directory) / label
    return ORCA(
        profile=OrcaProfile(command=orca_command()),
        directory=str(calculator_dir),
        charge=charge,
        mult=mult,
        orcasimpleinput=orcasimpleinput,
        orcablocks=blocks,
    )


def read_atoms(path: str | Path, *, index: int | str | None = None, format: str | None = None):
    """Read an ASE Atoms object from any ASE-readable geometry file."""

    from ase.io import read

    kwargs: dict[str, Any] = {}
    if index is not None:
        kwargs["index"] = index
    if format is not None:
        kwargs["format"] = format
    return read(str(path), **kwargs)


def write_atoms(path: str | Path, atoms_or_images: Any, *, format: str | None = None) -> None:
    """Write an ASE Atoms object or list of images."""

    from ase.io import write

    kwargs: dict[str, Any] = {}
    if format is not None:
        kwargs["format"] = format
    write(str(path), atoms_or_images, **kwargs)


def max_force(atoms: Any) -> float:
    """Return the maximum force magnitude for an ASE Atoms object."""

    import numpy as np

    forces = atoms.get_forces()
    if len(forces) == 0:
        return 0.0
    return float(np.linalg.norm(forces, axis=1).max())


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically so partial summaries are not mistaken as valid."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=destination.parent,
        delete=False,
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        tmp_name = handle.name
    Path(tmp_name).replace(destination)


def calculator_metadata(
    *,
    method: str,
    charge: int,
    mult: int,
    nprocs: int | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return calculator metadata useful for structured summaries."""

    payload: dict[str, Any] = {
        "calculator": "orca_ase",
        "method": method,
        "charge": charge,
        "multiplicity": mult,
        "orca_command": orca_command(),
        "orca_nprocs": nprocs or orca_nprocs(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "1"),
    }
    if extra:
        payload.update(extra)
    return payload


def require_files(paths: Iterable[str | Path]) -> None:
    """Raise a clear error when required driver inputs are missing."""

    missing = [str(path) for path in paths if not Path(path).exists()]
    if missing:
        raise FileNotFoundError("Missing required input files: " + ", ".join(missing))
