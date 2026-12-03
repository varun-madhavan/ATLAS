"""
VASP input-file utilities shared by ATLAS skills.

These helpers are intentionally lightweight references for the sandbox agent.
They avoid legacy host-side orchestration and operate only on paths provided by
the caller or exposed through ATLAS environment variables.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


_PP_FAMILY_DIRS = {
    "lda": "potpaw",
    "pw91": "potpaw_GGA",
    "pbe": "potpaw_PBE",
    "potpaw": "potpaw",
    "potpaw_gga": "potpaw_GGA",
    "potpaw_pbe": "potpaw_PBE",
}


def _read_poscar_elements(poscar_path: Path) -> list[str]:
    lines = poscar_path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 6:
        raise ValueError(f"POSCAR is too short to contain a VASP 5 species block: {poscar_path}")

    elements = lines[5].split()
    if not elements:
        raise ValueError(f"POSCAR species line is empty: {poscar_path}")
    if all(_looks_numeric(token) for token in elements):
        raise ValueError(
            "POSCAR does not contain an explicit VASP 5 species line. "
            "Pass elements explicitly or write a POSCAR with element names."
        )
    return elements


def _looks_numeric(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


def _resolve_pp_family_dir(pp_family: str) -> str:
    normalized = pp_family.strip().lower()
    if normalized not in _PP_FAMILY_DIRS:
        valid = ", ".join(sorted(_PP_FAMILY_DIRS))
        raise ValueError(f"Unsupported pseudopotential family {pp_family!r}. Expected one of: {valid}.")
    return _PP_FAMILY_DIRS[normalized]


def _resolve_potcar_labels(
    elements: list[str],
    setup_policy: str | dict[Any, Any] | None,
) -> list[str]:
    """
    Resolve VASP POTCAR directory labels from element symbols using ASE setups.

    ASE stores element setup choices as suffixes, e.g. recommended Ga maps to
    ``"_d"``, and ASE's VASP writer then uses ``"Ga" + "_d"`` -> ``"Ga_d"``.
    """
    from ase.calculators.vasp.create_input import get_pp_setup

    setups, special_setups = get_pp_setup(setup_policy)
    if special_setups:
        raise ValueError(
            "Atom-index-specific ASE VASP setups cannot be resolved from an "
            "element-order POTCAR helper. Pass element-level setups only."
        )

    potcar_labels: list[str] = []
    for element in elements:
        setup_suffix = setups.get(element)
        if setup_suffix is None:
            potcar_labels.append(element)
        else:
            potcar_labels.append(f"{element}{setup_suffix}")
    return potcar_labels


def _validate_potcar_header(source_path: Path, species: str) -> None:
    header_lines: list[str] = []
    with source_path.open("r", encoding="utf-8", errors="replace") as handle:
        for _ in range(40):
            line = handle.readline()
            if not line:
                break
            if line.lstrip().startswith(("TITEL", "VRHFIN")):
                header_lines.append(line.strip())

    if not header_lines:
        raise ValueError(f"Could not find TITEL or VRHFIN header in pseudopotential: {source_path}")

    species_prefix = species.split("_", 1)[0]
    for line in header_lines:
        if line.lstrip().startswith("VRHFIN") and f"={species_prefix}:" in line:
            return
        if line.lstrip().startswith("TITEL") and species in line.split():
            return
        if line.lstrip().startswith("TITEL") and species_prefix in line.split():
            return

    headers = "; ".join(header_lines)
    raise ValueError(
        f"Pseudopotential header for {source_path} does not appear to match "
        f"requested species {species!r}: {headers}"
    )


def write_potcar_for_step(
    step_execution_directory: str | Path,
    *,
    poscar_path: str | Path | None = None,
    elements: list[str] | tuple[str, ...] | None = None,
    species: list[str] | tuple[str, ...] | None = None,
    potcar_path: str | Path | None = None,
    pseudopotential_library: str | Path | None = None,
    pp_family: str = "pbe",
    setup_policy: str | dict[Any, Any] | None = "recommended",
    overwrite: bool = False,
    validate: bool = True,
) -> dict[str, Any]:
    """
    Write a concatenated POTCAR for a VASP calculation step.

    The pseudopotential root defaults to ``$ATLAS_PSEUDOPOTENTIAL_LIBRARY``.
    Pseudopotentials are read from the ASE-compatible VASP layout. Element
    symbols are resolved through ASE's VASP setup table before selecting POTCAR
    directories. For example, ``elements=["Ga"]`` with
    ``setup_policy="recommended"`` reads ``<root>/potpaw_PBE/Ga_d/POTCAR``.

    Args:
        step_execution_directory: Calculation attempt directory. By default,
            reads ``POSCAR`` from here and writes ``POTCAR`` here.
        poscar_path: Optional explicit POSCAR path. Mutually exclusive with
            ``elements`` and ``species``. The POSCAR must have a VASP 5 element
            line.
        elements: Optional ordered element list. Mutually exclusive with
            ``poscar_path`` and ``species``. Use this only when POSCAR-derived
            order is not available.
        species: Deprecated alias for ``elements``.
        potcar_path: Optional explicit output POTCAR path.
        pseudopotential_library: Optional pseudopotential root. Defaults to
            ``$ATLAS_PSEUDOPOTENTIAL_LIBRARY``.
        pp_family: Pseudopotential family. Common values are ``"pbe"``,
            ``"lda"``, and ``"pw91"``.
        setup_policy: ASE VASP setup policy. Defaults to ``"recommended"``.
            Use ``"minimal"`` for plain element-symbol POTCAR labels where ASE
            recommends no suffix or if the user specifically requests it. 
        overwrite: If False, refuse to replace an existing output POTCAR.
        validate: If True, verify each source POTCAR has a matching ``TITEL``
            or ``VRHFIN`` header before writing.

    Returns:
        Summary with ``potcar_path``, ``elements``, ``potcar_labels``,
        ``source_paths``, and ``bytes_written``. A legacy ``species`` field is
        included as an alias for ``elements``.

    Raises:
        FileNotFoundError: If required inputs or pseudopotentials are missing.
        ValueError: If inputs are ambiguous, invalid, or validation fails.
        FileExistsError: If output exists and ``overwrite`` is False.
    """
    step_dir = Path(step_execution_directory)
    if not step_dir.is_dir():
        raise FileNotFoundError(f"Step execution directory does not exist: {step_dir}")

    input_count = sum(value is not None for value in (poscar_path, elements, species))
    if input_count > 1:
        raise ValueError("Pass only one of poscar_path, elements, or species.")

    if elements is not None:
        ordered_elements = list(elements)
    elif species is not None:
        ordered_elements = list(species)
    else:
        resolved_poscar_path = Path(poscar_path) if poscar_path is not None else step_dir / "POSCAR"
        if not resolved_poscar_path.is_file():
            raise FileNotFoundError(f"POSCAR not found: {resolved_poscar_path}")
        ordered_elements = _read_poscar_elements(resolved_poscar_path)

    if not ordered_elements or any(not item.strip() for item in ordered_elements):
        raise ValueError("elements must be a non-empty ordered list of element symbols.")

    output_path = Path(potcar_path) if potcar_path is not None else step_dir / "POTCAR"
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"POTCAR already exists: {output_path}. Pass overwrite=True to replace it.")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pp_root_value = pseudopotential_library or os.environ.get("ATLAS_PSEUDOPOTENTIAL_LIBRARY")
    if pp_root_value is None:
        raise ValueError(
            "pseudopotential_library was not provided and "
            "$ATLAS_PSEUDOPOTENTIAL_LIBRARY is not set."
        )
    pp_root = Path(pp_root_value)
    pp_family_dir = _resolve_pp_family_dir(pp_family)

    potcar_labels = _resolve_potcar_labels(ordered_elements, setup_policy)
    source_paths = [pp_root / pp_family_dir / item / "POTCAR" for item in potcar_labels]
    missing = [str(path) for path in source_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing pseudopotential POTCAR file(s): " + ", ".join(missing))

    if validate:
        for source_path, item in zip(source_paths, potcar_labels):
            _validate_potcar_header(source_path, item)

    bytes_written = 0
    with output_path.open("wb") as output:
        for source_path in source_paths:
            content = source_path.read_bytes()
            output.write(content)
            bytes_written += len(content)
            if content and not content.endswith(b"\n"):
                output.write(b"\n")
                bytes_written += 1

    return {
        "potcar_path": str(output_path),
        "elements": ordered_elements,
        "species": ordered_elements,
        "potcar_labels": potcar_labels,
        "source_paths": [str(path) for path in source_paths],
        "bytes_written": bytes_written,
    }


def calculate_surface_k_points(atoms) -> tuple[int, int, int]:
    """
    Compute a surface-slab k-point mesh from the in-plane cell size.

    Mirrors the OC20 convention: a multiplier of 40 divided by the
    (infinity-norm) length of each in-plane lattice vector, with a single
    k-point along the surface normal. Use the same mesh across GO / NEB /
    dimer / VFA steps for a given system so energies stay comparable.

    Args:
        atoms: ``ase.Atoms`` object of the structure to relax.

    Returns:
        A 3-tuple of integers giving the k-point mesh.
    """
    import numpy as np

    cell = atoms.get_cell()
    order = np.inf
    a0 = np.linalg.norm(cell[0], ord=order)
    b0 = np.linalg.norm(cell[1], ord=order)
    multiplier = 40
    k_pts = (
        max(1, int(round(multiplier / a0))),
        max(1, int(round(multiplier / b0))),
        1,
    )
    return k_pts
