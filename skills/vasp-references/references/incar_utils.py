"""
INCAR Parameter Utilities

Composable helpers for computing system-dependent INCAR parameters that are
shared across all ATLAS calculation types (GO, NEB, VFA, dimer).

Dependencies: ase, numpy
"""

from __future__ import annotations

import numpy as np
from ase.atoms import Atoms
from ase.io import read


def compute_dipol(
    atoms: Atoms,
    slab_indices: list[int] | None = None,
) -> tuple[float, float, float]:
    """
    Compute the DIPOL tag value for a VASP INCAR file.

    VASP's dipole correction (LDIPOL = .TRUE., IDIPOL = 3) removes the
    artificial electrostatic interaction between periodic slab images. The
    DIPOL tag specifies the correction center in fractional coordinates;
    setting it to the center of mass of the slab gives the most accurate
    result.

    Args:
        atoms: ASE Atoms object loaded from the POSCAR/CONTCAR.
        slab_indices: 0-based indices of the slab atoms to include in the
            center-of-mass calculation. Pass all indices *excluding* the
            adsorbate for the most accurate result. These are available in
            `workspace/state/chemistry_analysis.json` as the complement of
            `adsorbate_indices`. If None, all atoms are used — acceptable
            when the adsorbate is a small fraction of the total slab mass.

    Returns:
        (x, y, z) fractional coordinates, each in [0, 1), ready to write
        as ``DIPOL = x  y  z`` in the INCAR.
    """
    subset = atoms[slab_indices] if slab_indices is not None else atoms
    com_cartesian = subset.get_center_of_mass()
    # Convert Cartesian CoM to fractional coordinates.
    # Solves: cell.T @ frac = cart  →  frac = inv(cell.T) @ cart
    com_fractional = np.linalg.solve(atoms.get_cell().T, com_cartesian)
    com_fractional = com_fractional % 1.0  # wrap to [0, 1)
    return tuple(float(c) for c in com_fractional)


def format_dipol(dipol: tuple[float, float, float]) -> str:
    """
    Format a DIPOL tuple as a VASP INCAR tag string.

    Example:
        >>> format_dipol((0.5, 0.5, 0.482))
        'DIPOL = 0.500  0.500  0.482'
    """
    return "DIPOL = {:.3f}  {:.3f}  {:.3f}".format(*dipol)


def compute_dipol_from_poscar(
    poscar_path: str,
    slab_indices: list[int] | None = None,
) -> tuple[float, float, float]:
    """
    Convenience wrapper: load a POSCAR/CONTCAR and return the DIPOL tuple.

    Equivalent to:
        atoms = read(poscar_path, format="vasp")
        return compute_dipol(atoms, slab_indices)
    """
    try:
        atoms = read(poscar_path)
    except Exception:
        atoms = read(poscar_path, format="vasp")
    return compute_dipol(atoms, slab_indices)
