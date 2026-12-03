"""ASE xTB setup with explicit total charge and number of unpaired electrons."""

from __future__ import annotations

import os
import numpy as np


def set_electronic_state(atoms, charge, multiplicity):
    if (
        not isinstance(charge, int)
        or not isinstance(multiplicity, int)
        or multiplicity < 1
    ):
        raise ValueError("Use an integer charge and positive integer multiplicity")
    electrons = int(atoms.numbers.sum()) - charge
    unpaired = multiplicity - 1
    if electrons < unpaired or (electrons - unpaired) % 2:
        raise ValueError("Inconsistent electron count and multiplicity")
    charges, moments = np.zeros(len(atoms)), np.zeros(len(atoms))
    # xTB's ASE interface reads the SUM of these arrays. These are input
    # totals, not computed atom-resolved charges or a broken-symmetry guess.
    charges[0], moments[0] = charge, unpaired
    atoms.set_initial_charges(charges)
    atoms.set_initial_magnetic_moments(moments)
    return atoms


def xtb_calculator(**kwargs):
    from xtb.ase.calculator import XTB

    kwargs.setdefault("method", os.environ.get("ATLAS_XTB_METHOD", "GFN2-xTB"))
    return XTB(**kwargs)
