"""Editable ASE ``Vibrations`` entrypoint for the ``vasp_ase`` backend.

THREE files must be copied into the attempt directory, not one:

    1. this file, renamed ``run_calculation.py``
    2. the ``vasp-ase-references`` calculator factory (``calculator_factory.py``)
    3. ``vfa_spectrum_checks.py`` from ``../common/``

The attempt directory is the driver's only import path; the skills tree is not
on it. Forgetting (3) fails the job at import time. Edit the marked settings
only, and do not replace ``Vibrations`` with a hand-written displacement loop.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from ase.io import read
from ase.vibrations import Vibrations

from calculator_factory import make_calculator

try:
    from vfa_spectrum_checks import assess_magnitude, check_spectrum
except ImportError as error:  # pragma: no cover - operator/agent setup error
    raise RuntimeError(
        "vfa_spectrum_checks.py is missing from this attempt directory. Copy it "
        "from the vibrational-frequency-analysis skill's references/common/ "
        "directory alongside calculator_factory.py, then resubmit. The spectrum "
        "must not be interpreted without its structural checks."
    ) from error

INPUT = "candidate_ts.traj"  # Edit.
ACTIVE_INDICES = None  # Edit for the reactive adsorbate/surface active set.
DELTA = 0.01
NFREE = 2
IMAGINARY_THRESHOLD_CM1 = 80.0  # Review for this calculator and active set.
EXPECTED_EVENT = "X-H cleavage"  # Edit: key or substring from EXPECTED_IMAGINARY_RANGES_CM_INV.
VASP_SETTINGS = {}  # Edit to match the accepted candidate theory.

atoms = read(INPUT)
atoms.calc = make_calculator("calculator", vasp_settings=VASP_SETTINGS)
vib = Vibrations(
    atoms, indices=ACTIVE_INDICES, name="vib/cache", delta=DELTA, nfree=NFREE
)
vib.run()
data = vib.get_vibrations()
frequencies = data.get_frequencies()
n_active = len(vib.indices)

checks = check_spectrum(
    frequencies,
    hessian_2d=data.get_hessian_2d(),
    n_active=n_active,
    frozen_slab=True,  # False only when every atom is free (gas-phase molecule).
    significance_cutoff_cm_inv=IMAGINARY_THRESHOLD_CM1,
)
significant = [
    index
    for index, frequency in enumerate(frequencies)
    if abs(float(frequency.imag)) >= IMAGINARY_THRESHOLD_CM1
]
magnitude = (
    assess_magnitude(-abs(float(frequencies[significant[0]].imag)), EXPECTED_EVENT)
    if significant
    else None
)
# Mode vectors come from two different objects, and only one of them has a
# singular accessor. ``Vibrations.get_mode(i)`` returns one (natoms, 3) array of
# Cartesian displacements. ``VibrationsData`` (the ``data`` object above) exposes
# only the plural ``get_modes()``; calling ``data.get_mode(i)`` raises
# AttributeError. Downstream IRC and mode-alignment steps need this vector, so
# save it here rather than re-deriving it later.
mode = None
if significant:
    vib.write_mode(significant[0], nimages=30)
    mode = np.asarray(vib.get_mode(significant[0]), dtype=float)
    np.save("vfa_mode_0.npy", mode)
np.save("vfa_hessian.npy", data.get_hessian_2d())
Path("vfa_summary.json").write_text(
    json.dumps(
        {
            "frequencies_cm-1": [
                {"real": float(value.real), "imag": float(value.imag)}
                for value in frequencies
            ],
            "significant_imaginary_mode_indices": significant,
            "imaginary_threshold_cm-1": IMAGINARY_THRESHOLD_CM1,
            "first_order_saddle": checks["passed"] and len(significant) == 1,
            "structural_checks": checks,
            "magnitude_assessment": magnitude,
            "active_indices": [int(i) for i in vib.indices],
            "delta_A": DELTA,
            "nfree": NFREE,
            "hessian_file": "vfa_hessian.npy",
            "mode_file": "vfa_mode_0.npy" if mode is not None else None,
        },
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)
if not checks["passed"]:
    raise SystemExit(
        "VFA structural checks failed; do not interpret this spectrum: "
        + "; ".join(checks["failures"])
    )
