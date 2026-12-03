"""Structural sanity checks for a vibrational spectrum before it is interpreted.

These checks catch tooling failures that masquerade as chemistry. The
motivating case (OC20NEB EqV2 run, 2026-09-05) was an agent-authored
finite-difference Hessian that displaced each active atom along one axis
only: 36 of 54 columns were never computed, the spectrum came out perfectly
mirror-symmetric with 18 exact zeros, and seven consecutive VFAs reported
"two to four imaginary modes" for a saddle that ASE ``Vibrations`` puts at a
single 811i cm^-1 mode. Every check below would have flagged it.

Use with ASE ``Vibrations``::

    vib.run()
    data = vib.get_vibrations()
    report = check_spectrum(
        data.get_frequencies(),
        hessian_2d=data.get_hessian_2d(),
        n_active=len(vib.indices),
        frozen_slab=True,
    )
    if not report["passed"]:
        raise RuntimeError(f"VFA failed structural checks: {report['failures']}")

``frequencies`` may be complex (ASE convention: imaginary modes have a
nonzero imaginary part) or real with negative values for imaginary modes.
"""

from __future__ import annotations

import json
from typing import Sequence

import numpy as np


# Order-of-magnitude expectations for the single significant imaginary mode of
# a first-order saddle, in cm^-1. These are wide on purpose; use them to spot a
# result that is off by a factor of several, not to accept or reject at the
# margin. A bond-cleavage saddle reported at 100-200i is almost always a
# Hessian construction error, a wrong active set, or a diffusion saddle.
EXPECTED_IMAGINARY_RANGES_CM_INV = {
    "X-H cleavage or formation (O-H, C-H, N-H, S-H)": (500.0, 2200.0),
    "heavy-atom bond cleavage or formation (C-O, C-C, C-N, N-O, N-N)": (200.0, 900.0),
    "hydrogen transfer between heavy atoms": (700.0, 2000.0),
    "adsorbate diffusion, site hop, rotation": (30.0, 300.0),
}


def _to_signed(frequencies) -> np.ndarray:
    freqs = np.asarray(frequencies)
    if np.iscomplexobj(freqs):
        signed = np.where(np.abs(freqs.imag) > 0, -np.abs(freqs.imag), freqs.real)
        return np.asarray(signed, dtype=float)
    return freqs.astype(float)


def check_spectrum(
    frequencies,
    hessian_2d: np.ndarray | None = None,
    n_active: int | None = None,
    frozen_slab: bool = True,
    zero_tolerance_cm_inv: float = 1.0,
    mirror_tolerance: float = 0.05,
    significance_cutoff_cm_inv: float = 80.0,
) -> dict:
    """Return a report dict with ``passed`` and a list of ``failures``.

    Checks, in order:

    1. mode count equals ``3 * n_active`` when ``n_active`` is given;
    2. for a frozen-slab calculation there are no near-zero modes (the six
       trans/rot modes only appear when the whole system is free);
    3. the spectrum is not mirror-symmetric about zero (that pattern is the
       fingerprint of a Hessian with an entire zero block);
    4. when a Hessian is supplied, it is symmetric, has full rank, and has no
       all-zero columns (an all-zero column means a displacement was never
       made).
    """
    signed = _to_signed(frequencies)
    failures: list[str] = []
    n_modes = int(signed.size)
    imaginary = signed[signed < -significance_cutoff_cm_inv]
    near_zero = int(np.sum(np.abs(signed) < zero_tolerance_cm_inv))

    if n_active is not None and n_modes != 3 * n_active:
        failures.append(f"mode count {n_modes} != 3 * n_active ({3 * n_active})")

    if frozen_slab and near_zero > 0:
        failures.append(
            f"{near_zero} near-zero modes in a frozen-slab calculation; "
            "expected none (uncomputed Hessian columns or wrong active set)"
        )

    negatives = np.sort(np.abs(signed[signed < -zero_tolerance_cm_inv]))
    positives = np.sort(signed[signed > zero_tolerance_cm_inv])
    mirror = False
    mirror_score = None
    if negatives.size >= 2 and negatives.size == positives.size:
        rel = np.abs(negatives - positives) / np.maximum(positives, 1.0)
        mirror_score = float(np.max(rel))
        mirror = mirror_score < mirror_tolerance
        if mirror:
            failures.append(
                "spectrum is mirror-symmetric about zero "
                f"(max relative mismatch {mirror_score:.3f}); this is the signature "
                "of a Hessian with an empty block, not of a saddle"
            )

    hessian_report = None
    if hessian_2d is not None:
        h = np.asarray(hessian_2d, dtype=float)
        asym = float(np.abs(h - h.T).max()) if h.size else 0.0
        rank = int(np.linalg.matrix_rank(h)) if h.size else 0
        col_norms = np.linalg.norm(h, axis=0) if h.size else np.array([])
        zero_cols = int(np.sum(col_norms < 1e-8))
        hessian_report = {
            "shape": list(h.shape),
            "max_asymmetry_eV_A2": asym,
            "rank": rank,
            "zero_columns": zero_cols,
        }
        if h.shape[0] != h.shape[1]:
            failures.append(f"Hessian is not square: {h.shape}")
        if zero_cols:
            failures.append(f"{zero_cols} all-zero Hessian columns (displacements never made)")
        if h.size and rank < h.shape[0] - (0 if frozen_slab else 6):
            failures.append(f"Hessian rank {rank} < expected {h.shape[0] - (0 if frozen_slab else 6)}")
        if asym > 1e-3:
            failures.append(f"Hessian asymmetry {asym:.3e} eV/A^2 exceeds tolerance")

    return {
        "passed": not failures,
        "failures": failures,
        "mode_count": n_modes,
        "significant_imaginary_count": int(imaginary.size),
        "significant_imaginary_cm_inv": [float(v) for v in imaginary],
        "near_zero_mode_count": near_zero,
        "mirror_symmetric": mirror,
        "mirror_score": mirror_score,
        "hessian": hessian_report,
        "significance_cutoff_cm_inv": significance_cutoff_cm_inv,
    }


def assess_magnitude(imaginary_cm_inv: float, event: str) -> dict:
    """Compare one imaginary frequency with the expected range for ``event``.

    ``event`` must be a key of ``EXPECTED_IMAGINARY_RANGES_CM_INV`` or a
    substring that matches exactly one key.
    """
    matches = [k for k in EXPECTED_IMAGINARY_RANGES_CM_INV if event == k or event.lower() in k.lower()]
    if len(matches) != 1:
        return {"event": event, "status": "unknown_event", "candidates": list(EXPECTED_IMAGINARY_RANGES_CM_INV)}
    lo, hi = EXPECTED_IMAGINARY_RANGES_CM_INV[matches[0]]
    mag = abs(float(imaginary_cm_inv))
    if mag < lo:
        status = "too_low"
    elif mag > hi:
        status = "too_high"
    else:
        status = "plausible"
    return {"event": matches[0], "magnitude_cm_inv": mag, "expected_range_cm_inv": [lo, hi], "status": status}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Check a VFA summary JSON for structural problems.")
    parser.add_argument("summary", help="JSON with a 'frequencies_cm-1' list of {real, imag} or numbers")
    parser.add_argument("--hessian", help=".npy 2D Hessian (optional)")
    parser.add_argument("--n-active", type=int)
    parser.add_argument("--free-molecule", action="store_true", help="whole system free; expect 6 zero modes")
    args = parser.parse_args()
    data = json.load(open(args.summary))
    raw = data.get("frequencies_cm-1") or data.get("frequencies_cm_inv")
    if raw and isinstance(raw[0], dict):
        freqs = np.array([complex(v["real"], v["imag"]) for v in raw])
    else:
        freqs = np.asarray(raw, dtype=float)
    hess = np.load(args.hessian) if args.hessian else None
    print(json.dumps(check_spectrum(freqs, hess, args.n_active, frozen_slab=not args.free_molecule), indent=2))
