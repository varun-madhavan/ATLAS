"""Composable ORCA/ASE finite-difference vibration examples."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from orca_ase_driver_utils import atomic_write_json


def run_vibrations(
    atoms: Any,
    calculator: Any,
    *,
    name: str | Path = "vib",
    indices: list[int] | None = None,
    delta: float = 0.01,
    nfree: int = 2,
) -> Any:
    """Run ASE finite-difference vibrations and return the Vibrations object.

    Pass ``indices=None`` to build the full Hessian over all atoms. This is the
    correct choice for a gas-phase or homogeneous molecular TS, where the whole
    molecule participates in the reaction coordinate. Only restrict ``indices``
    to a subset when the remaining atoms are a genuinely frozen environment
    (e.g. a fixed surface slab or rigid framework).

    Note: ASE does not project out overall translation and rotation, so a
    non-periodic molecule yields 6 (5 if linear) extra near-zero modes that
    often appear as small imaginary values. Expect and discard these when
    interpreting the spectrum, or use ORCA's native ``! Freq`` (which projects
    them out) instead.
    """

    from ase.vibrations import Vibrations

    atoms.calc = calculator
    vibrations = Vibrations(
        atoms,
        indices=indices,
        name=str(name),
        delta=delta,
        nfree=nfree,
    )
    vibrations.run()
    return vibrations


def frequency_record(index: int, frequency_cm1: complex | float) -> dict[str, Any]:
    """Convert an ASE frequency value into a JSON-safe mode record."""

    value = complex(frequency_cm1)
    imaginary = abs(value.imag) > abs(value.real)
    return {
        "mode_index": index,
        "frequency_cm-1_real": float(value.real),
        "frequency_cm-1_imag": float(value.imag),
        "imaginary": imaginary,
        "magnitude_cm-1": float(abs(value.imag) if imaginary else abs(value.real)),
    }


def summarize_vibrations(
    vibrations: Any,
    *,
    imaginary_threshold_cm1: float = 80.0,
) -> dict[str, Any]:
    """Summarize ASE vibration results for TS validation.

    ``imaginary_threshold_cm1`` is the cutoff separating a true imaginary mode
    from translational/rotational and numerical noise. It is NOT universal:
    ~80 cm^-1 (~10 meV) is reasonable for VASP surface VFA with a frozen slab,
    but for molecular full-Hessian runs (where ASE does not project out the 6,
    or 5 if linear, trans/rot modes) you should set it above the actual noise
    floor for the system and method. ``imaginary_modes_below_threshold`` is
    returned so you can verify the discarded modes really are near-zero trans/rot
    noise and not a genuine soft mode sitting just under the cutoff.
    """

    records = [
        frequency_record(index, frequency)
        for index, frequency in enumerate(vibrations.get_frequencies(), start=1)
    ]
    imaginary_modes = [record for record in records if record["imaginary"]]
    significant_imaginary = [
        record
        for record in imaginary_modes
        if record["magnitude_cm-1"] >= imaginary_threshold_cm1
    ]
    below_threshold = [
        record
        for record in imaginary_modes
        if record["magnitude_cm-1"] < imaginary_threshold_cm1
    ]
    return {
        "calculation_type": "vibrational_frequency_analysis",
        "imaginary_threshold_cm-1": imaginary_threshold_cm1,
        "frequencies": records,
        "significant_imaginary_modes": significant_imaginary,
        "num_significant_imaginary_modes": len(significant_imaginary),
        "imaginary_modes_below_threshold": below_threshold,
        "first_order_saddle": len(significant_imaginary) == 1,
    }


def write_vfa_summary(
    vibrations: Any,
    *,
    summary_path: str | Path = "vfa_summary.json",
    imaginary_threshold_cm1: float = 80.0,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Write a JSON VFA summary."""

    summary = summarize_vibrations(
        vibrations,
        imaginary_threshold_cm1=imaginary_threshold_cm1,
    )
    if metadata:
        summary["metadata"] = metadata
    atomic_write_json(summary_path, summary)
