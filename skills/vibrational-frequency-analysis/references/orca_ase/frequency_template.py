"""Runnable ORCA/ASE frequency template using ORCA's native analytic Hessian.

ORCA's ``! Freq`` projects out overall translation and rotation and reports
clean frequencies, so a genuine first-order saddle shows exactly one negative
(imaginary) frequency. This is both more robust and far cheaper than ASE's
finite-difference Hessian (which would need ~6N gradient calls and leaves the
trans/rot modes in the spectrum). ASE does not parse ORCA frequencies, so this
driver reads them out of the ORCA output file directly.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any


INPUT_XYZ = "candidate_ts.xyz"
METHOD = "wB97X 6-31G(d) TightSCF"
CHARGE = 0
MULTIPLICITY = 1
IMAGINARY_THRESHOLD_CM1 = 80.0


def orca_command(default: str = "orca") -> str:
    # Full path is required for parallel ORCA; fall back to the bare name when
    # the executable is not yet on PATH.
    command = os.environ.get("ATLAS_ORCA_COMMAND", default).strip() or default
    if os.path.isabs(command):
        return command
    return shutil.which(command) or command


def orca_nprocs(default: int = 1) -> int:
    raw = os.environ.get("ATLAS_ORCA_NPROCS")
    return int(raw) if raw else default


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    destination = Path(path)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=destination.parent, delete=False
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        tmp_name = handle.name
    Path(tmp_name).replace(destination)


def build_calculator(label: str):
    from ase.calculators.orca import ORCA, OrcaProfile

    nprocs = orca_nprocs()
    return ORCA(
        profile=OrcaProfile(command=orca_command()),
        directory=label,
        charge=CHARGE,
        mult=MULTIPLICITY,
        orcasimpleinput=f"{METHOD} Freq",
        orcablocks=f"%pal nprocs {nprocs} end\n\n%scf\n  MaxIter 300\nend",
    )


def parse_orca_frequencies(output_path: str | Path) -> list[float]:
    """Read the VIBRATIONAL FREQUENCIES block (cm**-1); negatives are imaginary."""

    text = Path(output_path).read_text(encoding="utf-8", errors="replace")
    marker = text.rfind("VIBRATIONAL FREQUENCIES")
    if marker == -1:
        raise RuntimeError(f"No vibrational frequencies found in {output_path}")
    pattern = re.compile(r"^\s*\d+:\s+(-?\d+\.\d+)\s+cm\*\*-1", re.MULTILINE)
    return [float(match.group(1)) for match in pattern.finditer(text[marker:])]


def frequency_record(index: int, frequency_cm1: float) -> dict[str, Any]:
    imaginary = frequency_cm1 < 0.0
    return {
        "mode_index": index,
        "frequency_cm-1": float(frequency_cm1),
        "imaginary": imaginary,
        "magnitude_cm-1": float(abs(frequency_cm1)),
    }


def main() -> None:
    from ase.io import read

    label = "orca_vfa"
    atoms = read(INPUT_XYZ)
    atoms.calc = build_calculator(label)
    atoms.get_potential_energy()  # triggers the ORCA frequency calculation

    frequencies = parse_orca_frequencies(Path(label) / "orca.out")
    records = [
        frequency_record(index, frequency)
        for index, frequency in enumerate(frequencies, start=1)
    ]
    significant = [
        record
        for record in records
        if record["imaginary"]
        and record["magnitude_cm-1"] >= IMAGINARY_THRESHOLD_CM1
    ]
    atomic_write_json(
        "vfa_summary.json",
        {
            "calculation_type": "vibrational_frequency_analysis",
            "input_geometry": INPUT_XYZ,
            "imaginary_threshold_cm-1": IMAGINARY_THRESHOLD_CM1,
            "frequencies": records,
            "significant_imaginary_modes": significant,
            "num_significant_imaginary_modes": len(significant),
            "first_order_saddle": len(significant) == 1,
            "metadata": {
                "method": METHOD,
                "frequency_route": "orca_native_freq",
                "charge": CHARGE,
                "multiplicity": MULTIPLICITY,
                "orca_command": orca_command(),
                "orca_nprocs": orca_nprocs(),
            },
        },
    )


if __name__ == "__main__":
    main()
