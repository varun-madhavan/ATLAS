"""
Vibrational Frequency Analysis (VFA) Helpers

Composable functions for parsing and interpreting VASP frequency output
(IBRION=5 finite-difference calculations). Import and call whichever functions
are relevant — there is no fixed workflow. Adapt freely for your situation.

Dependencies: re, pathlib
"""

from __future__ import annotations

import re
from pathlib import Path


# ---------------------------------------------------------------------------
# Data types (plain dicts — no dataclasses so the agent can adapt easily)
# ---------------------------------------------------------------------------
#
# Frequency record:
#   {"mode_index": int, "freq_cm_inv": float, "imaginary": bool}
#
# Eigenvector record:
#   {"mode_index": int, "displacements": list[{"symbol": str, "dx": float, "dy": float, "dz": float}]}


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def parse_frequencies(outcar_path: str | Path) -> list[dict]:
    """
    Return all vibrational modes found in OUTCAR as a list of dicts, ordered
    by mode index.

    Each dict has:
      mode_index   (int)   — 1-based mode number as printed by VASP
      freq_cm_inv  (float) — frequency magnitude in cm⁻¹
      imaginary    (bool)  — True if VASP labels this mode 'f/i'

    Looks for lines of the form:
        N f  =  ... cm-1   (real mode)
        N f/i=  ... cm-1   (imaginary mode)
    """
    pattern = re.compile(
        r"^\s*(\d+)\s+(f/i|f)\s*=\s+[\d.]+\s+THz\s+[\d.]+\s+2PiTHz\s+([\d.]+)\s+cm-1",
        re.MULTILINE,
    )
    text = Path(outcar_path).read_text(errors="replace")
    modes = []
    for m in pattern.finditer(text):
        modes.append(
            {
                "mode_index": int(m.group(1)),
                "freq_cm_inv": float(m.group(3)),
                "imaginary": m.group(2) == "f/i",
            }
        )
    return modes


def parse_mode_eigenvectors(
    outcar_path: str | Path, symbols: list[str] | None = None
) -> list[dict]:
    """
    Return per-mode eigenvectors (atomic displacement directions) from OUTCAR.

    Each entry in the returned list has:
      mode_index    (int)
      displacements (list of dicts with keys: symbol, atom_index, dx, dy, dz)

    This is useful for identifying which atoms participate in an imaginary
    mode and whether the displacement matches the expected reaction coordinate.

    VASP 6.x prints one row per atom as ``X Y Z dx dy dz`` without an atom
    index or symbol. Indices are therefore assigned from row order. Pass the
    POSCAR-order ``symbols`` list when element labels are needed; otherwise
    the symbol is reported as ``"?"``.
    """
    text = Path(outcar_path).read_text(errors="replace")
    lines = text.splitlines()

    freq_header = re.compile(r"^\s*(\d+)\s+(f/i|f)\s*=\s+[\d.]+\s+THz")
    atom_line = re.compile(
        r"^\s*[-\d.E+e]+\s+[-\d.E+e]+\s+[-\d.E+e]+\s+"
        r"([-\d.E+e]+)\s+([-\d.E+e]+)\s+([-\d.E+e]+)\s*$"
    )

    results = []
    i = 0
    while i < len(lines):
        m_header = freq_header.match(lines[i])
        if m_header:
            mode_idx = int(m_header.group(1))
            displacements = []
            j = i + 1
            # Skip the column-header line (X Y Z dx dy dz)
            while j < len(lines) and not atom_line.match(lines[j]):
                j += 1
            while j < len(lines):
                m_atom = atom_line.match(lines[j])
                if not m_atom:
                    break
                atom_index = len(displacements) + 1
                symbol = (
                    symbols[atom_index - 1]
                    if symbols is not None and atom_index <= len(symbols)
                    else "?"
                )
                displacements.append(
                    {
                        "symbol": symbol,
                        "atom_index": atom_index,
                        "dx": float(m_atom.group(1)),
                        "dy": float(m_atom.group(2)),
                        "dz": float(m_atom.group(3)),
                    }
                )
                j += 1
            if displacements:
                results.append({"mode_index": mode_idx, "displacements": displacements})
            i = j
        else:
            i += 1
    return results


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def filter_imaginary_modes(
    frequencies: list[dict], threshold_cm_inv: float
) -> list[dict]:
    """
    Return only imaginary modes with magnitude strictly greater than
    threshold_cm_inv. Modes below the threshold are numerical noise
    (translation/rotation artefacts) and should be ignored.

    Input: output of parse_frequencies().
    """
    return [
        m for m in frequencies if m["imaginary"] and m["freq_cm_inv"] > threshold_cm_inv
    ]


def count_significant_imaginary(
    frequencies: list[dict], threshold_cm_inv: float
) -> int:
    """Return the number of imaginary modes above the noise threshold."""
    return len(filter_imaginary_modes(frequencies, threshold_cm_inv))


def classify_vfa_result(frequencies: list[dict], threshold_cm_inv: float) -> dict:
    """
    Classify the VFA outcome based on the number of significant imaginary modes.

    Returns a dict:
      result          (str)   — "valid_ts" | "local_minimum" | "higher_order_saddle"
      n_imaginary     (int)   — count of significant imaginary modes
      imaginary_modes (list)  — the significant imaginary mode dicts
      all_modes       (list)  — all parsed modes (for reference)
    """
    significant = filter_imaginary_modes(frequencies, threshold_cm_inv)
    n = len(significant)
    if n == 0:
        result = "local_minimum"
    elif n == 1:
        result = "valid_ts"
    else:
        result = "higher_order_saddle"
    return {
        "result": result,
        "n_imaginary": n,
        "imaginary_modes": significant,
        "all_modes": frequencies,
    }


# ---------------------------------------------------------------------------
# Mode inspection
# ---------------------------------------------------------------------------


def largest_displacement_atoms(
    eigenvector: dict, top_n: int = 5
) -> list[tuple[str, int, float]]:
    """
    Return the top_n atoms with the largest displacement magnitude in a mode.

    eigenvector: one entry from parse_mode_eigenvectors() — a dict with a
                 'displacements' list.

    Returns a list of (symbol, atom_index, displacement_magnitude) tuples,
    sorted from largest to smallest displacement.

    Useful for identifying which atoms are involved in an imaginary mode and
    whether the motion matches the expected reaction coordinate.
    """
    import math

    entries = []
    for d in eigenvector["displacements"]:
        mag = math.sqrt(d["dx"] ** 2 + d["dy"] ** 2 + d["dz"] ** 2)
        entries.append((d["symbol"], d["atom_index"], mag))
    entries.sort(key=lambda x: x[2], reverse=True)
    return entries[:top_n]
