"""Run ORCA OptTS and Freq on a near-saddle geometry and write its energy and spectrum."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import traceback
from pathlib import Path
from typing import Any


# --- Case configuration (edit per case) --------------------------------------
INPUT_XYZ = "ts_seed.xyz"                 # near-saddle seed geometry
SEED_CONTEXT_JSON = "seed_context.json"   # endpoint energies + provenance (see below)
METHOD = "wB97X 6-31G(d) TightSCF TightOpt"  # MUST match the endpoints and NEB
CHARGE = 0
MULTIPLICITY = 1
SCF_MAXITER = 300
GEOM_MAXITER = 200
HESSIAN_RECALC_STEPS = 10                 # Recalc_Hess cadence; Calc_Hess is always on
SIGNIFICANT_IMAGINARY_CUTOFF_CM_INV = 50.0

# Use zero-based atom indices for the bonds that form or break.
REACTIVE_BOND_PAIRS: tuple[tuple[int, int], ...] = ()

# Optional robustness knobs (default off; see SKILL body for when to enable).
USE_SLOWCONV = False                      # add SlowConv to %scf for distorted seeds
# One-shot P-RFO targeting: an ORCA internal-coordinate string such as "B 0 1"
# (bond between atoms 0 and 1). Leave None for plain OptTS. Only reach for this when
# a *qualifying* seed converges to a minimum because the lowest Hessian mode is a
# spurious soft mode — try once, then move to the next seed.
TS_MODE_INTERNAL: str | None = None

# --- Fixed filenames ---------------------------------------------------------
JOB_DIR = "orca_ts"
OUTPUT_FILE = "orca.out"
INPUT_FILE = "orca.inp"
SUMMARY_JSON = "optts_summary.json"
OPTIMIZED_XYZ = "optimized_ts.xyz"


def orca_command(default: str = "orca") -> str:
    # Full path is required for parallel ORCA; fall back to the bare name when the
    # executable is not yet on PATH.
    command = os.environ.get("ATLAS_ORCA_COMMAND", default).strip() or default
    if os.path.isabs(command):
        return command
    return shutil.which(command) or command


def orca_nprocs(default: int = 1) -> int:
    raw = os.environ.get("ATLAS_ORCA_NPROCS")
    return int(raw) if raw else default


def hartree_to_ev() -> float:
    # Use ASE's constant so this energy is consistent with the eV endpoint energies,
    # which came from ASE's ORCA calculator (get_potential_energy) using the same
    # value. A rounded 27.2114 would inject a small error into the barrier.
    from ase.units import Hartree

    return float(Hartree)


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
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


def load_seed_context() -> dict[str, Any]:
    """Optional per-case context used for barriers and seed-quality fields.

    Recognized keys (all optional): ``seed_provenance`` ("grambow_seed" |
    "ladder_derived"), ``reactant_energy_eV`` / ``product_energy_eV`` (from the
    optimized endpoints — used to compute barriers), ``seed_energy_eV`` (single-point
    or ladder energy of the seed — used for the above-both-endpoints check).
    """
    path = Path(SEED_CONTEXT_JSON)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def metadata() -> dict[str, Any]:
    return {
        "calculator": "orca_ase",
        "strategy": "orca_native_optts_plus_freq",
        "method": METHOD,
        "charge": CHARGE,
        "multiplicity": MULTIPLICITY,
        "orca_command": orca_command(),
        "orca_nprocs": orca_nprocs(),
        "scf_maxiter": SCF_MAXITER,
        "geom_maxiter": GEOM_MAXITER,
        "calc_hess": True,
        "recalc_hess_every_steps": HESSIAN_RECALC_STEPS,
        "use_slowconv": USE_SLOWCONV,
        "ts_mode_internal": TS_MODE_INTERNAL,
        "significant_imaginary_cutoff_cm_inv": SIGNIFICANT_IMAGINARY_CUTOFF_CM_INV,
        "hartree_to_ev": hartree_to_ev(),
        "input_geometry": INPUT_XYZ,
        "seed_context_json": SEED_CONTEXT_JSON,
        "reactive_bond_pairs": [list(pair) for pair in REACTIVE_BOND_PAIRS],
    }


def scf_block() -> str:
    lines = ["%scf", f"  MaxIter {SCF_MAXITER}"]
    if USE_SLOWCONV:
        lines.append("  SlowConv")
    lines.append("end")
    return "\n".join(lines)


def geom_block() -> str:
    lines = ["%geom", f"  MaxIter {GEOM_MAXITER}", "  Calc_Hess true", f"  Recalc_Hess {HESSIAN_RECALC_STEPS}"]
    if TS_MODE_INTERNAL:
        lines.append(f"  TS_Mode {{{TS_MODE_INTERNAL}}} end")
    lines.append("end")
    return "\n".join(lines)


def write_orca_input(job_dir: Path) -> Path:
    input_path = job_dir / INPUT_FILE
    content = (
        f"! {METHOD} OptTS Freq\n\n"
        f"%pal nprocs {orca_nprocs()} end\n\n"
        f"{scf_block()}\n\n"
        f"{geom_block()}\n\n"
        f"* xyzfile {CHARGE} {MULTIPLICITY} ../{INPUT_XYZ}\n"
    )
    input_path.write_text(content, encoding="utf-8")
    return input_path


def run_orca(job_dir: Path) -> subprocess.CompletedProcess[str]:
    output_path = job_dir / OUTPUT_FILE
    with output_path.open("w", encoding="utf-8") as handle:
        return subprocess.run(
            [orca_command(), INPUT_FILE],
            cwd=job_dir,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )


FREQUENCY_BLOCK_MARKER = "VIBRATIONAL FREQUENCIES"
CONVERGENCE_MARKER = "THE OPTIMIZATION HAS CONVERGED"
FREQUENCY_LINE_PATTERN = re.compile(
    r"^\s*\d+\s*:?\s*(-?\d+\.\d+)\s+cm(?:\*\*|\^)?-1",
    re.MULTILINE,
)


def parse_frequencies(text: str) -> list[float]:
    """Frequencies (cm**-1) from the FINAL ``VIBRATIONAL FREQUENCIES`` block only.

    An ``OptTS ... Freq`` job prints this block more than once: once for the
    initial ``Calc_Hess`` Hessian computed on the *seed* geometry, once per
    ``Recalc_Hess`` refresh, and once for the final inline ``Freq``. Only the
    last block describes the optimized geometry — the earlier ones are taken at
    structures that are not yet saddles and legitimately carry extra imaginary
    modes. Scanning the whole log unions every block together and inflates
    ``significant_imaginary_count``, which false-fails the acceptance gate's
    "exactly one significant imaginary mode" rule on a genuine TS.
    """
    marker = text.rfind(FREQUENCY_BLOCK_MARKER)
    if marker == -1:
        return []
    return [float(value) for value in FREQUENCY_LINE_PATTERN.findall(text[marker:])]


def frequency_block_provenance(text: str) -> dict[str, Any]:
    """Record which block the spectrum came from, so the choice is auditable.

    ``spectrum_is_post_convergence`` is False when the optimization never
    converged or was killed after a Hessian refresh but before the final
    ``Freq`` — in that case the last block is an intermediate spectrum and must
    not be treated as the transition state's.
    """
    block_count = text.count(FREQUENCY_BLOCK_MARKER)
    block_at = text.rfind(FREQUENCY_BLOCK_MARKER)
    converged_at = text.rfind(CONVERGENCE_MARKER)
    return {
        "frequency_block_count": block_count,
        "parsed_block_index": block_count - 1 if block_count else None,
        "spectrum_is_post_convergence": bool(
            block_at != -1 and converged_at != -1 and block_at > converged_at
        ),
    }


def parse_last_energy_hartree(text: str) -> float | None:
    # FINAL SINGLE POINT ENERGY is in Hartree. Convert explicitly downstream.
    matches = re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", text)
    return float(matches[-1]) if matches else None


def parse_geometry_block(text: str):
    from ase import Atoms

    blocks = re.findall(
        r"CARTESIAN COORDINATES \(ANGSTROEM\)\s*\n[-]+\s*\n(.*?)(?:\n\s*\n|\Z)",
        text,
        flags=re.DOTALL,
    )
    for block in reversed(blocks):
        symbols: list[str] = []
        positions: list[list[float]] = []
        valid = True
        for line in block.splitlines():
            parts = line.split()
            if len(parts) < 4:
                valid = False
                break
            symbol = parts[0]
            if not symbol[0].isalpha():
                valid = False
                break
            try:
                xyz = [float(parts[1]), float(parts[2]), float(parts[3])]
            except ValueError:
                valid = False
                break
            symbols.append(symbol)
            positions.append(xyz)
        if valid and symbols:
            return Atoms(symbols=symbols, positions=positions)
    return None


def extract_final_atoms(job_dir: Path, output_text: str):
    from ase.io import read, write

    candidates = (
        "orca.xyz",
        "orca_opt.xyz",
        "orca_trj.xyz",
        "orca.allxyz",
    )
    for name in candidates:
        path = job_dir / name
        if path.exists():
            atoms = read(path, index=-1)
            write(OPTIMIZED_XYZ, atoms)
            return atoms, str(path)

    out_path = job_dir / OUTPUT_FILE
    try:
        atoms = read(out_path)
        write(OPTIMIZED_XYZ, atoms)
        return atoms, str(out_path)
    except Exception:
        pass

    atoms = parse_geometry_block(output_text)
    if atoms is not None:
        write(OPTIMIZED_XYZ, atoms)
        return atoms, "parsed_from_orca_out"
    return None, None


def reactive_distance_summary(atoms: Any) -> dict[str, float]:
    import numpy as np

    symbols = atoms.get_chemical_symbols()
    positions = atoms.get_positions()
    distances: dict[str, float] = {}
    for i, j in REACTIVE_BOND_PAIRS:
        key = f"{symbols[i]}{i}-{symbols[j]}{j}_Angstrom"
        distances[key] = float(np.linalg.norm(positions[i] - positions[j]))
    return distances


def min_pairwise_distance(atoms: Any) -> float:
    import numpy as np

    positions = atoms.get_positions()
    minimum = float("inf")
    for atom_i in range(len(positions)):
        for atom_j in range(atom_i + 1, len(positions)):
            distance = float(np.linalg.norm(positions[atom_i] - positions[atom_j]))
            if distance < minimum:
                minimum = distance
    return minimum


def kabsch_rmsd(seed_atoms: Any, final_atoms: Any) -> float | None:
    """Heavy-and-light-atom RMSD after optimal translation + rotation (Kabsch).

    ORCA may reorient the OptTS output geometry relative to the input seed, so an
    unaligned RMSD would overstate movement. Aligning first makes ``ts_seed_rmsd_A``
    a faithful measure of how far OptTS moved the geometry off the seed.
    """
    import numpy as np

    p = seed_atoms.get_positions()
    q = final_atoms.get_positions()
    if p.shape != q.shape or p.shape[0] == 0:
        return None
    p = p - p.mean(axis=0)
    q = q - q.mean(axis=0)
    covariance = p.T @ q
    u, _, vt = np.linalg.svd(covariance)
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
    aligned = p @ rotation.T
    return float(np.sqrt(((aligned - q) ** 2).sum(axis=1).mean()))


def build_summary(
    *,
    return_code: int,
    output_text: str,
    seed_context: dict[str, Any],
) -> dict[str, Any]:
    frequencies = parse_frequencies(output_text)
    negative_frequencies = [value for value in frequencies if value < 0.0]
    significant_imaginaries = [
        value for value in negative_frequencies if abs(value) >= SIGNIFICANT_IMAGINARY_CUTOFF_CM_INV
    ]
    optimization_converged = CONVERGENCE_MARKER in output_text
    normal_termination = "ORCA TERMINATED NORMALLY" in output_text
    provenance = frequency_block_provenance(output_text)

    final_energy_hartree = parse_last_energy_hartree(output_text)
    final_energy_ev = None
    if final_energy_hartree is not None:
        final_energy_ev = final_energy_hartree * hartree_to_ev()

    # Barriers vs the ORIGINAL optimized endpoints (never vs a hidden reference).
    reactant_energy_ev = seed_context.get("reactant_energy_eV")
    product_energy_ev = seed_context.get("product_energy_eV")
    forward_barrier_ev = None
    reverse_barrier_ev = None
    if final_energy_ev is not None and reactant_energy_ev is not None:
        forward_barrier_ev = final_energy_ev - float(reactant_energy_ev)
    if final_energy_ev is not None and product_energy_ev is not None:
        reverse_barrier_ev = final_energy_ev - float(product_energy_ev)

    # Seed-quality diagnostics (reference-free).
    seed_energy_ev = seed_context.get("seed_energy_eV")
    seed_above_both_endpoints = None
    if seed_energy_ev is not None and reactant_energy_ev is not None and product_energy_ev is not None:
        seed_above_both_endpoints = bool(
            float(seed_energy_ev) > float(reactant_energy_ev)
            and float(seed_energy_ev) > float(product_energy_ev)
        )

    summary: dict[str, Any] = {
        "calculation_type": "other",
        "converged": bool(optimization_converged and normal_termination),
        "optimization_converged": optimization_converged,
        "frequency_completed": FREQUENCY_BLOCK_MARKER in output_text,
        "normal_termination": normal_termination,
        "return_code": return_code,
        "final_energy_hartree": final_energy_hartree,
        "final_energy_eV": final_energy_ev,
        "forward_barrier_eV": forward_barrier_ev,
        "reverse_barrier_eV": reverse_barrier_ev,
        "frequencies_cm_inv": frequencies,
        "negative_frequencies_cm_inv": negative_frequencies,
        "significant_imaginary_frequencies_cm_inv": significant_imaginaries,
        "significant_imaginary_count": len(significant_imaginaries),
        **provenance,
        "seed_provenance": seed_context.get("seed_provenance", "ladder_derived"),
        "seed_above_both_endpoints": seed_above_both_endpoints,
        "metadata": metadata(),
        "seed_context": seed_context,
        "orca_output": str(Path(JOB_DIR) / OUTPUT_FILE),
    }

    atoms, geometry_source = extract_final_atoms(Path(JOB_DIR), output_text)
    if atoms is not None:
        summary["final_geometry"] = OPTIMIZED_XYZ
        summary["final_geometry_source"] = geometry_source
        summary["reactive_distances"] = reactive_distance_summary(atoms)
        summary["minimum_pairwise_distance_Angstrom"] = min_pairwise_distance(atoms)
        # A complete ORCA spectrum lists exactly 3N modes (including the ~0
        # translations/rotations). Any other count means the parse spanned more
        # than one block, so the imaginary-mode count cannot be trusted.
        summary["expected_mode_count"] = 3 * len(atoms)
        summary["frequency_count_matches_3N"] = len(frequencies) == 3 * len(atoms)
        try:
            summary["ts_seed_rmsd_A"] = kabsch_rmsd(read_seed(), atoms)
        except Exception:
            summary["ts_seed_rmsd_A"] = None
    else:
        summary["final_geometry"] = None
        summary["final_geometry_source"] = None
        summary["ts_seed_rmsd_A"] = None

    return summary


def read_seed():
    from ase.io import read

    return read(INPUT_XYZ)


def main() -> None:
    if not Path(INPUT_XYZ).exists():
        raise FileNotFoundError(f"Missing required input geometry: {INPUT_XYZ}")

    seed_context = load_seed_context()
    job_dir = Path(JOB_DIR)
    job_dir.mkdir(parents=True, exist_ok=True)
    write_orca_input(job_dir)
    result = run_orca(job_dir)
    output_text = (job_dir / OUTPUT_FILE).read_text(encoding="utf-8", errors="replace")
    atomic_write_json(
        SUMMARY_JSON,
        build_summary(
            return_code=result.returncode,
            output_text=output_text,
            seed_context=seed_context,
        ),
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        atomic_write_json(
            SUMMARY_JSON,
            {
                "calculation_type": "other",
                "converged": False,
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
                "metadata": metadata(),
                "seed_context": load_seed_context(),
                "orca_output": str(Path(JOB_DIR) / OUTPUT_FILE),
            },
        )
        raise
