"""Prepare OptTS inputs, parse ORCA output and compare relaxed endpoint geometries."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

import numpy as np

from orca_ase_driver_utils import atomic_write_json, read_atoms, write_atoms


# ---------------------------------------------------------------------------
# Input construction and ORCA invocation
# ---------------------------------------------------------------------------
def build_optts_input(
    *,
    method: str,
    charge: int,
    mult: int,
    seed_xyz_relpath: str,
    nprocs: int,
    scf_maxiter: int = 300,
    geom_maxiter: int = 200,
    recalc_hess_steps: int = 10,
    use_slowconv: bool = False,
    ts_mode_internal: str | None = None,
) -> str:
    """Return an ORCA ``OptTS Freq`` input deck as text.

    ``method`` must match the endpoints and NEB (theory consistency — the barrier is
    meaningless otherwise). ``use_slowconv`` adds ``SlowConv`` for distorted seeds.
    ``ts_mode_internal`` (e.g. ``"B 0 1"``) targets a specific mode via P-RFO — an
    optional one-shot tactic, not the default; leave ``None`` for plain OptTS.
    """
    scf_lines = ["%scf", f"  MaxIter {scf_maxiter}"]
    if use_slowconv:
        scf_lines.append("  SlowConv")
    scf_lines.append("end")

    geom_lines = ["%geom", f"  MaxIter {geom_maxiter}", "  Calc_Hess true", f"  Recalc_Hess {recalc_hess_steps}"]
    if ts_mode_internal:
        geom_lines.append(f"  TS_Mode {{{ts_mode_internal}}} end")
    geom_lines.append("end")

    return (
        f"! {method} OptTS Freq\n\n"
        f"%pal nprocs {nprocs} end\n\n"
        + "\n".join(scf_lines)
        + "\n\n"
        + "\n".join(geom_lines)
        + "\n\n"
        f"* xyzfile {charge} {mult} {seed_xyz_relpath}\n"
    )


def run_orca_subprocess(input_file: str, output_file: str, *, cwd: str | Path, command: str) -> int:
    """Run ORCA natively and stream stdout+stderr to ``output_file``. Returns the code."""
    import subprocess

    with (Path(cwd) / output_file).open("w", encoding="utf-8") as handle:
        result = subprocess.run(
            [command, input_file],
            cwd=str(cwd),
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    return result.returncode


# ---------------------------------------------------------------------------
# ORCA log parsing (Hartree in, explicit conversion out)
# ---------------------------------------------------------------------------
def hartree_to_ev() -> float:
    """ASE's Hartree->eV constant, matching the eV endpoint energies from ASE."""
    from ase.units import Hartree

    return float(Hartree)


FREQUENCY_BLOCK_MARKER = "VIBRATIONAL FREQUENCIES"
CONVERGENCE_MARKER = "THE OPTIMIZATION HAS CONVERGED"
FREQUENCY_LINE_PATTERN = re.compile(
    r"^\s*\d+\s*:?\s*(-?\d+\.\d+)\s+cm(?:\*\*|\^)?-1", re.MULTILINE
)


def parse_frequencies(text: str) -> list[float]:
    """Vibrational frequencies (cm**-1) in ORCA mode order, including the ~0 modes.

    Reads the **final** ``VIBRATIONAL FREQUENCIES`` block only. An
    ``OptTS ... Freq`` job prints one block for the initial ``Calc_Hess``
    Hessian (computed on the *seed*, which is not yet a saddle), one per
    ``Recalc_Hess`` refresh, and one for the final inline ``Freq``. Unioning
    them inflates the imaginary-mode count and false-fails a genuine TS.
    """
    marker = text.rfind(FREQUENCY_BLOCK_MARKER)
    if marker == -1:
        return []
    return [float(value) for value in FREQUENCY_LINE_PATTERN.findall(text[marker:])]


def frequency_block_provenance(text: str) -> dict[str, Any]:
    """Which block the spectrum came from, so the choice of block is auditable."""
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


def parse_final_energy_hartree(text: str) -> float | None:
    """FINAL SINGLE POINT ENERGY in **Hartree**. Convert with ``hartree_to_ev``."""
    matches = re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", text)
    return float(matches[-1]) if matches else None


def parse_normal_modes(text: str, natoms: int) -> np.ndarray | None:
    """Parse ORCA's Cartesian NORMAL MODES matrix into a (3N, 3N) array.

    Column ``j`` is normal mode ``j`` (same ordering as ``parse_frequencies``),
    reshapeable to (N, 3) Cartesian displacements. Returns ``None`` if absent.
    """
    marker = text.rfind("NORMAL MODES")
    if marker == -1:
        return None
    section = text[marker:]
    end = section.find("IR SPECTRUM")
    if end != -1:
        section = section[:end]

    ncoord = 3 * natoms
    modes = np.zeros((ncoord, ncoord))
    lines = section.splitlines()
    index = 0
    filled = False
    while index < len(lines):
        header = lines[index].split()
        if header and all(token.isdigit() for token in header):
            columns = [int(token) for token in header]
            for _ in range(ncoord):
                index += 1
                if index >= len(lines):
                    break
                parts = lines[index].split()
                if len(parts) < 1 + len(columns) or not parts[0].isdigit():
                    break
                row = int(parts[0])
                for offset, column in enumerate(columns):
                    modes[row, column] = float(parts[1 + offset])
                filled = True
        index += 1
    return modes if filled else None


def extract_final_atoms(job_dir: str | Path, output_text: str, *, out_name: str = "orca.out"):
    """Return the converged geometry, preferring ORCA's xyz/trajectory files."""
    from ase.io import read

    job_dir = Path(job_dir)
    for name in ("orca.xyz", "orca_opt.xyz", "orca_trj.xyz", "orca.allxyz"):
        path = job_dir / name
        if path.exists():
            return read(path, index=-1)
    try:
        return read(job_dir / out_name)
    except Exception:
        return _parse_geometry_block(output_text)


def _parse_geometry_block(text: str):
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
            if len(parts) < 4 or not parts[0][0].isalpha():
                valid = False
                break
            try:
                positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
            except ValueError:
                valid = False
                break
            symbols.append(parts[0])
        if valid and symbols:
            return Atoms(symbols=symbols, positions=positions)
    return None


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def kabsch_rmsd(atoms_a: Any, atoms_b: Any, *, heavy_only: bool = False) -> float | None:
    """RMSD between two like-ordered geometries after optimal translation+rotation."""
    symbols = atoms_a.get_chemical_symbols()
    pa = atoms_a.get_positions()
    pb = atoms_b.get_positions()
    if pa.shape != pb.shape or pa.shape[0] == 0:
        return None
    if heavy_only:
        keep = np.array([symbol != "H" for symbol in symbols])
        if keep.sum() >= 3:
            pa, pb = pa[keep], pb[keep]
    pa = pa - pa.mean(axis=0)
    pb = pb - pb.mean(axis=0)
    u, _, vt = np.linalg.svd(pa.T @ pb)
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
    return float(np.sqrt(((pa @ rotation.T - pb) ** 2).sum(axis=1).mean()))


def reactive_distance_summary(atoms: Any, reactive_bond_pairs) -> dict[str, float]:
    """Distances (Angstrom) for the intended forming/breaking bonds, keyed by symbol+index."""
    symbols = atoms.get_chemical_symbols()
    positions = atoms.get_positions()
    return {
        f"{symbols[i]}{i}-{symbols[j]}{j}_Angstrom": float(np.linalg.norm(positions[i] - positions[j]))
        for i, j in reactive_bond_pairs
    }


# ---------------------------------------------------------------------------
# Necessary screens: single imaginary mode + eigenvector pre-filter
# ---------------------------------------------------------------------------
def validate_single_imaginary_mode(
    frequencies,
    cutoff_cm_inv: float = 50.0,
    n_atoms: int | None = None,
) -> dict[str, Any]:
    """Report the significant imaginary modes and whether there is exactly one.

    Pass ``n_atoms`` to also check the parse itself: a complete ORCA spectrum
    lists exactly ``3 * n_atoms`` modes (including the ~0 translations and
    rotations). Any other count means the parse spanned more than one
    ``VIBRATIONAL FREQUENCIES`` block, so the imaginary-mode count is inflated
    and must not be trusted.
    """
    significant = [value for value in frequencies if value < 0.0 and abs(value) >= cutoff_cm_inv]
    result = {
        "significant_imaginary_frequencies_cm_inv": significant,
        "significant_imaginary_count": len(significant),
        "single_imaginary_mode": len(significant) == 1,
    }
    if n_atoms is not None:
        expected = 3 * int(n_atoms)
        result["expected_mode_count"] = expected
        result["frequency_count_matches_3N"] = len(frequencies) == expected
    return result


def mode_reactive_atom_fraction(displacement: np.ndarray, reactive_atoms, masses=None) -> dict[str, float]:
    """Fraction of the imaginary mode's motion carried by the reactive atoms.

    A necessary screen (not sufficient): a genuine TS mode is dominated by motion on
    the forming/breaking-bond atoms. ``displacement`` is (N, 3).
    """
    per_atom_sq = (np.asarray(displacement, dtype=float) ** 2).sum(axis=1)
    reactive = np.array(sorted(set(reactive_atoms)), dtype=int)
    cartesian = float(per_atom_sq[reactive].sum() / per_atom_sq.sum()) if per_atom_sq.sum() else 0.0
    if masses is None:
        mass_weighted = cartesian
    else:
        weighted = np.asarray(masses, dtype=float) * per_atom_sq
        mass_weighted = float(weighted[reactive].sum() / weighted.sum()) if weighted.sum() else 0.0
    return {
        "fraction_of_mode_on_reactive_atoms_cartesian": cartesian,
        "fraction_of_mode_on_reactive_atoms_mass_weighted": mass_weighted,
    }


def mode_vs_reactant_to_product_cosine(displacement: np.ndarray, ts_atoms, reactant, product) -> float:
    """Cosine between the imaginary mode and the reactant->product displacement.

    Reactant and product are Kabsch-aligned onto the TS frame first (they share atom
    ordering with the TS). A large magnitude means the mode points along the reaction.
    """
    ts_pos = ts_atoms.get_positions()
    reactant_aligned = _align_onto(reactant, ts_atoms)
    product_aligned = _align_onto(product, ts_atoms)
    reaction_vector = (product_aligned - reactant_aligned).reshape(-1)
    mode = np.asarray(displacement, dtype=float).reshape(-1)
    denom = np.linalg.norm(mode) * np.linalg.norm(reaction_vector)
    if denom == 0.0:
        return 0.0
    _ = ts_pos  # ts frame is the alignment target
    return float(mode @ reaction_vector / denom)


def bond_signs_match(displacement: np.ndarray, ts_atoms, reactant, product, reactive_bond_pairs, *, step: float = 0.1) -> dict[str, Any]:
    """Do the reactive bonds change along the mode in the reactant->product direction?

    For each reactive bond, compares the sign of its length change when the TS is
    nudged along +mode with the sign of ``(product_length - reactant_length)``.
    A necessary screen for mode character; reports per-bond agreement and the fraction.
    """
    unit = np.asarray(displacement, dtype=float)
    norm = np.linalg.norm(unit)
    if norm:
        unit = unit / norm
    nudged = ts_atoms.get_positions() + step * unit
    ts_pos = ts_atoms.get_positions()
    r_pos = _align_onto(reactant, ts_atoms)
    p_pos = _align_onto(product, ts_atoms)

    per_bond: dict[str, bool] = {}
    for i, j in reactive_bond_pairs:
        mode_change = np.linalg.norm(nudged[i] - nudged[j]) - np.linalg.norm(ts_pos[i] - ts_pos[j])
        endpoint_change = np.linalg.norm(p_pos[i] - p_pos[j]) - np.linalg.norm(r_pos[i] - r_pos[j])
        per_bond[f"{i}-{j}"] = bool(np.sign(mode_change) == np.sign(endpoint_change) and endpoint_change != 0.0)
    agree = sum(per_bond.values())
    return {
        "bond_signs_match_expected_product_direction": per_bond,
        "fraction_bond_signs_matching": (agree / len(per_bond)) if per_bond else None,
    }


def _align_onto(mobile_atoms: Any, target_atoms: Any) -> np.ndarray:
    """Return ``mobile`` positions rotated+translated onto ``target`` (Kabsch)."""
    p = mobile_atoms.get_positions()
    q = target_atoms.get_positions()
    pc = p - p.mean(axis=0)
    qc = q - q.mean(axis=0)
    u, _, vt = np.linalg.svd(pc.T @ qc)
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
    return pc @ rotation.T + q.mean(axis=0)


# ---------------------------------------------------------------------------
# Relax the displaced structures and compare them with the requested endpoints.
# ---------------------------------------------------------------------------
BOND_GRAPH_SCALE = 1.1


def connectivity_matrix(atoms: Any, scale: float = BOND_GRAPH_SCALE):
    """(N, N) boolean bond matrix from covalent radii (ASE ``natural_cutoffs``).

    """
    from ase.neighborlist import NeighborList, natural_cutoffs

    cutoffs = [scale * c for c in natural_cutoffs(atoms)]
    neighbor_list = NeighborList(cutoffs, self_interaction=False, bothways=True)
    neighbor_list.update(atoms)
    return neighbor_list.get_connectivity_matrix(sparse=False).astype(bool)


def bond_graph_diff(atoms_a: Any, atoms_b: Any, scale: float = BOND_GRAPH_SCALE) -> dict[str, Any]:
    """Bonds formed/broken going from ``atoms_a`` to ``atoms_b`` (same ordering).

    ``matches`` is True only when neither list has an entry — an exact
    bond-graph match, which is the decisive test for endpoint identity. Note
    that an exact match also implies an identical fragment count, since
    fragments are just the connected components of this graph.
    """
    if len(atoms_a) != len(atoms_b):
        return {"matches": False, "formed": [], "broken": [], "comparable": False}
    ca = connectivity_matrix(atoms_a, scale=scale)
    cb = connectivity_matrix(atoms_b, scale=scale)
    formed, broken = [], []
    for i in range(len(atoms_a)):
        for j in range(i + 1, len(atoms_a)):
            if cb[i, j] and not ca[i, j]:
                formed.append((i, j))
            elif ca[i, j] and not cb[i, j]:
                broken.append((i, j))
    return {
        "matches": not formed and not broken,
        "formed": formed,
        "broken": broken,
        "comparable": True,
    }


def classify_basin_match(
    *,
    bond_graph_matches: bool,
    delta_energy_eV: float | None,
    rmsd_A: float | None,
    rmsd_tol_A: float,
    energy_tol_eV: float,
) -> str:
    """Tier a relaxed basin against one endpoint. Bond-graph first, RMSD second.

    The bond graph decides *identity*; RMSD only distinguishes an exact match
    from a conformer of the same species.
    """
    if not bond_graph_matches:
        return "different_structure"
    if delta_energy_eV is not None and abs(delta_energy_eV) > energy_tol_eV:
        # Same connectivity but far too high to be the same basin: strained or
        # unconverged, not a conformer.
        return "different_structure"
    if rmsd_A is not None and rmsd_A <= rmsd_tol_A:
        return "endpoint"
    return "endpoint_conformer"


def _classify_basin(
    relaxed: Any,
    ts_atoms: Any,
    *,
    reactant: Any,
    product: Any,
    reactant_energy_eV: float | None,
    product_energy_eV: float | None,
    reactive_bond_pairs,
    rmsd_tol_A: float,
    energy_tol_eV: float,
    heavy_only: bool,
) -> dict[str, Any]:
    energy = float(relaxed.get_potential_energy())
    rmsd_r = kabsch_rmsd(relaxed, reactant, heavy_only=heavy_only)
    rmsd_p = kabsch_rmsd(relaxed, product, heavy_only=heavy_only)

    # Signed progress from the TS along the reactant->product axis (positive = toward product).
    ts_pos = ts_atoms.get_positions()
    reaction_axis = (_align_onto(product, ts_atoms) - _align_onto(reactant, ts_atoms)).reshape(-1)
    axis_norm = np.linalg.norm(reaction_axis)
    displacement = (_align_onto(relaxed, ts_atoms) - ts_pos).reshape(-1)
    projection = float(displacement @ reaction_axis / axis_norm) if axis_norm else None

    def tier(target, rmsd, target_energy):
        """Bond-graph-first tier for this side against one endpoint."""
        diff = bond_graph_diff(relaxed, target)
        delta = None if target_energy is None else energy - float(target_energy)
        return diff, classify_basin_match(
            bond_graph_matches=bool(diff["matches"]),
            delta_energy_eV=delta,
            rmsd_A=rmsd,
            rmsd_tol_A=rmsd_tol_A,
            energy_tol_eV=energy_tol_eV,
        )

    reactant_diff, reactant_match = tier(reactant, rmsd_r, reactant_energy_eV)
    product_diff, product_match = tier(product, rmsd_p, product_energy_eV)

    # An endpoint *conformer* still reaches that endpoint's basin — the species
    # is the same, only its conformation differs.
    reached = {"endpoint", "endpoint_conformer"}
    matches_reactant = reactant_match in reached
    matches_product = product_match in reached
    return {
        "energy_eV": energy,
        "rmsd_to_reactant_A": rmsd_r,
        "rmsd_to_product_A": rmsd_p,
        "projection_along_reactant_to_product_A": projection,
        "matches_reactant_basin": matches_reactant,
        "matches_product_basin": matches_product,
        "basin_match_reactant": reactant_match,
        "basin_match_product": product_match,
        "bond_graph_diff_vs_reactant": {
            "formed": reactant_diff["formed"],
            "broken": reactant_diff["broken"],
        },
        "bond_graph_diff_vs_product": {
            "formed": product_diff["formed"],
            "broken": product_diff["broken"],
        },
        # An intended-coordinate minimum that is neither endpoint is a candidate
        # stepwise intermediate; confirm with a Freq (0 imag) before accepting.
        "matches_validated_intermediate": None,
        "key_bond_distances_A": reactive_distance_summary(relaxed, reactive_bond_pairs),
    }


def displace_and_relax(
    ts_atoms: Any,
    displacement: np.ndarray,
    sign: int,
    calculator: Any,
    *,
    step: float = 0.3,
    fmax: float = 0.03,
    steps: int = 300,
    label: str,
) -> dict[str, Any]:
    """Nudge the TS by ``sign*step`` along the imaginary mode and relax (GO)."""
    from ase.optimize import BFGS

    unit = np.asarray(displacement, dtype=float)
    unit = unit / np.linalg.norm(unit)
    atoms = ts_atoms.copy()
    atoms.set_positions(atoms.get_positions() + sign * step * unit)
    atoms.calc = calculator
    optimizer = BFGS(atoms, logfile=f"{label}.log", trajectory=f"{label}.traj")
    converged = bool(optimizer.run(fmax=fmax, steps=steps))
    write_atoms(f"{label}.xyz", atoms)
    return {"atoms": atoms, "converged": converged, "geometry": f"{label}.xyz"}


def basin_connectivity_check(
    ts_atoms: Any,
    displacement: np.ndarray,
    calculator_factory: Callable[[str], Any],
    *,
    reactant: Any,
    product: Any,
    reactant_energy_eV: float | None,
    product_energy_eV: float | None,
    reactive_bond_pairs,
    imaginary_frequency_cm_inv: float | None,
    significant_imaginary_count: int,
    frequencies: list[float] | None = None,
    step: float = 0.3,
    fmax: float = 0.03,
    steps: int = 300,
    rmsd_tol_A: float = 0.25,
    energy_tol_eV: float = 0.3,
    heavy_only: bool = True,
    output_path: str | Path = "connectivity_validation.json",
) -> dict[str, Any]:
    """Displace ±the imaginary mode, relax both sides, and judge connectivity.

    ``calculator_factory(label)`` must return
    a *fresh* ORCA calculator writing into its own ``label`` subdirectory (use
    ``build_orca_calculator`` from ``orca_ase_driver_utils``). Tolerances are **soft
    guidance**, not hard gates — the raw RMSD/energy/bond distances are always
    recorded so the decision is auditable; corroborate with bond distances and visual
    inspection and apply judgment per case.

    Endpoint identity is **bond-graph first**: a relaxed side belongs to an
    endpoint's basin when its covalent bond graph matches that endpoint and its
    energy is within ``energy_tol_eV``. ``rmsd_tol_A`` then only distinguishes an
    exact match (``basin_match: endpoint``) from a conformer of the same species
    (``endpoint_conformer``) — a large RMSD alone no longer rejects a side. Each
    side's tier and bond-graph diff are recorded for audit.

    Pass ``frequencies`` (the full parsed spectrum) to enable the parse-sanity
    invariant: a complete ORCA spectrum lists exactly ``3 * len(ts_atoms)``
    modes, so any other count means the parse spanned multiple
    ``VIBRATIONAL FREQUENCIES`` blocks and ``significant_imaginary_count`` is
    inflated. Omitting it records ``frequency_invariant_checked: false`` so the
    unchecked gap stays visible in the artifact.

    Verdict:
      * ``frequency_parse_untrustworthy``
                                 — the spectrum is not 3N modes, so the
                                 imaginary count cannot be trusted. Blocks
                                 acceptance without raising: re-parse the final
                                 block of the existing orca.out (no recompute).
      * ``local_minimum``      — 0 significant imaginary modes
      * ``higher_order_saddle``— >1 significant imaginary modes
      * ``valid_ts``           — one side -> reactant basin, other -> product basin
      * ``segment_ts_stepwise``— a side relaxes to an on-coordinate minimum that is
                                 neither endpoint (candidate intermediate; hand to the
                                 stepwise workflow after confirming 0 imag there)
      * ``off_pathway``        — a side reaches neither an endpoint nor a validated
                                 intermediate (true off-pathway saddle -> reject)
    """
    expected_mode_count = 3 * len(ts_atoms)
    frequency_invariant_checked = frequencies is not None
    frequency_count_matches_3N = (
        len(frequencies) == expected_mode_count if frequencies is not None else None
    )

    if frequency_invariant_checked and not frequency_count_matches_3N:
        # The count is derived from a bad parse; do not let it decide anything.
        verdict = "frequency_parse_untrustworthy"
    elif significant_imaginary_count == 0:
        verdict = "local_minimum"
    elif significant_imaginary_count > 1:
        verdict = "higher_order_saddle"
    else:
        verdict = None  # decided from the basin relaxations below

    sides: dict[str, dict[str, Any]] = {}
    if verdict is None:
        for sign, key in ((-1, "minus"), (1, "plus")):
            relaxation = displace_and_relax(
                ts_atoms,
                displacement,
                sign,
                calculator_factory(f"basin_{key}"),
                step=step,
                fmax=fmax,
                steps=steps,
                label=f"basin_{key}",
            )
            basin = _classify_basin(
                relaxation["atoms"],
                ts_atoms,
                reactant=reactant,
                product=product,
                reactant_energy_eV=reactant_energy_eV,
                product_energy_eV=product_energy_eV,
                reactive_bond_pairs=reactive_bond_pairs,
                rmsd_tol_A=rmsd_tol_A,
                energy_tol_eV=energy_tol_eV,
                heavy_only=heavy_only,
            )
            basin["converged"] = relaxation["converged"]
            basin["geometry"] = relaxation["geometry"]
            sides[key] = basin

        reaches_reactant = any(side["matches_reactant_basin"] for side in sides.values())
        reaches_product = any(side["matches_product_basin"] for side in sides.values())
        # A converged side matching no endpoint is a candidate stepwise intermediate.
        unmatched_converged = [
            side
            for side in sides.values()
            if side["converged"] and not side["matches_reactant_basin"] and not side["matches_product_basin"]
        ]
        if reaches_reactant and reaches_product:
            verdict = "valid_ts"
        elif unmatched_converged and (reaches_reactant or reaches_product):
            verdict = "segment_ts_stepwise"
        else:
            verdict = "off_pathway"

    payload: dict[str, Any] = {
        "imaginary_frequency_cm_inv": imaginary_frequency_cm_inv,
        "significant_imaginary_count": significant_imaginary_count,
        "frequency_invariant_checked": frequency_invariant_checked,
        "frequency_count_matches_3N": frequency_count_matches_3N,
        "expected_mode_count": expected_mode_count,
        "parsed_mode_count": len(frequencies) if frequencies is not None else None,
        "step_A": step,
        "rmsd_tol_A": rmsd_tol_A,
        "energy_tol_eV": energy_tol_eV,
        "heavy_atom_rmsd": heavy_only,
        "mode_follow_basin_check": {f"{key}_side": side for key, side in sides.items()},
        "verdict": verdict,
    }
    atomic_write_json(output_path, payload)
    return payload


# ---------------------------------------------------------------------------
# Seed-quality reporting (reference-free)
# ---------------------------------------------------------------------------
def seed_quality_report(
    *,
    seed_atoms: Any,
    seed_energy_eV: float | None,
    reactant_energy_eV: float | None,
    product_energy_eV: float | None,
    final_atoms: Any | None = None,
) -> dict[str, Any]:
    """Reference-free seed diagnostics: above both endpoints + how far OptTS moved it."""
    above = None
    if seed_energy_eV is not None and reactant_energy_eV is not None and product_energy_eV is not None:
        above = bool(seed_energy_eV > reactant_energy_eV and seed_energy_eV > product_energy_eV)
    return {
        "seed_energy_eV": seed_energy_eV,
        "seed_above_both_endpoints": above,
        "ts_seed_rmsd_A": kabsch_rmsd(seed_atoms, final_atoms) if final_atoms is not None else None,
    }


__all__ = [
    "build_optts_input",
    "run_orca_subprocess",
    "hartree_to_ev",
    "parse_frequencies",
    "parse_final_energy_hartree",
    "parse_normal_modes",
    "extract_final_atoms",
    "kabsch_rmsd",
    "reactive_distance_summary",
    "validate_single_imaginary_mode",
    "frequency_block_provenance",
    "connectivity_matrix",
    "bond_graph_diff",
    "classify_basin_match",
    "mode_reactive_atom_fraction",
    "mode_vs_reactant_to_product_cosine",
    "bond_signs_match",
    "displace_and_relax",
    "basin_connectivity_check",
    "seed_quality_report",
    "read_atoms",
]
