"""
NEB pathway interpolation and visualization helpers.

These utilities are intentionally composable: callers can use individual helpers
for endpoint preparation and visual checks, or call ``interpolate`` for the
canonical species-sort, spectator-align, IDPP interpolation flow.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ase.atoms import Atoms
from ase.build import minimize_rotation_and_translation
from ase.geometry import find_mic
from ase.io import read
from ase.mep.neb import NEB
from ase.visualize.plot import plot_atoms


__all__ = [
    "align_rigid_body",
    "align_spectator_atoms",
    "consistent_species_sort",
    "interpolate",
    "interpolate_molecular",
    "read_atoms_robust",
    "save_atoms_preview_png",
    "save_pathway_montage",
]


_ATOM_MAPPING_STRATEGIES = {
    "nearest_by_species",
    "preserve_order_by_species",
}

_PROJECTIONS = [
    ("XY", "0x,0y,0z"),
    ("XZ", "90x,0y,0z"),
    ("YZ", "0x,90y,0z"),
]


def _match_species_block_by_distance(
    initial: Atoms, final: Atoms, initial_indices: np.ndarray, final_indices: np.ndarray
) -> list[int]:
    """
    Build a deterministic one-to-one mapping for one species block using MIC-aware
    distances. This avoids same-species endpoint swaps that can look like
    unphysical rotations in NEB interpolation.
    """
    if len(initial_indices) != len(final_indices):
        raise ValueError(
            "Initial and final structures have different counts for at least one species."
        )

    pair_candidates: list[tuple[float, int, int]] = []
    for initial_idx in initial_indices:
        for final_idx in final_indices:
            displacement = final.positions[final_idx] - initial.positions[initial_idx]
            wrapped_disp, _ = find_mic(
                displacement[np.newaxis, :], initial.cell, pbc=initial.pbc
            )
            distance = float(np.linalg.norm(wrapped_disp[0]))
            pair_candidates.append((distance, int(initial_idx), int(final_idx)))

    pair_candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    assigned_initial: set[int] = set()
    assigned_final: set[int] = set()
    matched_final_by_initial: dict[int, int] = {}

    for _, initial_idx, final_idx in pair_candidates:
        if initial_idx in assigned_initial or final_idx in assigned_final:
            continue
        assigned_initial.add(initial_idx)
        assigned_final.add(final_idx)
        matched_final_by_initial[initial_idx] = final_idx
        if len(assigned_initial) == len(initial_indices):
            break

    if len(matched_final_by_initial) != len(initial_indices):
        raise ValueError("Failed to build a complete one-to-one species mapping.")

    return [
        matched_final_by_initial[int(initial_idx)] for initial_idx in initial_indices
    ]


def _plot_atoms_projections(
    atoms: Atoms,
    axes: np.ndarray,
    *,
    show_titles: bool,
    title_fontsize: int,
) -> None:
    for axis, (title, rotation) in zip(axes, _PROJECTIONS):
        plot_atoms(
            atoms,
            ax=axis,
            rotation=rotation,
            show_unit_cell=2,
            scale=0.9,
        )
        if title == "XZ":
            axis.invert_yaxis()
        if show_titles:
            axis.set_title(title, fontsize=title_fontsize)
        axis.set_axis_off()


def read_atoms_robust(path: str) -> Atoms:
    """
    Read Atoms from a path, falling back to VASP format if format guessing fails.
    """
    try:
        return read(path)
    except Exception:
        # Fallback to VASP format
        return read(path, format="vasp")


def _species_counts(symbols: list[str]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for symbol in symbols:
        counts[symbol] += 1
    return dict(counts)


def _final_indices_by_symbol(symbols: list[str]) -> dict[str, list[int]]:
    indices_by_symbol: dict[str, list[int]] = defaultdict(list)
    for index, symbol in enumerate(symbols):
        indices_by_symbol[symbol].append(index)
    return indices_by_symbol


def _validate_atom_mapping(atom_mapping: str | None) -> str:
    if atom_mapping in _ATOM_MAPPING_STRATEGIES:
        return atom_mapping
    choices = ", ".join(sorted(_ATOM_MAPPING_STRATEGIES))
    if atom_mapping is None:
        raise ValueError(
            "Endpoint sorting requires an explicit atom_mapping strategy: "
            f"{choices}."
        )
    raise ValueError(f"Unknown atom_mapping {atom_mapping!r}. Expected one of: {choices}.")


def _order_final_by_sorted_initial(initial_sorted: Atoms, final: Atoms) -> list[int]:
    final_indices_by_symbol = _final_indices_by_symbol(final.get_chemical_symbols())
    sorted_symbols = initial_sorted.get_chemical_symbols()
    final_order: list[int] = []
    block_start = 0

    while block_start < len(sorted_symbols):
        symbol = sorted_symbols[block_start]
        block_end = block_start
        while block_end < len(sorted_symbols) and sorted_symbols[block_end] == symbol:
            block_end += 1

        initial_block_indices = np.arange(block_start, block_end, dtype=int)
        final_block_indices = np.array(final_indices_by_symbol[symbol], dtype=int)
        final_order.extend(
            _match_species_block_by_distance(
                initial_sorted, final, initial_block_indices, final_block_indices
            )
        )
        block_start = block_end

    return final_order


def _order_final_by_species_order(initial_sorted: Atoms, final: Atoms) -> list[int]:
    final_indices_by_symbol = _final_indices_by_symbol(final.get_chemical_symbols())
    final_offsets_by_symbol: dict[str, int] = defaultdict(int)
    final_order: list[int] = []

    for symbol in initial_sorted.get_chemical_symbols():
        offset = final_offsets_by_symbol[symbol]
        final_order.append(final_indices_by_symbol[symbol][offset])
        final_offsets_by_symbol[symbol] += 1

    return final_order


def consistent_species_sort(
    initial: Atoms, final: Atoms | None = None, *, atom_mapping: str | None = None
) -> tuple[Atoms, Atoms] | Atoms:
    """
    Sort structures by species while preserving endpoint atom identity.

    For a single structure, this only groups atoms by species. For endpoint
    pairs, callers must choose an ``atom_mapping`` strategy because either source
    of atom identity can be scientifically correct:

    - ``"nearest_by_species"`` groups atoms by species, then matches same-species
      atoms between endpoints by shortest minimum-image displacement. This is
      useful when endpoint files may have reordered equivalent atoms and the
      smoothest local displacement is the intended correspondence.
    - ``"preserve_order_by_species"`` groups both endpoints by the initial
      endpoint's species order, preserving each endpoint's existing same-species
      order inside those species blocks. This is useful when endpoint file order
      already encodes atom identity, and nearest-neighbor matching could choose
      the wrong same-species atom in symmetric, crowded, or highly rearranged
      structures.
    """
    symbols = initial.get_chemical_symbols()
    sort_indices = np.argsort(symbols, kind="stable")
    initial_sorted = initial[sort_indices]

    if final is not None:
        atom_mapping = _validate_atom_mapping(atom_mapping)
        final_symbols = final.get_chemical_symbols()

        if _species_counts(symbols) != _species_counts(final_symbols):
            raise ValueError(
                "Initial and final structures must have identical species counts."
            )

        if atom_mapping == "nearest_by_species":
            final_order = _order_final_by_sorted_initial(initial_sorted, final)
        else:
            final_order = _order_final_by_species_order(initial_sorted, final)

        final_sorted = final[final_order]
        return initial_sorted, final_sorted

    return initial_sorted


def align_spectator_atoms(
    initial: Atoms, final: Atoms, move_threshold: float = 0.2
) -> Atoms:
    """
    Aligns 'spectator' atoms in the final structure to match the initial structure
    if they have moved less than the `move_threshold`.
    """
    final_aligned = final.copy()
    displacements = final_aligned.positions - initial.positions
    displacements, _ = find_mic(displacements, initial.cell, pbc=initial.pbc)
    distances = np.linalg.norm(displacements, axis=1)

    for i, dist in enumerate(distances):
        if dist < move_threshold:
            final_aligned.positions[i] = initial.positions[i]

    return final_aligned


def align_rigid_body(initial: Atoms, final: Atoms) -> Atoms:
    """
    Rigid-body align the final structure onto the initial structure.

    Removes overall translation and rotation by minimizing the all-atom RMSD
    between the endpoints (Kabsch superposition via ASE's
    ``minimize_rotation_and_translation``). This is the gas-phase / homogeneous
    analog of ``align_spectator_atoms``: a molecule has no anchoring slab, so the
    independently optimized endpoints can differ by an overall orientation that
    would otherwise show up as spurious whole-molecule rotation in the IDPP path.

    The alignment is computed over ALL atoms. If the reacting atoms move enough
    to dominate the RMSD and bias the fit, align over a non-reacting subset
    instead: superimpose copies restricted to the spectator atoms to obtain the
    rotation/translation, then apply that transform to the full structure.

    Both structures must already share a consistent atom ordering (e.g. via
    ``consistent_species_sort``).
    """
    final_aligned = final.copy()
    minimize_rotation_and_translation(initial, final_aligned)
    return final_aligned


def _generate_idpp_images(
    initial: Atoms,
    final: Atoms,
    num_images: int = 10,
    apply_constraint: bool | None = None,
    mic: bool = True,
) -> list[Atoms]:
    """
    Generates interpolated images using the IDPP method.
    Supports both bulk systems and slabs with frozen sublayers.
    Args:
        initial:          Initial state Atoms object.
        final:            Final state Atoms object.
        num_images:       Number of intermediate images (excluding endpoints).
        apply_constraint: Whether to honour FixAtoms constraints during IDPP.
                          None (default) → auto-detected from initial.constraints:
                            - bulk (no constraints) → False
                            - slab (has FixAtoms)   → True
                          Pass True/False to override auto-detection.
    """
    # Auto-detect: bool([]) → False (bulk), bool([FixAtoms(...)]) → True (slab)
    if apply_constraint is None:
        apply_constraint = bool(initial.constraints)
    images = [initial.copy()]
    for _ in range(num_images):
        images.append(initial.copy())
    images.append(final.copy())
    neb = NEB(
        images,
        climb=True,
        method="improvedtangent",
    )
    neb.interpolate(method="idpp", mic=mic, apply_constraint=apply_constraint)
    return list(neb.images)

def interpolate(
    initial: Atoms,
    final: Atoms,
    *,
    atom_mapping: str,
    num_images: int = 10,
    move_threshold: float = 0.2,
) -> list[Atoms]:
    """
    Generate a complete NEB image sequence, including endpoints.

    This is the periodic / surface flow: species sort → spectator alignment →
    IDPP with the minimum-image convention. For gas-phase or homogeneous
    molecular systems, use ``interpolate_molecular`` instead, which rigid-body
    aligns the endpoints and drops the spectator and periodic assumptions.

    ``atom_mapping`` must be explicit:

    - ``"nearest_by_species"`` infers same-species endpoint identity from
      shortest minimum-image displacement.
    - ``"preserve_order_by_species"`` trusts same-species order in the endpoint
      files after grouping both endpoints by species.

    Both strategies can be correct. If path quality is ambiguous, generate both
    pathways and inspect them with ``save_pathway_montage`` before submitting an
    NEB calculation.

    The canonical interpolation flow is:

    1. Sort both endpoints by species with stable same-species correspondence.
    2. Reset spectator atoms in the final endpoint to the initial positions.
    3. Generate IDPP-interpolated images using ASE's NEB implementation.
    """
    initial_sorted, final_sorted = consistent_species_sort(
        initial.copy(),
        final.copy(),
        atom_mapping=atom_mapping,
    )
    final_aligned = align_spectator_atoms(
        initial_sorted, final_sorted, move_threshold=move_threshold
    )
    return _generate_idpp_images(initial_sorted, final_aligned, num_images=num_images)


def interpolate_molecular(
    initial: Atoms,
    final: Atoms,
    *,
    atom_mapping: str,
    num_images: int = 10,
) -> list[Atoms]:
    """
    Generate a complete NEB image sequence for a gas-phase / homogeneous
    molecular system, including endpoints.

    This is the molecular sibling of ``interpolate``. A molecule has no anchoring
    slab and no spectator atoms, and its independently optimized endpoints can
    differ by an overall translation/rotation, so the flow is:

    1. Sort both endpoints by species with stable same-species correspondence.
    2. Rigid-body align the final endpoint onto the initial endpoint
       (``align_rigid_body``) to remove overall translation/rotation.
    3. Generate IDPP-interpolated images without the minimum-image convention or
       FixAtoms constraints (both are periodic / surface concepts).

    ``atom_mapping`` has the same meaning and choices as in ``interpolate``; atom
    permutation (e.g. of equivalent H atoms) still matters for molecules. If path
    quality is ambiguous, generate both mappings and inspect them with
    ``save_pathway_montage`` before submitting. The artifact to watch for here is
    spurious whole-molecule rotation rather than collective spectator motion.
    """
    initial_sorted, final_sorted = consistent_species_sort(
        initial.copy(),
        final.copy(),
        atom_mapping=atom_mapping,
    )
    final_aligned = align_rigid_body(initial_sorted, final_sorted)
    return _generate_idpp_images(
        initial_sorted,
        final_aligned,
        num_images=num_images,
        mic=False,
        apply_constraint=False,
    )


def save_atoms_preview_png(atoms: Atoms, png_path: Path) -> None:
    """
    Save a 3-panel (XY / XZ / YZ) structure preview using ASE plot_atoms.
    """
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(9, 3.4), constrained_layout=True)
    try:
        _plot_atoms_projections(
            atoms,
            axes,
            show_titles=True,
            title_fontsize=10,
        )
        figure.savefig(png_path, dpi=120)
    finally:
        plt.close(figure)


def save_pathway_montage(images: list[Atoms], output_path: Path) -> None:
    """
    Render a single montage of all NEB images across XY/XZ/YZ projections.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = max(1, len(images))
    figure, axes = plt.subplots(
        n_rows,
        3,
        figsize=(11, max(3.2 * n_rows, 4.2)),
        constrained_layout=True,
    )
    axes = np.atleast_2d(axes)

    try:
        for row_idx, atoms in enumerate(images):
            row_label = f"Image {row_idx:02d}"
            _plot_atoms_projections(
                atoms,
                axes[row_idx],
                show_titles=row_idx == 0,
                title_fontsize=11,
            )
            axes[row_idx][0].text(
                -0.08,
                0.5,
                row_label,
                transform=axes[row_idx][0].transAxes,
                ha="right",
                va="center",
                fontsize=9,
            )
        figure.savefig(output_path, dpi=120)
    finally:
        plt.close(figure)
