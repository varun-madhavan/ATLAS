"""
Chemistry Analysis Helpers

Composable ASE snippets for initial IS/FS geometry analysis. These are
suggested starting points — adapt freely, use subsets, or write completely
different analysis code as the specific system requires.

Dependencies: ase, numpy, matplotlib
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.atoms import Atoms
from ase.io import read
from ase.visualize.plot import plot_atoms


# ---------------------------------------------------------------------------
# Structure loading
# ---------------------------------------------------------------------------


def load_structure(path: str | Path) -> Atoms:
    """Load a POSCAR/CONTCAR, falling back to explicit VASP format if needed."""
    try:
        return read(str(path))
    except Exception:
        return read(str(path), format="vasp")


# ---------------------------------------------------------------------------
# Species and index helpers
# ---------------------------------------------------------------------------


def get_species_index_map(atoms: Atoms) -> dict[str, list[int]]:
    """
    Return a dict mapping each chemical symbol to its 0-based atom indices,
    in the order they appear in the POSCAR.

    Example: {'Cu': [0, 1, ..., 47], 'O': [48], 'H': [49]}
    """
    index_map: dict[str, list[int]] = defaultdict(list)
    for i, symbol in enumerate(atoms.get_chemical_symbols()):
        index_map[symbol].append(i)
    return dict(index_map)


def find_mobile_atoms(
    atoms_is: Atoms,
    atoms_fs: Atoms,
    threshold: float = 0.3,
) -> list[int]:
    """
    Return 0-based indices of atoms that moved more than `threshold` Å between
    IS and FS, using the minimum image convention (MIC) for periodic boundaries.

    Useful as a first pass for identifying adsorbate candidates. Check the
    result against the species block structure — sometimes slab atoms shift
    slightly and should be excluded despite exceeding the threshold.
    """
    from ase.geometry import find_mic

    displacements = atoms_fs.positions - atoms_is.positions
    wrapped, _ = find_mic(displacements, atoms_is.cell, pbc=atoms_is.pbc)
    distances = np.linalg.norm(wrapped, axis=1)
    return [i for i, d in enumerate(distances) if d > threshold]


def get_displacement_per_atom(atoms_is: Atoms, atoms_fs: Atoms) -> list[float]:
    """
    Return the MIC displacement magnitude (Å) for each atom between IS and FS.
    Index matches POSCAR atom ordering.
    """
    from ase.geometry import find_mic

    displacements = atoms_fs.positions - atoms_is.positions
    wrapped, _ = find_mic(displacements, atoms_is.cell, pbc=atoms_is.pbc)
    return list(np.linalg.norm(wrapped, axis=1))


# ---------------------------------------------------------------------------
# Endpoint compatibility
# ---------------------------------------------------------------------------


def check_endpoint_compatibility(atoms_is: Atoms, atoms_fs: Atoms) -> list[str]:
    """
    Return a list of incompatibility warnings between IS and FS.
    An empty list means the endpoints pass all basic compatibility checks for NEB.

    Checks: total atom count, per-species counts, and cell vector consistency.
    Does not check coordinate overlap or physical chemistry — those require
    visual inspection and domain judgment.
    """
    issues: list[str] = []

    if len(atoms_is) != len(atoms_fs):
        issues.append(
            f"Atom count mismatch: IS has {len(atoms_is)}, FS has {len(atoms_fs)}"
        )

    symbols_is = sorted(atoms_is.get_chemical_symbols())
    symbols_fs = sorted(atoms_fs.get_chemical_symbols())
    if symbols_is != symbols_fs:
        from collections import Counter

        counts_is = Counter(atoms_is.get_chemical_symbols())
        counts_fs = Counter(atoms_fs.get_chemical_symbols())
        diff = {
            k: (counts_is.get(k, 0), counts_fs.get(k, 0))
            for k in set(counts_is) | set(counts_fs)
            if counts_is.get(k) != counts_fs.get(k)
        }
        issues.append(f"Species count mismatch: {diff}")

    cell_is = np.array(atoms_is.get_cell())
    cell_fs = np.array(atoms_fs.get_cell())
    if not np.allclose(cell_is, cell_fs, atol=0.01):
        issues.append(
            "Cell vectors differ between IS and FS — verify same unit cell."
        )

    return issues


# ---------------------------------------------------------------------------
# Distance checks
# ---------------------------------------------------------------------------


def min_pairwise_distance(atoms: Atoms, indices: list[int] | None = None) -> float:
    """
    Return the minimum pairwise distance (Å) among atoms, using MIC.
    If `indices` is provided, only consider those atoms.

    Useful for detecting atom overlaps (distances < ~1.5 Å are suspicious
    for most element combinations in surface chemistry).
    """
    subset = atoms[indices] if indices is not None else atoms
    dists = subset.get_all_distances(mic=True)
    np.fill_diagonal(dists, np.inf)
    return float(dists.min())


def get_nearest_neighbours(
    atoms: Atoms,
    index: int,
    n: int = 4,
    cutoff: float = 3.5,
) -> list[tuple[int, str, float]]:
    """
    Return the `n` nearest neighbours of atom `index` within `cutoff` Å.
    Each entry is (neighbour_index, symbol, distance_Å).
    """
    symbols = atoms.get_chemical_symbols()
    dists = atoms.get_distances(index, range(len(atoms)), mic=True)
    dists[index] = np.inf
    within = [(i, symbols[i], dists[i]) for i in range(len(atoms)) if dists[i] <= cutoff]
    within.sort(key=lambda x: x[2])
    return within[:n]


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def save_geometry_view(
    atoms: Atoms,
    output_path: str | Path,
    title: str = "",
) -> None:
    """
    Save a 3-panel (XY / XZ / YZ) ASE structure view to a PNG file.

    By convention, save to workspace/analysis_output/chemistry_analysis/.
    Use ASE's plot_atoms with matplotlib for rendering, or adapt save_atoms_preview_png()
    from skills/neb-path-and-inputs-setup/references/common/neb_interpolation.py.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    projections = [("XY", "0x,0y,0z"), ("XZ", "90x,0y,0z"), ("YZ", "0x,90y,0z")]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), constrained_layout=True)

    try:
        for ax, (label, rotation) in zip(axes, projections):
            plot_atoms(atoms, ax=ax, rotation=rotation, show_unit_cell=2, scale=0.9)
            if label == "XZ":
                ax.invert_yaxis()
            ax.set_title(label, fontsize=10)
            ax.set_axis_off()
        if title:
            fig.suptitle(title, fontsize=11)
        fig.savefig(output_path, dpi=120)
        print(f"Saved geometry view: {output_path}")
    finally:
        plt.close(fig)


def save_is_fs_comparison(
    atoms_is: Atoms,
    atoms_fs: Atoms,
    output_path: str | Path,
    highlight_indices: list[int] | None = None,
) -> None:
    """
    Save a side-by-side XY-projection comparison of IS and FS to a PNG.
    Useful for quickly verifying that the adsorbate motion is as expected.

    `highlight_indices`: if provided, a red marker is overlaid on those atoms
    in both panels to help visually verify adsorbate index assignment.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_is, ax_fs) = plt.subplots(1, 2, figsize=(8, 4), constrained_layout=True)

    try:
        for ax, atoms, label in [(ax_is, atoms_is, "IS"), (ax_fs, atoms_fs, "FS")]:
            plot_atoms(atoms, ax=ax, rotation="0x,0y,0z", show_unit_cell=2, scale=0.9)
            ax.set_title(label, fontsize=12)
            ax.set_axis_off()
            if highlight_indices:
                for idx in highlight_indices:
                    x, y = atoms.positions[idx, 0], atoms.positions[idx, 1]
                    ax.plot(x, y, "r*", markersize=12, zorder=10)

        fig.savefig(output_path, dpi=120)
        print(f"Saved IS/FS comparison: {output_path}")
    finally:
        plt.close(fig)
