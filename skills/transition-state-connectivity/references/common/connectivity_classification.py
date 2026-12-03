"""PBC-aware diagnostics for classifying relaxed IRC branch minima.

These helpers deliberately use fixed atom mapping. Symmetry-equivalent atoms or
adsorption sites require explicit chemical adjudication instead of a forced
automatic match.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from ase.data import covalent_radii
from ase.geometry import find_mic


def _validated_indices(atoms: Any, indices: Sequence[int]) -> list[int]:
    result = sorted(set(int(index) for index in indices))
    if any(index < 0 or index >= len(atoms) for index in result):
        raise IndexError("Structure-comparison indices fall outside the atom array.")
    return result


def bond_set(
    atoms: Any,
    indices: Sequence[int],
    *,
    radius_scale: float = 1.2,
) -> set[tuple[int, int]]:
    """Return covalent-radius bonds within ``indices`` using MIC distances."""

    selected = _validated_indices(atoms, indices)
    numbers = atoms.get_atomic_numbers()
    bonds: set[tuple[int, int]] = set()
    for position, first in enumerate(selected):
        for second in selected[position + 1 :]:
            cutoff = radius_scale * (
                covalent_radii[numbers[first]] + covalent_radii[numbers[second]]
            )
            if float(atoms.get_distance(first, second, mic=True)) <= cutoff:
                bonds.add((first, second))
    return bonds


def cross_coordination_set(
    atoms: Any,
    reactive_indices: Sequence[int],
    surface_indices: Sequence[int],
    *,
    radius_scale: float = 1.25,
) -> set[tuple[int, int]]:
    """Return reactive-to-surface coordination edges using MIC distances."""

    reactive = _validated_indices(atoms, reactive_indices)
    surface = _validated_indices(atoms, surface_indices)
    numbers = atoms.get_atomic_numbers()
    edges: set[tuple[int, int]] = set()
    for first in reactive:
        for second in surface:
            cutoff = radius_scale * (
                covalent_radii[numbers[first]] + covalent_radii[numbers[second]]
            )
            if float(atoms.get_distance(first, second, mic=True)) <= cutoff:
                edges.add((first, second))
    return edges


def _mapped_displacements(
    candidate: Any, reference: Any, indices: Sequence[int]
) -> np.ndarray:
    selected = _validated_indices(candidate, indices)
    if len(candidate) != len(reference):
        raise ValueError("Candidate and reference atom counts differ.")
    if candidate.get_chemical_symbols() != reference.get_chemical_symbols():
        raise ValueError("Candidate and reference atom ordering/species differ.")
    difference = candidate.positions[selected] - reference.positions[selected]
    if bool(np.any(reference.pbc)):
        difference, _ = find_mic(difference, reference.cell, pbc=reference.pbc)
        return np.asarray(difference, dtype=float)

    candidate_positions = np.asarray(candidate.positions[selected], dtype=float)
    reference_positions = np.asarray(reference.positions[selected], dtype=float)
    candidate_centered = candidate_positions - candidate_positions.mean(axis=0)
    reference_centered = reference_positions - reference_positions.mean(axis=0)
    covariance = candidate_centered.T @ reference_centered
    left, _, right = np.linalg.svd(covariance)
    correction = np.eye(3)
    correction[-1, -1] = np.sign(np.linalg.det(left @ right))
    rotation = left @ correction @ right
    return candidate_centered @ rotation - reference_centered


def compare_minimum(
    candidate: Any,
    reference: Any,
    *,
    reactive_indices: Sequence[int],
    surface_indices: Sequence[int] = (),
    rmsd_threshold_A: float = 0.35,
    max_displacement_threshold_A: float = 0.75,
) -> dict[str, Any]:
    """Return strict topology, coordination, and mapped-geometry diagnostics."""

    reactive = _validated_indices(reference, reactive_indices)
    surface = _validated_indices(reference, surface_indices)
    comparison_indices = sorted(set(reactive + surface))
    if not comparison_indices:
        raise ValueError("At least one comparison atom is required.")

    candidate_bonds = bond_set(candidate, reactive)
    reference_bonds = bond_set(reference, reactive)
    candidate_coordination = cross_coordination_set(candidate, reactive, surface)
    reference_coordination = cross_coordination_set(reference, reactive, surface)
    displacements = _mapped_displacements(candidate, reference, comparison_indices)
    magnitudes = np.linalg.norm(displacements, axis=1)
    rmsd = float(np.sqrt(np.mean(np.square(magnitudes))))
    maximum = float(np.max(magnitudes))
    topology_match = candidate_bonds == reference_bonds
    coordination_match = candidate_coordination == reference_coordination
    geometry_match = (
        rmsd <= rmsd_threshold_A and maximum <= max_displacement_threshold_A
    )
    return {
        "strict_match": topology_match and coordination_match and geometry_match,
        "topology_match": topology_match,
        "coordination_match": coordination_match,
        "geometry_match": geometry_match,
        "reactive_bonds_candidate": sorted(candidate_bonds),
        "reactive_bonds_reference": sorted(reference_bonds),
        "surface_coordination_candidate": sorted(candidate_coordination),
        "surface_coordination_reference": sorted(reference_coordination),
        "mapped_rmsd_A": rmsd,
        "mapped_max_displacement_A": maximum,
        "rmsd_threshold_A": rmsd_threshold_A,
        "max_displacement_threshold_A": max_displacement_threshold_A,
    }


def classify_branches(
    negative_branch: Any,
    positive_branch: Any,
    known_minima: Mapping[str, Any],
    *,
    expected_pair: tuple[str, str],
    reactive_indices: Sequence[int],
    surface_indices: Sequence[int] = (),
) -> dict[str, Any]:
    """Classify two relaxed branches against atom-mapped known minima."""

    diagnostics: dict[str, dict[str, Any]] = {}
    branch_matches: dict[str, list[str]] = {}
    for branch_label, branch in (
        ("negative", negative_branch),
        ("positive", positive_branch),
    ):
        diagnostics[branch_label] = {}
        branch_matches[branch_label] = []
        for minimum_label, minimum in known_minima.items():
            result = compare_minimum(
                branch,
                minimum,
                reactive_indices=reactive_indices,
                surface_indices=surface_indices,
            )
            diagnostics[branch_label][minimum_label] = result
            if result["strict_match"]:
                branch_matches[branch_label].append(minimum_label)

    if any(len(matches) != 1 for matches in branch_matches.values()):
        verdict = "inconclusive"
    else:
        negative_label = branch_matches["negative"][0]
        positive_label = branch_matches["positive"][0]
        if negative_label == positive_label:
            verdict = "same_basin"
        elif {negative_label, positive_label} == set(expected_pair):
            verdict = "verified_expected_connection"
        else:
            verdict = "verified_unexpected_connection"

    return {
        "verdict": verdict,
        "expected_pair": list(expected_pair),
        "branch_matches": branch_matches,
        "diagnostics": diagnostics,
    }


def reaction_chain_complete(
    connections: Iterable[tuple[str, str]],
    *,
    initial_label: str,
    final_label: str,
) -> bool:
    """Return whether undirected verified connections link IS to FS."""

    graph: dict[str, set[str]] = {}
    for first, second in connections:
        graph.setdefault(first, set()).add(second)
        graph.setdefault(second, set()).add(first)
    queue: deque[str] = deque([initial_label])
    visited: set[str] = set()
    while queue:
        label = queue.popleft()
        if label == final_label:
            return True
        if label in visited:
            continue
        visited.add(label)
        queue.extend(graph.get(label, set()) - visited)
    return False
