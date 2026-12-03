"""Molecular endpoint diagnostics without a Cartesian acceptance threshold.

Distance-inferred connectivity is a diagnostic, not a bond-order/stereochemistry
assignment or a scientific acceptance decision. Inspect ambiguous contacts,
charge/spin, stereochemistry and the actual pathway alongside these results.
"""

from collections import Counter

from ase.data import covalent_radii
import networkx as nx
import numpy as np


def molecular_graph(atoms, radius_multiplier=1.2):
    graph = nx.Graph()
    graph.add_nodes_from((i, {"element": atom.symbol}) for i, atom in enumerate(atoms))
    distances = atoms.get_all_distances(mic=False)
    contacts = []
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            limit = radius_multiplier * (
                covalent_radii[atoms.numbers[i]] + covalent_radii[atoms.numbers[j]]
            )
            ratio = distances[i, j] / limit
            if ratio < 1:
                graph.add_edge(i, j)
            if 0.9 < ratio < 1.1:
                contacts.append(
                    {
                        "atoms": [i, j],
                        "distance_angstrom": float(distances[i, j]),
                        "cutoff_angstrom": float(limit),
                    }
                )
    return graph, contacts


def molecular_identity_diagnostics(candidate, reference, radius_multiplier=1.2):
    first, contacts_first = molecular_graph(candidate, radius_multiplier)
    second, contacts_second = molecular_graph(reference, radius_multiplier)
    same_order = candidate.get_chemical_symbols() == reference.get_chemical_symbols()
    rmsd = None
    if same_order:
        a = candidate.positions - candidate.positions.mean(axis=0)
        b = reference.positions - reference.positions.mean(axis=0)
        u, _, vt = np.linalg.svd(a.T @ b)
        correction = np.eye(3)
        correction[-1, -1] = np.linalg.det(u @ vt)
        rotation = u @ correction @ vt
        rmsd = float(np.sqrt(np.mean(np.sum((a @ rotation - b) ** 2, axis=1))))

    def fragments(graph):
        return sorted(
            str(sorted(Counter(graph.nodes[i]["element"] for i in component).items()))
            for component in nx.connected_components(graph)
        )

    return {
        "same_element_order": same_order,
        "mapped_bonds_match": same_order
        and {tuple(sorted(e)) for e in first.edges}
        == {tuple(sorted(e)) for e in second.edges},
        "element_labeled_graph_isomorphic": nx.is_isomorphic(
            first, second, node_match=lambda a, b: a["element"] == b["element"]
        ),
        "candidate_fragments": fragments(first),
        "reference_fragments": fragments(second),
        "mapped_rmsd_after_rigid_fit_angstrom": rmsd,
        "candidate_borderline_contacts": contacts_first,
        "reference_borderline_contacts": contacts_second,
        "radius_multiplier": radius_multiplier,
        "unassessed": [
            "bond orders",
            "stereochemistry",
            "electronic state",
            "kinetically meaningful conformational barriers",
        ],
    }
