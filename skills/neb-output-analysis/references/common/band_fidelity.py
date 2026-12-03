"""Chemical-fidelity and failure-class diagnostics for a NEB band.

Backend-agnostic: operates on any list of ASE ``Atoms`` (a relaxed band, an
interpolated path, an IRC path joined end to end). Depends only on numpy and
ASE so it runs inside the agent sandbox.

The single-step and energy criteria follow the public NEBscape analysis
(Jung et al. 2026, MIT licensed): images are partitioned by the adsorbate bond
graph (slab atoms excluded, bonds at ``mult`` times the covalent-radius sum),
the "chemical transition state" is the highest maximum inside the segment
where the graph changes, and a band is single-step when the transition region
is one concave-down segment with no minimum inside it. The energy criterion
holds when the global maximum is that chemical transition state. See the
NEBscape license in ``THIRD_PARTY_NOTICES.md`` at the root of the repository.

The failure sub-classes on top of that are ATLAS's own and exist so that a
band which did not converge can be labelled by *cause*:

    unphysical          non-finite frames or exploding forces
    path_defect         a discontinuity, a collision, or the bond graph
                        flipping back and forth along the band
    multistep           a genuine intermediate (three or more graph groups
                        with a minimum between maxima)
    failed_energy_criterion
                        single-step, but the global maximum is not the
                        chemical transition state
    stalled_near_saddle single-step, energy criterion holds, and the peak
                        image is already below the local force target while
                        the whole-band residual is not
    false_success       the band "converged" but fails single-step or the
                        energy criterion
    barrierless         no maximum inside the transition region
    passes              single-step, energy criterion, finite, no defects

Typical use from an analysis script::

    from band_fidelity import band_report
    report = band_report(images, slab_indices=range(64),
                         mobile_indices=[4, 5, 10, 64, 65],
                         converged=False)
    print(json.dumps(report, indent=2))

or from the shell::

    python band_fidelity.py neb_path.traj --slab-count 64 \
        --mobile-indices 4 5 10 64 65 --unconverged
"""

from __future__ import annotations

import argparse
import json
from itertools import permutations
from typing import Iterable, Sequence

import numpy as np
from ase import neighborlist
from ase.data import covalent_radii
from ase.geometry import find_mic
from ase.io import read


# --------------------------------------------------------------------------- #
# Element-labelled graph isomorphism without networkx.
# --------------------------------------------------------------------------- #


def adsorbate_adjacency(atoms, slab_indices: Iterable[int], mult: float = 0.8):
    """Return (adjacency, labels, atom_indices) for the non-slab atoms."""
    slab = set(int(i) for i in slab_indices)
    ads = [i for i in range(len(atoms)) if i not in slab]
    cutoffs = neighborlist.natural_cutoffs(atoms, mult=mult)
    nl = neighborlist.NeighborList(cutoffs, self_interaction=False, bothways=True)
    nl.update(atoms)
    full = nl.get_connectivity_matrix(sparse=False)
    adjacency = np.asarray(full)[np.ix_(ads, ads)].astype(bool)
    labels = np.asarray(atoms.numbers)[ads]
    return adjacency, labels, ads


def _invariant(adjacency: np.ndarray, labels: np.ndarray):
    rows = []
    for i in range(len(labels)):
        neigh = tuple(sorted(int(labels[j]) for j in np.flatnonzero(adjacency[i])))
        rows.append((int(labels[i]), neigh))
    return tuple(sorted(rows))


def graphs_isomorphic(first, second) -> bool:
    """Exact element-labelled isomorphism for small adsorbate graphs."""
    a1, l1 = first
    a2, l2 = second
    if len(l1) != len(l2):
        return False
    if _invariant(a1, l1) != _invariant(a2, l2):
        return False
    try:  # networkx gives a faster exact answer when available
        import networkx as nx  # type: ignore

        g1 = nx.from_numpy_array(a1.astype(int))
        g2 = nx.from_numpy_array(a2.astype(int))
        for g, labels in ((g1, l1), (g2, l2)):
            for node, z in enumerate(labels):
                g.nodes[node]["z"] = int(z)
        return bool(
            nx.is_isomorphic(
                g1, g2, node_match=nx.algorithms.isomorphism.categorical_node_match("z", None)
            )
        )
    except ImportError:
        pass
    # Backtracking search restricted to same-element candidates.
    n = len(l1)
    order = sorted(range(n), key=lambda i: -int(a1[i].sum()))
    candidates = {i: [j for j in range(n) if l2[j] == l1[i]] for i in range(n)}
    mapping: dict[int, int] = {}
    used: set[int] = set()

    def extend(k: int) -> bool:
        if k == n:
            return True
        i = order[k]
        for j in candidates[i]:
            if j in used:
                continue
            ok = True
            for i2, j2 in mapping.items():
                if a1[i, i2] != a2[j, j2]:
                    ok = False
                    break
            if not ok:
                continue
            mapping[i] = j
            used.add(j)
            if extend(k + 1):
                return True
            del mapping[i]
            used.discard(j)
        return False

    return extend(0)


# --------------------------------------------------------------------------- #
# NEBscape fidelity rules.
# --------------------------------------------------------------------------- #


def _extrema(energies: np.ndarray, kind: str) -> np.ndarray:
    """Indices of >= (maxima) or <= (minima) relative extrema, clipped edges."""
    padded = np.concatenate(([energies[0]], energies, [energies[-1]]))
    left, mid, right = padded[:-2], padded[1:-1], padded[2:]
    if kind == "max":
        mask = (mid >= left) & (mid >= right)
    else:
        mask = (mid <= left) & (mid <= right)
    return np.flatnonzero(mask)


def partition_profile(images, slab_indices, mult: float = 0.8):
    graphs = [adsorbate_adjacency(a, slab_indices, mult)[:2] for a in images]
    n = len(images)
    same = np.zeros((n, n), dtype=bool)
    for i in range(n):
        same[i, i] = True
        for j in range(i + 1, n):
            same[i, j] = same[j, i] = graphs_isomorphic(graphs[i], graphs[j])
    # contiguous runs of mutually isomorphic images
    partitions = []
    start = 0
    for i in range(1, n + 1):
        if i == n or not same[start, i]:
            partitions.append(np.arange(start, i))
            start = i
    groups = {i: np.flatnonzero(same[i]) for i in range(n)}
    initial, final = groups[0], groups[n - 1]
    transition = np.arange(initial[-1] + 1, final[0])
    canonical = {0, n - 1}
    if len(transition):
        canonical.add(int(transition[0]))
    for i in list(groups):
        if i in canonical:
            continue
        g = groups[i]
        if np.array_equal(g, initial) or np.array_equal(g, final):
            groups.pop(i)
        elif len(transition) and np.array_equal(g, transition):
            groups.pop(i)
    groups["IS"] = groups.pop(0)
    groups["FS"] = groups.pop(n - 1)
    if len(transition):
        groups["TS"] = groups.pop(int(transition[0]))
    return groups, partitions, same


def chemical_transition_image(energies, transition, maxima, minima) -> int:
    last = len(energies) - 1
    upper = int(np.ceil(transition))
    while upper not in maxima and upper not in minima and upper != last:
        upper += 1
    upper_max = upper if upper in maxima or upper == last else None
    lower = int(np.floor(transition))
    while lower not in maxima and lower not in minima and lower != 0:
        lower -= 1
    lower_max = lower if lower in maxima or lower == 0 else None
    if lower_max is None:
        return int(upper_max)
    if upper_max is None:
        return int(lower_max)
    return int(upper_max if energies[lower_max] < energies[upper_max] else lower_max)


def chemical_fidelity(images, slab_indices, energies, mult: float = 0.8) -> dict:
    energies = np.asarray(energies, dtype=float)
    groups, partitions, _ = partition_profile(images, slab_indices, mult)
    result = {
        "single_step_criterion": False,
        "energy_criterion": False,
        "barrier_less": False,
        "chemical_transition_image": None,
        "chemical_transition_segment": None,
        "graph_groups": {str(k): v.tolist() for k, v in groups.items()},
        "graph_partitions": [p.tolist() for p in partitions],
        "peak_image": int(np.argmax(energies)),
    }
    if np.array_equal(groups["IS"], groups["FS"]):
        result["status"] = "same_endpoint_connectivity"
        return result
    result["status"] = "evaluated"
    maxima = _extrema(energies, "max")
    minima = _extrema(energies, "min")
    result["energy_maxima"] = maxima.tolist()
    result["energy_minima"] = minima.tolist()

    ts_image = None
    if len(groups) == 2:
        transition = (partitions[0][-1] + partitions[1][0]) / 2
        ts_image = chemical_transition_image(energies, transition, maxima, minima)
        result["single_step_criterion"] = True
        result["barrier_less"] = ts_image in (0, len(images) - 1)
    elif len(groups) == 3:
        if "TS" in groups:
            ts_group = groups["TS"]
            for lo, hi in zip(minima[:-1], minima[1:]):
                segment = np.arange(lo, hi + 1)
                if np.all(np.isin(ts_group, segment)) and np.all(~np.isin(ts_group, minima)):
                    ts_image = int(segment[np.argmax(energies[segment])])
                    result["single_step_criterion"] = True
                    break
        else:
            transition = (groups["IS"][-1] + groups["FS"][0]) / 2
            ts_image = chemical_transition_image(energies, transition, maxima, minima)
            result["single_step_criterion"] = True

    result["chemical_transition_image"] = ts_image
    if result["barrier_less"]:
        return result
    if result["single_step_criterion"] and ts_image == int(np.argmax(energies)):
        result["energy_criterion"] = True
    elif result["single_step_criterion"] and ts_image is not None:
        lower = int(minima[minima < ts_image].max())
        upper = int(minima[minima > ts_image].min())
        result["chemical_transition_segment"] = [lower, ts_image, upper]
    return result


# --------------------------------------------------------------------------- #
# ATLAS failure-class features.
# --------------------------------------------------------------------------- #


def band_features(
    images,
    slab_indices,
    energies,
    forces: Sequence[np.ndarray | None] | None = None,
    mobile_indices: Sequence[int] | None = None,
    mult: float = 0.8,
) -> dict:
    """Geometric and force features used to assign a failure sub-class."""
    slab = set(int(i) for i in slab_indices)
    ads = [i for i in range(len(images[0])) if i not in slab]
    mobile = list(mobile_indices) if mobile_indices is not None else ads
    energies = np.asarray(energies, dtype=float)
    finite = bool(
        np.all(np.isfinite(energies))
        and all(np.all(np.isfinite(a.positions)) for a in images)
    )
    cell, pbc = images[0].cell, images[0].pbc

    adjacent_disp = []
    for a, b in zip(images[:-1], images[1:]):
        d = find_mic(b.positions - a.positions, cell, pbc)[0]
        adjacent_disp.append(float(np.linalg.norm(d[mobile], axis=1).max()))

    min_ratio = np.inf
    numbers = images[0].numbers
    for a in images:
        dm = a.get_all_distances(mic=True)
        for i in ads:
            for j in range(len(a)):
                if j == i:
                    continue
                ratio = dm[i, j] / (covalent_radii[numbers[i]] + covalent_radii[numbers[j]])
                min_ratio = min(min_ratio, ratio)

    _, partitions, same = partition_profile(images, slab_indices, mult)
    n = len(images)
    is_like = [bool(same[0, i]) for i in range(n)]
    fs_like = [bool(same[n - 1, i]) for i in range(n)]
    graph_flip = False
    seen_non_is = False
    for i in range(n):
        if not is_like[i]:
            seen_non_is = True
        elif seen_non_is:
            graph_flip = True
            break
    seen_fs = False
    for i in range(n):
        if fs_like[i]:
            seen_fs = True
        elif seen_fs and not is_like[i]:
            graph_flip = True
            break

    peak = int(np.argmax(energies))
    jumps = np.abs(np.diff(energies))
    jumps_off_peak = [
        float(j) for k, j in enumerate(jumps) if k not in (peak - 1, peak)
    ]

    peak_force = None
    max_force_any = None
    if forces is not None:
        vals = []
        for f in forces:
            if f is None or not np.all(np.isfinite(f)):
                vals.append(None)
            else:
                vals.append(float(np.linalg.norm(np.asarray(f)[mobile], axis=1).max()))
        peak_force = vals[peak]
        known = [v for v in vals if v is not None]
        max_force_any = max(known) if known else None

    return {
        "finite": finite,
        "max_adjacent_mobile_displacement_A": float(max(adjacent_disp)) if adjacent_disp else 0.0,
        "min_adsorbate_pair_distance_over_covalent_sum": float(min_ratio),
        "graph_flip": graph_flip,
        "graph_partition_count": len(partitions),
        "max_energy_jump_off_peak_eV": float(max(jumps_off_peak)) if jumps_off_peak else 0.0,
        "peak_image": peak,
        "peak_image_max_force_eV_A": peak_force,
        "max_force_any_image_eV_A": max_force_any,
    }


# Starting values, reviewed against the released NEBscape bands on 2026-09-06.
# Energy-weighted springs cluster images near the peak and leave 1.0-1.3 A gaps
# elsewhere even on bands the static workflow accepts, so the displacement and
# energy-jump thresholds are deliberately loose. Revisit on a labelled sample.
CLASS_THRESHOLDS = {
    "displacement_A": 1.5,
    "collision_ratio": 0.7,
    "explode_force_eV_A": 3.0,
    "energy_jump_eV": 1.2,
    "peak_force_eV_A": 0.10,
}


def band_warnings(features: dict) -> list[str]:
    """Non-fatal observations worth recording even for a passing band."""
    t = CLASS_THRESHOLDS
    f = features
    warnings = []
    if f["max_adjacent_mobile_displacement_A"] > t["displacement_A"]:
        warnings.append(
            "coarse resolution: adjacent images differ by "
            f"{f['max_adjacent_mobile_displacement_A']:.2f} A on mobile atoms"
        )
    if f["min_adsorbate_pair_distance_over_covalent_sum"] < t["collision_ratio"]:
        warnings.append("close contact involving an adsorbate atom")
    if f["graph_flip"]:
        warnings.append("bond graph returns to an earlier state along the band")
    return warnings


def classify_band(fidelity: dict, features: dict, converged: bool | None) -> str:
    """Assign one class. Precedence is fixed on purpose.

    Converged bands are judged on fidelity alone (``passes`` or
    ``false_success``); geometric defects on a converged band are reported as
    warnings, because the static workflow accepts such bands and the point of
    the class is to say what an agent has to *fix*. Unconverged bands are
    classified by cause: unphysical, path defect, multistep, failed energy
    criterion, barrierless, stalled near the saddle, or unclassified.
    """
    t = CLASS_THRESHOLDS
    f = features
    fidelity_ok = (
        fidelity.get("status") == "evaluated"
        and fidelity["single_step_criterion"]
        and fidelity["energy_criterion"]
        and not fidelity["barrier_less"]
    )
    if not f["finite"] or (
        f["max_force_any_image_eV_A"] is not None
        and f["max_force_any_image_eV_A"] > t["explode_force_eV_A"]
    ):
        return "unphysical"
    if converged:
        if fidelity["barrier_less"]:
            return "barrierless"
        return "passes" if fidelity_ok else "false_success"
    if (
        f["max_adjacent_mobile_displacement_A"] > t["displacement_A"]
        or f["min_adsorbate_pair_distance_over_covalent_sum"] < t["collision_ratio"]
        or f["graph_flip"]
        or fidelity.get("status") == "same_endpoint_connectivity"
    ):
        return "path_defect"
    if fidelity["barrier_less"]:
        return "barrierless"
    if not fidelity["single_step_criterion"]:
        return "multistep"
    if not fidelity["energy_criterion"]:
        return "failed_energy_criterion"
    if (
        f["peak_image_max_force_eV_A"] is not None
        and f["peak_image_max_force_eV_A"] < t["peak_force_eV_A"]
        and f["max_energy_jump_off_peak_eV"] <= t["energy_jump_eV"]
    ):
        return "stalled_near_saddle"
    return "not_converged_unclassified"


def band_report(
    images,
    slab_indices,
    energies=None,
    forces=None,
    mobile_indices=None,
    converged: bool | None = None,
    mult: float = 0.8,
) -> dict:
    """One-call summary: fidelity, features, and the failure sub-class."""
    if energies is None:
        energies = [a.get_potential_energy() for a in images]
    if forces is None:
        forces = []
        for a in images:
            try:
                forces.append(np.asarray(a.get_forces(apply_constraint=False)))
            except Exception:  # calculator results absent for this frame
                forces.append(None)
    fidelity = chemical_fidelity(images, slab_indices, energies, mult)
    features = band_features(images, slab_indices, energies, forces, mobile_indices, mult)
    return {
        "converged_input_flag": converged,
        "fidelity": fidelity,
        "features": features,
        "failure_class": classify_band(fidelity, features, converged),
        "warnings": band_warnings(features),
        "thresholds": CLASS_THRESHOLDS,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("band", help="ASE-readable multi-frame file")
    parser.add_argument("--slab-count", type=int, help="leading atoms are slab")
    parser.add_argument("--slab-indices", type=int, nargs="*")
    parser.add_argument("--mobile-indices", type=int, nargs="*")
    parser.add_argument("--energy-key", help="atoms.info key when no calculator results")
    parser.add_argument("--forces-key", help="atoms.arrays key when no calculator results")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--converged", action="store_true")
    group.add_argument("--unconverged", action="store_true")
    args = parser.parse_args()

    images = read(args.band, ":")
    if args.slab_indices:
        slab = args.slab_indices
    elif args.slab_count is not None:
        slab = list(range(args.slab_count))
    else:
        parser.error("give --slab-count or --slab-indices")
    energies = [a.info[args.energy_key] for a in images] if args.energy_key else None
    forces = [a.arrays.get(args.forces_key) for a in images] if args.forces_key else None
    converged = True if args.converged else (False if args.unconverged else None)
    report = band_report(images, slab, energies, forces, args.mobile_indices, converged)
    print(json.dumps(report, indent=2, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))


if __name__ == "__main__":
    _main()
