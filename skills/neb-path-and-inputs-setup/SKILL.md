---
name: neb-path-and-inputs-setup
description: This skill outlines the steps required to correctly prepare inputs for a Nudged Elastic Band (NEB) calculation, including generating an interpolated NEB pathway from the initial state (IS) and final state (FS) geometries and preparing backend-appropriate NEB inputs. Always go through this skill before starting NEB calculations.
metadata:
  short-description: Interpolation and input generation for NEB calculations.
---

Nudged Elastic Band (NEB) calculations are used to find the minimum energy path (MEP) between the reactant and a product. The reactant and product geometries must be relaxed prior to running the NEB calculation to ensure they represent true local minima on the potential energy surface. This skill outlines the steps involved in preparing the inputs for an NEB calculation: 

1. Generating an interpolated NEB pathway from the IS and FS endpoints. The success of the NEB calculation heavily depends on the quality of the initial path. There are a few different strategies available for interpolation. It's difficult to know a priori which strategy will yield the best results for a given system, so a good strategy is to generate paths using all the strategies and visually inspect the generated paths to determine which one is the best. The best path is one which provides the cleanest pathway between the reactants and the products, without any unnecessary rotations of the adsorbates, excessive movement of spectator atoms, or coordinate wrapping artifacts. 

2. Once a path is generated, preparing backend-appropriate input files for NEB calculations. 


## Step 1 — Generate and visually inspect the interpolated NEB pathway

The recommended interpolation method is ASE's IDPP (Image-Dependent Pair Potential) interpolation. IDPP is preferable over linear interpolation, which can lead to atom overlaps or unphysical geometries. IDPP minimizes a surrogate potential that penalizes short contacts and produces physically smoother paths. Before interpolating, prepare the endpoints with:

a. Consistent species ordering and atom mapping: sort atoms by chemical species in both the IS and the FS. There are two equally valid strategies (see `references/common/neb_interpolation.py` for reference implementations). Both atom-mapping strategies can be correct depending on the reaction. Generate pathways with both `nearest_by_species` and `preserve_order_by_species`, inspect them visually, and choose the path that is chemically reasonable. This means avoiding unnecessary rotations, translations, etc. that are not required for the reaction to proceed as anticipated from the initial and final images. This is a very important step, refer to the `selecting the best interpolation path` section below. Note that we want to select the pathway that involves the simplest movement taking the system from the initial state to the final state. This might mean choosing a different atom order than is present in the given endpoints. Understand that the given endpoint geometries are not intended to be perfect, and sometimes you may have to choose a pathway that requires permuting equivalent atoms to get a good path. 

- `nearest_by_species` — Match same-species atoms between endpoints by shortest minimum-image displacement. This is useful when endpoint files may have reordered equivalent atoms and the smoothest local displacement is the intended correspondence.

- `preserve_order_by_species` — Group both endpoints by species while preserving each endpoint's existing same-species order inside the species blocks. This is useful when endpoint file order encodes atom identity and nearest-neighbor matching could choose the wrong same-species atom in symmetric, crowded, or highly rearranged structures.

b. Spectator alignment — For atoms that moved less than a threshold (~0.2 Å between the IS and the FS), reset the FS positions to exactly match those of the IS. This eliminates artificial drift in slab atoms, rigid frameworks, or other non-reactive atoms that should not move, which otherwise causes all NEB images to show unphysical collective motion.

Inspect the generated pathways for:

- Unnecessary rotations / translations.
- Unphysical spectator motion, i.e. ensure slab, framework, or non-reactive atoms do not collectively shift or rotate across images unless required for the reaction. 
- Wrong reaction coordinate, i.e. verify that the adsorbate moves in a direction consistent with the expected bond-breaking or bond-forming event.

`references/common/neb_interpolation.py` provides reference functions for interpolation and visualization. 

**A note on surface vs. molecular systems**: The guidance above — spectator alignment, slab/framework atoms — is framed for periodic surface systems, where the slab anchors a common reference frame (see `interpolate` in `references/common/neb_interpolation.py`). For gas-phase or homogeneous molecular systems there are no spectator atoms and no anchoring slab, and the independently relaxed endpoints can differ by an overall translation/rotation. For these systems see `interpolate_molecular` instead — it rigid-body aligns the endpoints to remove that overall motion rather than applying spectator alignment. The artifact to watch for is spurious whole-molecule rotation across the images rather than collective spectator drift.

Adapt these reference functions as required, but do not be constrained by what's implemented, and generate and use alternative code if needed. The key thing is to generate an interpolated NEB pathway that is chemically reasonable and free of the artifacts mentioned above. Visual analysis of the pathway is crucial for this, for all system types. 


## Step 2 — Create backend-specific input files

Once you have a good interpolated path, prepare the input files for the configured backend, indicated in the run prompt. The required files and directory layout differ by backend — read the relevant guide:

- `vasp` → `references/vasp/guide.md`
- `orca_ase` → `references/orca_ase/guide.md`
- `gaussian` / `xtb` → `references/molecular/guide.md`
- `vasp_ase` → first read `vasp-ase-references`, then `references/vasp_ase/guide.md`

Use endpoints relaxed on the surface being searched, with the same cell, atom correspondence, and physical constraints as the band. Final reported DFT barriers and connectivity require the target-DFT stationary structures and evidence. A transferred UMA path is a candidate initialization for that work, not a completed DFT path.


# Best Practices for running NEB calculations

1. It's recommended to phase NEB calculations in two phases. Start with a coarse NEB step to allow all images to relax toward the MEP using cheap settings quickly. Then run a CI-NEB at the tighter settings. See the relevant backend guide for the concrete coarse/refined setup.

2. In any phased calculations, while initial steps can be at looser settings to save computational cost, we must ensure that the final steps (and by extension the final energy barrier) are computed at the target settings matching the GO steps or as specified by the user. This includes key parameters like the ENCUT, KPOINTS, method, basis, dispersion, charge, multiplicity, solvent model, etc. This is to ensure that the final energy barrier is computed correctly w.r.t. the relaxed endpoints. If they differ, the IS, TS, and FS energies will sit on different potential energy surfaces, rendering the computed barrier meaningless.

## Selecting the best interpolation path

If the interpolation produces sub-optimal paths, swap atom indices in the IS or FS endpoint to correct the atom mapping. However, use this VERY sparingly. Excessive or unnecessary swapping of the atoms can change the reaction itself and invalidate any TSs found. Do this only if it is strictly required to generate a physically realistic interpolation pathway. Never use this to swap atoms of different element types! Almost all of the time swapping will only be required for hydrogen (H) atoms. This is done because in certain situations the initial and final geometry files might not be aligned correctly, i.e. atoms of the same type might be in a different order in the two endpoints. We should choose the path that involves the simplest interpolation path even if that leads to a swapping of the reacting atoms. 

To swap two atom indices in ASE and generate an alternative interpolation path, apply the swap to either the IS or FS endpoint — preferably just one, keeping the other unchanged:

```python
atoms.positions[[a, b]] = atoms.positions[[b, a]]
```

This snippet swaps the positions of atom `a` and atom `b` in the `atoms` object. Make sure `a` and `b` are the same element. After swapping, re-run the interpolation and visually inspect the resulting trajectory to verify the path is physically reasonable — free of unnecessary rotations, excessive spectator atom motion, and coordinate wrapping artifacts.

The examples below show how hydrogen mapping affects an interpolated path. The [dataset credits](../../THIRD_PARTY_NOTICES.md#oc20neb-structures-and-path-illustrations) identify the OC20NEB trajectories used in each example.

---

### Example 1: H Dissociation from $CH_2O$
**Directory:** `skills/neb-path-and-inputs-setup/references/common/interpolation_examples/H_dissociation_from_CH2O`

When dissociating a hydrogen atom from formaldehyde ($CH_2O$), the default atom mapping can lead to artificial molecular rotations or excessively long pathways.

| Trajectory File | Path Quality | Description / Artifact |
| :--- | :--- | :--- |
| `path_montage_correct.png` | **Correct** | **Optimal pathway.** Avoids molecular rotation and excessive distance migration. This is achieved by adjusting the H atom indices in the endpoint `POSCAR`/`CONTCAR` files so that the specific hydrogen that requires the shortest migration distance is selected for dissociation. |
| `path_montage_1.png` | Incorrect | **Unnecessary rotation.** Shows formaldehyde undergoing an artificial rotation before dissociation occurs. This incorrectly models a single-step dissociation as a multi-step process. |

---

### Example 2: H Transfer from $CH_2$ to NH group on a surface
**Directory:** `skills/neb-path-and-inputs-setup/references/common/interpolation_examples/H_transfer_from_CH2_to_NH`

During hydrogen transfer from a $CH_2$ group to an NH group on a surface, proper mapping of the transferring hydrogen is critical to avoid artificial atom-swapping.

| Trajectory File | Path Quality | Description / Artifact |
| :--- | :--- | :--- |
| `path_montage_correct.png` | **Correct** | **Optimal pathway.** The transferring hydrogen atom travels the shortest possible interpolation distance directly from its donor to its acceptor. |
| `path_montage_1.png` | Incorrect | **Unnecessary rotation.** Shows an artificial rotation which increases the interpolation distance between the donor and acceptor atoms. |

---

### Example 3: H Transfer from OH to $CH_2$ on Hydride Surface
**Directory:** `skills/neb-path-and-inputs-setup/references/common/interpolation_examples/H_transfer_from_OH_to_CH2_on_hydride`

This case involves transferring a hydrogen from an OH group to a $CH_2$ group on a hydride surface. No surface hydrogen atoms are active in the reaction.

| Trajectory File | Path Quality | Description / Artifact |
| :--- | :--- | :--- |
| `path_montage_correct.png` | **Correct** | **Optimal pathway.** Shows the shortest migration path for the transferred hydrogen atom. The $CH_2$ group remains stable and does not rotate during the transfer. This clean path is achieved by adjusting the H atom indices in the `POSCAR`/`CONTCAR` files to match the correct reactive hydrogen. |
| `path_montage_1.png` | Incorrect | **Unnecessary rotation.** The H-transfer is preceded by an artificial rotation of the $CH_2$ group. This could have been avoided by swapping the H indices in the `POSCAR`/`CONTCAR` files to use a different H index. |
| `path_montage_2.png` | Incorrect | **Unnecessary rotation.** Similar to trajectory 1, showing an unnecessary pre-rotation of the $CH_2$ group instead of a direct transfer. |
| `path_montage_3.png` | Incorrect | **Unphysical intermediate state.** Shows the formation of an unphysical, detached $H_2$-like system floating away from the carbon atom. |
| `path_montage_4.png` | Incorrect | **Unnecessary rotation.** Another variant involving unphysical rotation of the $CH_2$ group before transfer, caused by sub-optimal index mapping. |
