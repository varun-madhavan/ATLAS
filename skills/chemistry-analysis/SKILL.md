---
name: chemistry-analysis
description: This skill outlines the best-practices for analyzing input geometries for running transition state searches. This includes understanding the reaction chemistry, identifying adsorbate atoms, verifying endpoint compatibility, etc. to inform the subsequent stages of the TS search. Use this skill before starting a new TS search. 
metadata:
  short-description: Reaction chemistry analysis for TS search.
---

## Motivation / goal

The goal of this analysis is to examine the initial state (IS) and final state (FS) geometries to guide the TS search. This analysis informs every downstream decision in the TS search pipeline, including (but not limited to) the choice of parameters for each step, NEB setup, adsorbate handling, selecting which atoms to freeze during vibrational frequency analysis (VFA), etc., so it is recommended to run this skill before starting a new TS search.

---

## Input Geometries

Input geometries are provided in `workspace/inputs`. The input bundle may contain VASP `POSCAR`/`CONTCAR` files, XYZ files, trajectories, or other ASE-readable geometry files depending on the configured calculation backend and user-provided data. For VASP surface-catalysis runs, the inputs often look like `path/to/initial_POSCAR` and `path/to/final_POSCAR`. See the `vasp-references` skill for POSCAR/CONTCAR parsing details when applicable.

For molecular ORCA/ASE runs, the same analysis applies, but the files may be `initial.xyz`, `final.xyz`, SDF, or another ASE-readable format. 

---

## Suggested workflow

The goal is to answer questions that will help us guide the TS search. This includes (but is not limited to) understanding:

1. What is the catalytic system / chemistry of the reaction? 
  1a. Is it a surface / heterogeneous catalysis reaction or molecular / gas phase / homogeneous catalysis reaction?
  1b. What are the reaction products/reactants? What are their chemical formulas? 
  1c. If surface catalysis, what is the slab material, surface composition, etc.? Which atoms constitute the adsorbate in the initial and final states? Identify the 0-based Python/ASE atom indices of all adsorbate atoms -- this can be important for freezing non-adsorbate atoms during vibrational frequency analyses to verify a candidate TS.
  1d. If gas phase / molecular, which atoms define the reacting fragments and reaction coordinate? Identify the 0-based Python/ASE atom indices involved in bond breaking, bond formation, proton transfer, conformational change, or other reactive motion.

2. What reaction is taking place? Is it a single step elementary reaction, or does it likely proceed through multiple elementary steps? What are the specific elementary steps involved (e.g. dissociation, association, atom transfer, adsorption, desorption, diffusion, rotation, etc.)? 

Use this analysis to construct plausible low-barrier initializations, including concerted or multistep possibilities when warranted. Keep proposed intermediates and reaction coordinates distinguishable from calculation-supported findings. A basin encountered later need not belong to every useful route, and genuine necessary rearrangements should remain part of a supported mechanism.

3. Are the endpoints compatible for a TS search usually involving nudged elastic band (NEB) calculations?  
  3a. Do they represent chemically reasonable, stable configurations?
  3b. Do they have the same total atom count and the same per-species counts? Can we see consistent cell vectors and species ordering in the input files?

4. The success of the NEB calculation heavily depends on the quality of the initial path. There are a few different strategies available for interpolation. It's difficult to know a priori which strategy will yield the best results for a given system, so it's beneficial to generate and visually inspect several different candidate paths and identify the best option. See the `neb-path-and-inputs-setup` skill for more details on how to do this.
  4a. Based on the reaction chemistry and the chosen interpolation path, what is the most likely TS geometry. Is it a bond breaking or formation? Is it a rotation or other geometric rearrangement? Which atoms are involved in this step (0-indexed, consistent with the input files)? 

This is just a representative set of questions that might be important. You are not required to follow these steps mechanically—adapt the analysis to what the specific system requires. Ask and answer more questions when required based on your observations of the specific reaction chemistry, keeping in mind that the goal is to understand as much of the chemistry possible to guide the TS search. This should include both an analysis of the input files as well as a thorough visual inspection of the geometries themselves, because some key insights can be much more obvious from visual inspection. 

---

## Output

After completing your analysis, write a summary JSON to `workspace/state/chemistry_analysis.json`. This file is referenced throughout the rest of the run—by both later agent turns and the human operator. The JSON is a flexible record. Write what is useful for the specific system. A *suggested* structure can look like this:

```json
{
  "reaction_type": "atom transfer",
  "reactant_formula": "OH",
  "product_formula": "O + H",
  "adsorbate_indices": [48, 49],
  "reactive_atom_indices": [48, 49],
  "adsorbate_atom_symbols": ["O", "H"],
  "catalyst_composition": "Pt(111) surface slab, 4 layers, 48 atoms",
  "endpoints_compatible": true,
  "summary": "Dissociative transfer of H from OH to a neighboring Pt atop site. The O remains adsorbed at an fcc hollow site throughout. The TS is expected to involve elongation of the O–H bond to ~1.5 Å, with H moving toward the Pt bridge site.",
  "warnings": [<ambiguities, uncertain index assignments, suspicious geometries, or anything that downstream steps should be aware of; empty list if none>],
  ... <other fields as needed> 
}
```

Also include your reasoning in key observations in a journal entry to `workspace/state/agent_journal.jsonl`. 


## Reference / helper functions

We include some helper functions which you can *optionally* use as a reference to perform the analysis described in this skill if required. Use whichever are helpful, adapt them freely, or write completely different analysis code. The goal is to perform a thorough analysis that is useful for the subsequent steps of the TS search, not strictly constrain yourself to a specific workflow. 

`references/geometry_analysis.py` contains several composable ASE functions. Summarizing the important ones: 

1. `get_species_index_map`: Returns a mapping of each element to it's corresponding 0-based atom index as per the input geometries, useful for keeping track of specific atoms, e.g. adsorbate atoms or reactive atoms. 

2. `find_mobile_atoms`: A very useful function to identify adsorbate candidates by displacement, returning indices of atoms that moved more than `threshold` Å between IS and FS using MIC-aware distances. This should be cross-checked against the species block structure: sometimes slab atoms shift slightly and should be excluded despite exceeding the threshold, and sometimes adsorbate atoms that are surface-bound throughout may fall below the threshold. Include all atoms participating in the reacting species.

3. `get_displacement_per_atom`: Returns per-atom MIC displacement magnitudes. 

4. `check_endpoint_compatibility`: Helper function to validate IS/FS for NEB. Checks are performed as appropriate, e.g. atom counts, chemical formulae etc., but you need not limit your analysis to this and should also perform additional checks as required.

5. `min_pairwise_distance`: Helper function to detect atom overlaps.

6. `get_nearest_neighbours`: Helper function to get local bonding environment.

7. `save_geometry_view`: Generates a 3-panel PNG showing the system geometry from XY/XZ/YZ views for properly understanding the reaction taking place. 

8. `save_is_fs_comparison`: Generates a side-by-side comparison of IS and FS geometries with optional adsorbate highlights. Visualizing the generated images can be helpful to answer some of the questions we care about, so use `save_is_fs_comparison` and `save_geometry_view` to generate and inspect images as needed. Save the generated images to `workspace/analysis_output/chemistry_analysis/` for future reference. Remember that these are 2D projections of a 3D periodic structure—atoms that overlap in one projection may be at different heights in the third dimension.

---

### General guidelines

- Always use 0-indexing to identify atom indices, consistent with the input files and the default ASE behavior.
- Do not guess. If the chemistry cannot be confidently inferred from the geometries, say so in `warnings` rather than fabricating an answer.
- Remember that all generated images are 2D projections of a 3D periodic structure. You must interpret them accordingly. For example, atoms that overlap in one projection may be at different heights in the third dimension.
- If the endpoints are not compatible, do not proceed with any further steps and return an `escalate` action with a clear description of the incompatibility and a `recommended_option` for how to resolve it (e.g. corrected or re-supplied endpoint geometries). The operator can fix the inputs, so this is a scientific/input issue for human judgment, not a `fatal_error` (which is reserved for unrecoverable infrastructure or workflow failures). Escalating prevents unnecessary calculations and wastage of CPU resources, and allows the operator to intervene ASAP. 
- Adsorbate or reactive-atom index assignment errors propagate silently into VFA and cause incorrect results. Use `save_is_fs_comparison` with `highlight_indices=adsorbate_indices` or `highlight_indices=reactive_atom_indices` to verify the assignment visually before writing the output JSON.
- For VASP geometries, always write POSCAR files in Direct coordinates: Pass `direct=True` to `ase.io.write`. VASP's CONTCAR is always written in Direct (fractional) coordinates; consistent output prevents conversion artifacts and allows clean diffs when a CONTCAR is reused as a POSCAR input.
- Do not assume Cartesian: Always check the coordinate system declared in the file before reading.
- Do not hardcode line indices: Parse dynamically to handle the optional Selective Dynamics line.
- Always use MIC for distances: Never compute simple Euclidean differences on periodic systems.
- Preserve atom mapping for reactive species: For H-transfer or bond-breaking steps, same-species atoms have distinct mechanistic roles. Do not blindly sort or remap reactive atoms without recording the mapping decision.
- For VASP, validate species blocks before POTCAR generation: POTCAR concatenation order must match the species order in the POSCAR.
