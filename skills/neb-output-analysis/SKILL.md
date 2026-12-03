---
name: neb-output-analysis
description: Analyze outputs of a completed or stalled NEB run—extract energies, forces, and convergence state, assess the energy profile and path geometry, identify the TS candidate, and decide the next step.
metadata:
  short-description: NEB output analysis
---

# NEB Output Analysis

Use this skill after an NEB job reaches a terminal state (e.g., completed, walltime-limited, or failed). This skill covers the analysis of both unrelaxed (interpolated) and relaxed NEB chains—the checks are the same, but their significance differs: an unrelaxed path is a pre-submission sanity check, whereas a relaxed chain provides evidence for a scientific decision.

If this analysis reveals a convergence failure, stalled forces, or an anomalous energy profile, use the **`neb-debugging` skill** to decide how to respond before taking any further action.

## Standard Output Layout

Assumes the standard ATLAS NEB attempt directory:

```
workspace/simulations/<run_label>/attempt_N/
```

For VASP NEB, the directory usually contains:

```
    INCAR
    00/OUTCAR    ← IS endpoint
    01/OUTCAR
    ...
    NN/OUTCAR    ← FS endpoint
```

For ASE NEB (`vasp_ase` or `orca_ase`), inspect the agent-authored driver and its structured outputs, for example:

```
    run_calculation.py
    neb_summary.json
    neb_energies.csv
    neb_path.xyz
    neb.traj
    neb.log
    image_*/        ← optional ORCA per-image logs and scratch outputs
```

For Gaussian/xTB ASE NEB, inspect the driver, `neb.traj`, `neb.log`,
`band.xyz`, `neb_energies_eV.txt` and image-specific calculator logs (or the
actual names chosen by the driver). Use the same convergence/profile checks
below. Apply element- and bond-appropriate collision checks: the 1.5 Angstrom
surface heuristic below does not make ordinary short molecular covalent bonds
collisions. An apparent profile minimum needs geometry and convergence analysis
before treating it as a distinct intermediate. Follow explicit task validation
requirements when deciding what connectivity evidence to obtain.

## Analysis Steps

Use targeted parsing rather than reading large output files into memory. For VASP, prefer `grep` for specific markers or the composable functions in `references/vasp/neb_analysis.py`. For ORCA/ASE, first inspect the driver-written structured outputs such as `neb_summary.json` and `neb_energies.csv`; use ORCA logs only when the structured outputs are missing, incomplete, or inconsistent. Use `plot_neb_profile()` from `references/vasp/neb_analysis.py` or your own plotting code to generate the energy and force profile plots.

### 1. Per-Image Energies

Extract per-image final energies. For VASP, use the final `energy(sigma->0)` from each image's OUTCAR file. For ORCA/ASE, use the energies reported by the driver summary or energy CSV. Compute energies relative to image 00 (where the IS is set to 0 eV). Identify the highest-energy interior image as a TS candidate, then use the chemical-fidelity analysis below to confirm that it lies in the intended transition region.

Key questions:
- Is there a single clear maximum? (Expected for a simple elementary reaction.)
- Is the profile monotonically increasing or decreasing? (This indicates a possible barrierless reaction—see `neb-debugging`.)
- Is there a profile dip between IS and FS? Inspect its geometry, convergence, and energy references before interpreting it as a distinct basin. Even a stable basin needs a judgment about its relevance to a useful route; see `neb-debugging`.
- Is the TS image the climbing image (highest energy)? For a CI-NEB calculation, this should be true.

### 2. Per-Image Max Forces

Extract the maximum ionic force from each image. For VASP, use each image's OUTCAR file. For ORCA/ASE, use the driver summary, trajectory, or explicit force table written by the driver. Check this value against the force threshold used for that run.

Key questions:
- Did the method's canonical optimizer criterion report convergence? Separately,
  which images still have physical forces above the target? For ASE `DyNEB`,
  do not turn the latter observation into a second convergence result.
- Are the forces trending down across the run, or have they stalled? (Use `get_force_history()` for the intra-run trend; compare across restart attempts for the inter-run trend.)
- Are any images showing forces > ~3.0 eV/Å after many ionic steps? (This indicates an exploding image with an unphysical geometry; do not restart from the current geometries.)
- Did the job complete normally or was it killed by the scheduler? For VASP, `check_job_completed()` distinguishes a walltime limit from normal NSW exhaustion. For ORCA/ASE, inspect the driver summary, Python traceback, ORCA logs, and scheduler logs.

### 3. Energy Profile Shape

A simple elementary segment often has one smooth maximum. Numerical convergence and mechanistic simplicity are separate questions: a converged band can contain several features, and a dip alone does not establish failure or a necessary intermediate. Interpret maxima and minima alongside the structures and force history. A monotonic profile warrants checking the endpoints and possible barrierless motion.

Check for discontinuities or sudden jumps between adjacent images. For a multi-feature band, assess whether another initialization could avoid incidental motion or whether the chemistry supports a multistep route. Every saddle accepted into a reported route still needs its own validation; one climbing image does not certify all apparent maxima.

Discontinuities or energy spikes at specific images often indicate a geometry problem at that image. For VASP, inspect its `POSCAR` and `CONTCAR` files directly. For ORCA/ASE, inspect the corresponding frame in `neb_path.xyz`/`neb.traj` and the per-image ORCA output.

### 4. Path Geometry

Even after relaxation, verify that the path makes physical sense:

- **Atom-atom distances**: Check for any atom pairs closer than ~1.5 Å (use `get_all_distances(mic=True)` for periodic systems, and inspect each `CONTCAR`, `neb_path.xyz` frame, or trajectory frame as appropriate). Any atomic collision indicates an unphysical image geometry.
- **Image continuity**: Compare adjacent image geometries. Atoms should move smoothly and continuously along the path. Sudden large displacements between adjacent images suggest a geometric discontinuity or an image swap.
- **Adsorbate or reactive-fragment motion**: Verify that the adsorbate or reactive fragment moves consistently with the expected reaction coordinate identified in `chemistry_analysis.json`. Unexpected geometry changes may indicate that the NEB calculation followed a different reaction pathway.
- **Spectator atoms**: Slab atoms, rigid framework atoms, or other non-reactive atoms should be approximately stationary across images unless the chemistry requires them to move. Large spectator displacements suggest that spectator alignment was insufficient during path generation.

Use `save_pathway_montage()` and `save_atoms_preview_png()` from `skills/neb-path-and-inputs-setup/references/common/neb_interpolation.py` to generate image montages and overlay comparison plots for adjacent images if continuity is in question. These helpers operate on ASE-readable geometries, so they can be adapted for both VASP and ORCA/ASE outputs.

### 5. Check Job Completion Status

Distinguish between:
- **Converged**: The method's optimizer reports convergence and the job completed normally; proceed to chemical-fidelity analysis. For ASE `DyNEB`, do not override `converged=true` solely because the raw whole-band residual remains above target.
- **Saddle region force-converged, band not**: The optimizer did not converge, but the interior highest-energy image's own physical force is below target and `band_fidelity.py` passes the transition-region single-step and energy criteria. Common with ASE `DyNEB` and energy-weighted springs. Treat the peak as a saddle candidate (local refinement, VFA) rather than restarting the band; see `neb-debugging` §2.0. Extra lower-energy extrema outside the transition region do not change this decision.
- **NSW exhausted but converging**: The job completed, but the forces are above the threshold; because the forces were decreasing, restart with more steps.
- **Walltime limit or oscillation abort**: The job did not complete normally; assess the forces and geometry before deciding on a restart.
- **SCF non-convergence**: Electronic convergence failed within the ionic steps; check `detect_scf_non_convergence()`.

### 6. Chemical Fidelity and Failure Class

Run `references/common/band_fidelity.py` on the final band (any ASE-readable
multi-frame file; pass the slab indices and, if known, the mobile indices and
whether the optimizer reported convergence). It partitions the images by the
adsorbate bond graph and reports:

- `single_step_criterion`: the graph changes once, inside one concave-down
  segment with no minimum in it;
- `energy_criterion`: the global maximum is that chemical transition state,
  not a diffusion or conformational barrier elsewhere on the band;
- `failure_class`: `passes`, `false_success` (converged but fails a
  criterion), `stalled_near_saddle`, `path_defect`, `multistep`,
  `failed_energy_criterion`, `barrierless`, `unphysical`, or
  `not_converged_unclassified`;
- `warnings`: coarse resolution, close contacts, bond graph reverting.

These labels are diagnostics from an elementary-step benchmark. Inspect the
identified structures, transition region, forces, and task requirements before
adopting its classification. Multiple features do not automatically require
splitting or invalidate a multistep route. A stable intermediate can still lie
on an avoidable detour. An unconverged band's credible peak can seed further
validation, but the label alone does not validate a saddle.

If a conformational or diffusion event is the highest barrier on a credible
route, retain and assess that event rather than discarding it to make the main
chemical TS the global maximum. Report both the complete-path barrier and the
main bond-changing step with consistent energy references. Cropping can improve
a search initialization; it does not remove a physical bottleneck from the
reported route.

## Output

Write a summary JSON to the NEB attempt directory:
`workspace/simulations/<run_label>/attempt_N/neb_analysis.json`

This is a flexible record—include what is informative for the specific run. A suggested structure:

```json
{
  "ts_image_index": 4,
  "forward_barrier_eV": 0.83,
  "reverse_barrier_eV": 0.31,
  "optimizer_converged": true,
  "max_force_per_image": [0.02, 0.04, 0.05, 0.04, 0.03, 0.04, 0.02, 0.01],
  "energies_relative_to_is_eV": [0.0, 0.21, 0.51, 0.76, 0.83, 0.62, 0.41, 0.52],
  "intermediate_minimum_detected": false,
  "intermediate_minimum_image_index": null,
  "path_geometry_looks_physical": true,
  "adsorbate_motion_consistent": true,
  "peak_image_physical_fmax_eV_A": 0.03,
  "saddle_region_converged": true,
  "fidelity": {"single_step_criterion": true, "energy_criterion": true},
  "failure_class": "passes",
  "recommended_next_step": "proceed_to_vfa_then_record_neb_connectivity",
  "warnings": []
}
```

`fidelity` and `failure_class` are the `band_fidelity.py` outputs from step 6;
for ASE `DyNEB`, copy `optimizer_converged` from the final climbing stage's
`converged` result. Do not derive a competing `force_target_reached` or
`all_images_converged` boolean from `neb.get_residual()` or the per-image
physical forces; retain those values as numeric diagnostics.
`saddle_region_force_converged` (and the template's backward-compatible
`saddle_region_converged` alias) is true when the highest-energy image is
interior and its physical force is below the climb target, regardless of the
whole-band residual or lower-energy extrema elsewhere. It is only a force
diagnostic: inspect the transition region and validate the selected candidate
before accepting it. The task determines the applicable fidelity criteria.

`adsorbate_motion_consistent`: a boolean indicating whether the adsorbate moved along the expected reaction coordinate from `workspace/state/chemistry_analysis.json`. Set to `false` (with a `warnings` entry) if the adsorbate followed an unexpected pathway.

`recommended_next_step` suggested values: `"proceed_to_ci_neb"`,
`"proceed_to_vfa_then_record_neb_connectivity"`, `"debug_neb"`,
`"escalate"`, `"barrierless"`.

Also write a journal entry to `workspace/state/agent_journal.jsonl` recording the analysis reasoning and evidence.

## Deciding the Next Step

| Condition | Action |
|---|---|
| Phase 1 converged, profile looks good | Set up phase 2 CI-NEB using `neb-path-and-inputs-setup` restart procedure |
| Phase 2 converged, single clean maximum | Proceed to VFA on the TS image geometry. If VFA confirms that same saddle, record this band and its relaxed endpoints as connectivity evidence; do not run IRC merely to recheck them |
| Dip or multiple maxima, with or without force convergence | Use `neb-debugging` to diagnose the features and assess route relevance before choosing another initialization, refinement, or justified segment searches |
| Forces not converged, stalled or exploding; walltime; ambiguous monotonic profile | Consult `neb-debugging` |

**When in doubt about how to respond to any failure, always consult `neb-debugging` before acting.** Do not apply multiple interventions simultaneously without a clear rationale for each.

For a task requiring final DFT evidence, an UMA-converged band provides candidate structures and surrogate connectivity. It does not supply the DFT saddle validation or connectivity described in the table above; use `transition-state-connectivity` at the requested final theory.

## Reference Helpers

For VASP, `references/vasp/neb_analysis.py` provides composable functions for NEB output analysis — single-image `OUTCAR` parsing, per-image batch parsing, diagnostics, and plotting; see the file's module docstring and per-function docstrings for the specifics. Use whichever are helpful, adapt freely, or write your own.

For ORCA/ASE, read the driver-written structured outputs (`neb_summary.json`, `neb_energies.csv`, `neb_path.xyz`/`neb.traj`) — `skills/orca-ase-references/references/orca_output_parsing.py` has lightweight helpers for that, and the geometry helpers referenced above operate on ASE-readable frames.
