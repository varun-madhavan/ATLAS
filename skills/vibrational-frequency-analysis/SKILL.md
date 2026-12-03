---
name: vibrational-frequency-analysis
description: This skill outlines the steps required to correctly plan, prepare inputs for, analyze outputs of, and debug Vibrational Frequency Analysis (VFA) calculations. Use this skill whenever you're running a VFA calculation to confirm that a candidate transition state is a true first-order saddle point.
metadata:
  short-description: Vibrational Frequency Analysis setup, analysis, and debugging.
---

Vibrational Frequency Analysis (VFA) calculations are used to confirm that a candidate transition state is a true first-order saddle point. This is done by computing the vibrational modes of the candidate TS geometry. A true first-order saddle point has exactly one imaginary vibrational mode that aligns with the reaction coordinate. VFA establishes saddle order; it does not establish which minima the saddle connects. This skill outlines the major steps and best practices for setting up, analysing, and debugging VFA calculations.

An explicit task requirement for IRC takes precedence over the default permission to reuse converged NEB connectivity evidence below.

## Backend-specific details

Choose the guide for the backend selected for this job from the available run catalog. Input file formats, output files, the way frequencies are computed, and the specific debugging interventions all differ by backend. Based on the configured backend, read the relevant guide:

- `vasp` → `references/vasp/guide.md`
- `orca_ase` → `references/orca_ase/guide.md`
- `gaussian` → `references/gaussian/guide.md`
- `vasp_ase` → first read `vasp-ase-references`, then `references/vasp_ase/guide.md`

The rest of this skill is backend-agnostic strategy that applies regardless of which guide you read.

## Hessian construction: use the library, never your own loop

For the ASE-based backends (`vasp_ase`, `orca_ase`), use the library Hessian
implementation, such as `ase.vibrations.Vibrations` in the backend template.
A Sella optimizer's approximate Hessian can help diagnose the followed mode;
it does not replace the task's final-theory VFA. Use the library displacement loop, which samples each
active atom along all three Cartesian axes and caches displacements for restart.
Displacing each atom along only one axis leaves empty Hessian columns and can
produce spurious zero modes. For native VASP, `IBRION=5/6` is the equivalent
rule.

Before interpreting any spectrum, run the structural checks in
`references/common/vfa_spectrum_checks.py` (`check_spectrum`) and record the
report in `vfa_summary.json`. For the ASE backends this helper must be copied
into the attempt directory alongside the calculator factory; the attempt
directory is the driver's only import path. A failed check is a tooling failure: fix the
driver or active set before interpreting saddle order. Compare imaginary-mode
magnitude with the event and active set using `assess_magnitude` as a
diagnostic. Unexpectedly soft modes warrant checking the displacement vector,
participating atoms, numerical stability, and Hessian construction; frequency
magnitude alone neither proves a tooling failure nor invalidates a chemical
saddle.

## Setting up VFA calculations

Prepare the input files for the configured backend as described in its corresponding guide. The candidate TS geometry is typically the converged geometry from an NEB / CI-NEB or dimer calculation (or whatever method generated the candidate TS guess). The level of theory (ENCUT and KPOINTS for VASP; method, basis, dispersion, solvent, charge, multiplicity for ORCA/ASE) must exactly match the GO and final TS search steps.

**Which atoms to displace.** This choice is central to the calculation and determines how to read the spectrum below. For surface systems (typically VASP), displace the adsorbate plus every surface atom that directly participates in the reaction coordinate; read `adsorbate_indices` / `reactive_atom_indices` and any identified reactive-surface indices from `workspace/state/chemistry_analysis.json`. Freeze the remaining slab. This is the "frozen-slab surface VFA" assumed by the cutoff guidance below; including the whole slab pulls in hundreds of low-frequency lattice modes that obscure the reaction mode, while excluding a participating surface atom removes a real part of the coordinate. Verify the Selective-Dynamics flags explicitly rather than assuming they survived the upstream NEB or dimer geometry. If native IRC is required downstream, reuse this active set for it. For molecular systems (typically ORCA/ASE) there is no slab; compute the full Hessian over all atoms (or use ORCA native `! Freq`), and expect the 6 (5 if linear) near-zero trans/rot modes.

## Analyzing the outputs of VFA calculations

- Inspect the structured frequency output written for the backend (see the relevant guide), then interpret the spectrum as below.

- Small-magnitude imaginary modes are usually translational/rotational or numerical noise rather than true saddle-point modes, and should be discarded. The cutoff separating noise from a real mode is **not universal**: ~10 meV (~80 cm⁻¹) is a reasonable default for VASP frozen-slab surface VFA, where the slab is fixed and only adsorbate atoms are displaced, so translational/rotational contamination never enters the spectrum. For molecular ORCA/ASE full-Hessian runs, set the cutoff above the actual numerical noise floor for that system and method: expect the 6 (5 if linear) trans/rot modes near zero, and if a supposed "noise" mode approaches the cutoff — or a genuine soft mode sits near it — review the cutoff and geometry rather than applying a fixed number blindly. ORCA native `! Freq` avoids the ambiguity by projecting trans/rot out.

- The candidate TS is a true first-order saddle point if there is exactly one significant imaginary mode above the chosen cutoff, and its displacement vector aligns with the expected reaction coordinate (the bond-breaking/forming motion).
- If there are zero significant imaginary modes, the candidate is a local minimum, not a saddle point.
- If there is more than one significant imaginary mode, the candidate is a higher-order saddle point.

## Debugging failed or inconclusive VFA steps

Here are some common failure cases and the recommended steps to resolve them. Note that this is not intended to be an exhaustive list, use your judgement as required with these suggestions as general guidance. Backend-specific convergence interventions are in the relevant guide.

1. No significant imaginary modes
  - rerunning NEB on a cropped path around the highest-energy image can help find a sharper saddle point closer to the true TS.
  - if it wasn't tried before, a dimer calculation may also sometimes help to find a saddle point. 
  - another option to try can be to tighten the VFA convergence criteria, or to tighten the convergence settings in the NEB or dimer calculation that generated the candidate TS.

2. Multiple imaginary modes
  - first inspect the tooling: resolve demonstrated Hessian defects identified by `check_spectrum`. Investigate an unexpected frequency magnitude using the mode and active set rather than applying a fixed event-frequency acceptance gate.
  - only then consider chemistry: these may be indicative of higher-order saddle points or the presence of multiple reaction pathways on the PES near the converged saddle point. Inspect the geometry to try and understand if the candidate TS geometry is chemically likely to be a transition state.
  - tightening the convergence criteria can sometimes be useful in these cases as well. 
  - if a local refinement (dimer, Sella) converged in a handful of steps from an NEB peak whose own physical force was already below target, and the VFA then disagrees with the NEB, suspect the VFA before the saddle. Cross-check with a second, independent VFA setup (different displacement, or the other library route) before splitting along a mode.
  
However, be careful to not get stuck in a loop of repeatedly tightening convergence settings and rerunning the same calculation again and again.

## Confirming the TS search

For the search to be confirmed, the following conditions must be met:

1. The local method that produced each reported saddle converges to the target force threshold at the target theory. A converged dimer satisfies this condition without requiring the preceding NEB to converge.
2. VFA finds exactly one significant imaginary mode, aligned with the reaction coordinate, for every reported saddle. The cutoff for "significant" must suit the backend and system (e.g. ~10 meV / ~80 cm⁻¹ for VASP surface VFA; a system-specific noise floor for molecular ORCA/ASE, or rely on ORCA native `! Freq` which projects out trans/rot).
3. Follow the `transition-state-connectivity` skill. Reuse a force-converged,
physically continuous NEB with relaxed endpoints when it contains this same
saddle; do not run IRC merely to recheck those endpoints. Otherwise, use
bidirectional native IRC to identify the two adjacent minima. All verified
elementary steps must form a complete IS-to-FS chain.

If all of these succeed, read `report-final-success`, then return
`final_success` with all relevant TS geometries, barriers, mode descriptions,
connectivity results, and supporting artifacts in its recommended extensible
format. If connectivity is missing, prepare the clear next calculation while
compute is available; do not return success or escalate merely because the
preceding NEB was unconverged. Do not submit IRC when the accepted saddle
already has valid converged-band evidence.

## General guidelines

- Do not apply convergence tightening interventions several times unless you have a clear scientific justification. Escalate only after most reasonable / defensible targeted remedies fail or a genuine operator choice remains where there is no clear recommended option, or the search is over 120% of the budget.
