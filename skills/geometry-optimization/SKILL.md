---
name: geometry-optimization
description: This skill outlines the steps and best practices for planning, preparing inputs, analyzing outputs, and debugging Geometry Optimization (GO) calculations. Use this skill whenever you need to run or analyze GO calculations. 
metadata:
  short-description: Input setup and analysis for geometry optimization.
---

This skill outlines the steps and best practices for planning, preparing inputs, analyzing outputs, and debugging Geometry Optimization (GO) calculations. Use this skill whenever you need to run or analyze GO calculations, e.g. initial and final endpoint relaxations, stable intermediate relaxation checks, etc. 

In typical transition state search workflows, GO calculations are used to relax the initial state (IS) and final state (FS) before the NEB calculation. It's usually a good practice to run GO on both endpoints so we make sure they are stable minima and we know their positions on the potential energy surfaces to guide future barrier calculations. The converged geometry from each GO serves as a good starting point for your future TS search calculations. 

## Backend-specific details

Choose the guide for the backend selected for this job from the available run catalog. Input file formats, output files, convergence markers, and the specific debugging interventions all differ by backend. Based on the configured backend, read the relevant guides:

- `vasp` → `references/vasp/guide.md`
- `orca_ase` → `references/orca_ase/guide.md`
- `gaussian` / `xtb` → `references/molecular/guide.md`
- `vasp_ase` → first read `vasp-ase-references`, then `references/vasp_ase/guide.md`

The rest of this skill is backend-agnostic strategy that applies regardless of which guide you read.

## Setting up GO calculations

Prepare the input files for the configured backend as described in its corresponding guide. The geometry you optimize should be the structure you intend to relax toward its nearest local minimum.

## Analyzing the outputs of GO calculations

- A GO step is converged when the maximum force on any atom / ion is below the target force threshold and the electronic energy is self-consistent at the final ionic step. The exact convergence markers, output files, and the converged-geometry file are backend-specific.

- Analyze the converged geometry visually and compare it to the intended endpoint chemistry. A different local minimum or adsorption arrangement need not invalidate the endpoint when the task accepts chemical equivalence; record the actual structure, energy, and rationale. If relaxation changes the intended chemistry, diagnose the structure, constraints, and calculator before choosing another initialization or seeking operator input. In a hybrid task, an UMA relaxation describes the surrogate surface; determine accepted endpoints at the requested final theory. Escalate when the remaining ambiguity genuinely needs an operator decision.

## Debugging failed GO steps

Start with `job-strategy-restart-policy` for general debugging guidelines (e.g. handling infrastructure failures), then consider the following GO-specific strategies. Backend-specific interventions (optimizer/step-size and SCF controls) are in the relevant guide.

1. Forces not converging: 
  - If the maximum forces are large and not trending downward, reducing the ionic step size (e.g. the POTIM in VASP calculations) can help the optimizer converge more stably towards the minima. However, do not apply this intervention more than once. If lowering the step size doesn't help once, then move on to other strategies instead of trying the same thing again and again unless you have a strong reason to believe that it might help. 
	- Another approach can be to try a two-phase strategy — first run a cheap GO with loose settings to bring the geometry close to its local minimum (e.g. lower plane-wave cutoff / looser thresholds, or a cheaper method/basis), then, once that converges, switch to the final GO at the target settings. Use the final converged geometry for subsequent steps.

2. It can be beneficial to continue a GO from where it stopped (e.g., after a walltime timeout), since we do not have to start the optimization from scratch. Follow the guidelines in `job-strategy-restart-policy` for restarting. However, be aware that in some cases we might want to start afresh if the geometry reaches an unphysical state — visually inspect the initial and converged geometry to make this decision intelligently.
