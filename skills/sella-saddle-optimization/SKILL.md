---
name: sella-saddle-optimization
description: Skill outlining when and how to run Sella for TS refinement, including how to prepare the required inputs and entrypoints, how to interpret the outputs, how to debug failures, etc. 
---

## How the Sella and BA-Sella algorithms work

Sella is a local, single-ended first-order saddle optimizer. It works by building an iterative approximation of the local curvature of the PES. For an `order=1` search, restricted-step partitioned rational-function optimization (RS-PRFO) constructs a trust-limited step that goes uphill along the current lowest-curvature mode and downhill in the orthogonal space. The supplied `MODECAR` seeds that mode search; it is not a constraint that permanently locks the optimizer to the initial vector. As the geometry and approximate Hessian change, the followed mode can rotate toward a different local event.

BA-Sella is a variant of Sella that keeps the same Sella/RS-PRFO geometry step but adds reviewed chemical information before the step. It constructs a collective direction from the bonds expected to form or break and compares that direction with Sella's current lowest mode. When their absolute overlap is too small, BA-Sella lowers the approximate Hessian curvature along the bond direction with bounded rank-one updates until the mode is sufficiently aligned. It does not alter VASP energies or forces, constrain bond lengths, or prove that the final candidate connects the requested endpoints.

Refer to skills/sella-saddle-optimization/references/how-sella-works.md for more details on the Sella algorithm. Since these are relatively newer algorithms, please use the references and documentation in this skill rather than relying on your memory.


## When to use Sella vs Dimer

Dimer, Sella, and BA-Sella are local, single-ended first-order saddle optimizers. None repairs a poor initial geometry, constructs a pathway between endpoints, or proves endpoint connectivity. Before choosing among them, require a plausible near-saddle seed and a physically meaningful initial mode. If the seed is too far from the saddle, the climbing-image forces remain large, or the endpoint difference contains multiple elementary events, revisit the path, seed, and reaction coordinate. Judge whether another initialization or a justified multistep route is useful; do not split merely because a local search finds an unintended saddle. Here is some general guidance on choosing between them:

- If a physically continuous CI-NEB at the task's final theory converges and its climbing image is a credible saddle candidate, local refinement may be unnecessary. Obtain VFA and use `transition-state-connectivity` to assess whether that same band establishes the accepted saddle's adjacent minima. A surrogate band or a different saddle reached during refinement does not supply final-theory connectivity.
- For VASP, if it turns out that a local optimization step is needed, prefer VTST dimer as the provisional default for refining a credible CI-NEB climbing image with a reliable neighbor-derived `MODECAR`.
- For ASE calculators (`vasp_ase`, `orca_ase`, and the molecular drivers), Sella or BA-Sella is a useful local-refinement choice. Read the selected calculator's references and the ASE method templates; the native-VASP container and `MODECAR` instructions below do not apply to those drivers.
- Choose Sella when the seed and mode are credible and there is a documented reason to use its Hessian-based optimizer—for example, dimer continues to show excessive rotation-cap hits, oscillatory mode following, or poor translation progress after the seed and `MODECAR` have been rechecked. However, a failed dimer attempt is not required when there is scientific evidence that Sella or BA-Sella would be a better fit for the problem.
- Choose BA-Sella when one unambiguous elementary bond rearrangement defines the intended mode and there is credible risk of dimer or Sella following an unrelated soft mode. 
- Do not switch methods merely because of scheduler, VASP, storage, timeout, or container failures. Those failures do not provide scientific evidence that another optimizer is more appropriate.
- Regardless of the algorithm used, require vibrational characterization and NEB or bidirectional native IRC connectivity for the exact accepted candidate.


## When to use Sella vs BA-Sella

Choose Sella over BA-Sella when the initial mode is a credible representation of the intended transition coordinate, or when the event is collective and cannot be faithfully described by specific bond-forming and bond-breaking motions. Choose BA-Sella when the intended elementary step is dominated by unambiguous bond changes and the chemically relevant bond direction may otherwise lose competition with unrelated low-curvature modes. BA-Sella is particularly appropriate after regular Sella drifts toward adsorbate translation, slab motion, desorption, or another unintended event. Refer to skills/sella-saddle-optimization/references/how-to-choose-sella-vs-ba-sella.md for more details. Both require a plausible near-saddle seed, and both can converge to the wrong stationary point, so you must always validate the final candidate geometry and connectivity when using a local optimization method. 


## ASE calculators

For molecular `gaussian` or `xtb` jobs, read [the molecular guide](references/molecular/guide.md). It uses ordinary ASE Sella with a host-configured calculator; the VASP container, `MODECAR` and BA-Sella templates below are specific to the surface implementation. The task determines the final theory and connectivity evidence.

For `vasp_ase`, read `vasp-ase-references` and the ASE Sella/IRC template in `transition-state-connectivity/references/vasp_ase`. Preserve the evaluation ledger and selected model/task for MLIP jobs. UMA saddle convergence or curvature does not replace the task's final DFT refinement, VFA, and connectivity.

## How to run Sella calculations

Author a Python entrypoint using the selected backend's calculator references. For native `vasp`, the VASP Python-entrypoint and BA-Sella templates are described in `references/how-to-run-sella-calculations.md`. ASE backends use their own driver and calculator factory; adapt the corresponding templates to the method and scientific evidence.


## How to interpret completed Sella calculations

Refer to skills/sella-saddle-optimization/references/how-to-interpret-completed-sella-calculations.md for details.
