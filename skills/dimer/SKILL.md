---
name: dimer
description: Use this skill to plan, run, analyze, and debug dimer calculations for transition-state search, typically seeded from a CI-NEB climbing image.
metadata:
  short-description: Dimer calculation for TS search.
---

Use this skill to set up a dimer calculation (typically seeded from a CI-NEB climbing image), analyze whether it has converged to a true first-order saddle, and diagnose failures. Unlike NEB, dimer is a local, single-ended method with no pathway information; it relies entirely on the quality of the starting geometry and mode direction.

## Backend-specific details

Choose the guide for the backend selected for this job from the available run catalog. The dimer input files and their formats differ by backend — read the relevant guide for setup:

- `vasp` → `references/vasp/guide.md`
- `orca_ase` → `references/orca_ase/guide.md`
- `gaussian` / `xtb` → `references/molecular/guide.md`
- `vasp_ase` → first read `vasp-ase-references`, then `references/vasp_ase/guide.md`

For native VASP use the VTST `ICHAIN=2` file-based setup; for either ASE
backend use an agent-authored ASE driver (see the guides for concrete details).
The setup principles, analysis, and debugging that follow are backend-agnostic.

**Which local optimizer to reach for.** VTST dimer is the default local
refinement on native VASP. On the ASE backends (`vasp_ase`, `orca_ase`) the
default is Sella or BA-Sella (`sella-saddle-optimization`): the Hessian-based
RS-PRFO step is better behaved than the ASE dimer wrapper on MLIP surfaces
with many soft modes, BA-Sella can be told which bonds define the event, and
the same package provides the IRC needed afterwards. Use the ASE dimer there
only with a documented reason (for example, a Sella run that keeps drifting
even with bond guidance, or a deliberate cross-check).

A local optimizer that converges in zero to a few steps from an NEB peak whose
physical force was already below target has not "done nothing suspicious"; it
has confirmed the NEB peak. Proceed to VFA. If the VFA then disagrees with the
NEB, check the VFA's structural report before doubting the saddle.

## Setting up a dimer calculation

Prepare the backend-specific input files as described in the relevant guide above, following these backend-agnostic principles:

- **Starting geometry.** Seed the dimer from the CI-NEB climbing image. Its maximum force should be below roughly 0.3 eV/Å before handoff; if it is substantially above this, the climbing image is not reliably in the saddle region and the dimer may walk to an unrelated critical point. If no prior NEB exists, any geometry believed to be near the saddle may be used, but results are far less reliable without a good starting point.
- **Initial mode direction.** This is the direction along which the dimer searches for negative curvature, and a good initial mode matters more than any parameter tuning. The most reliable source is the normalized displacement between the climbing image's two neighboring images in the final NEB ionic step: `mode = (R_{N+1} - R_{N-1}) / |R_{N+1} - R_{N-1}|`. If that direction is noisy (e.g. a poorly converged NEB), the displacement of the climbing image between its last two ionic steps is a reasonable alternative. A random initial mode substantially increases the risk of locking onto the wrong mode, especially on transition-metal surfaces with many low-frequency modes.


## Analyzing outputs

For VTST, refer to `references/vasp/dimer_analysis.py` for composable reference functions for dimer output analysis, such as checking for convergence, final energies and forces, extracting the dimer rotation history, etc. Use these functions as reference, but do not limit yourself to the provided functions. Freely generate new code as required. For ORCA/ASE, inspect the structured outputs written by the driver before falling back to raw logs.

### Convergence check

Treat the ionic optimization as converged only when the job completed cleanly,
OUTCAR contains `reached required accuracy`, and the final OUTCAR maximum atomic
force is at or below `|EDIFFG|`. `DIMCAR` force and curvature are diagnostics,
not the quantity VASP tests against `EDIFFG`. A latest finite negative curvature
supports that the dimer is tracking an unstable direction; a nonnegative or
unavailable curvature requires review, but is not a reason to restart an
otherwise ionically converged calculation. Use `CENTCAR` as the candidate saddle
geometry and `NEWMODECAR` as the converged dimer axis. A healthy run shows a
stable rotation history as the dimer traverses small curvature changes on the
way to the saddle. The energy typically increases from the starting point if the
CI geometry was below the true saddle, then plateaus near convergence.

### Verifying saddle point character

Dimer convergence alone is not sufficient to accept a geometry as a transition state. After convergence, always verify:

1. Run a vibrational frequency analysis on the converged geometry (VTST `CENTCAR` or the ORCA/ASE driver output) following the `vibrational-frequency-analysis` skill — use it for the setup (including which atoms to freeze and the level of theory to match), the imaginary-mode cutoff, and interpretation. The result should show exactly one significant imaginary frequency. More than one indicates a higher-order saddle (dimer locked onto the wrong mode). Zero significant imaginary frequencies means the geometry converged to a minimum.

2. The converged transition vector should align with the expected reaction coordinate. For VTST this is `NEWMODECAR`; for ORCA/ASE it should be whatever mode/vector output the driver writes. Atoms involved in bond breaking or formation should carry the largest displacements.

3. If the original NEB endpoints are available, compute forward and reverse barriers from the TS energy and verify they are chemically reasonable.

4. Dimer has no pathway information. After VFA, require bidirectional native IRC
unless a valid converged NEB already establishes that the accepted dimer-refined
geometry is the same saddle on its band. A merely available, abandoned, or
unconverged NEB does not qualify. The IRC may replace an unconverged NEB as the
direct connectivity evidence; do not require that abandoned band to converge
before accepting the independently verified saddle. Follow the
`transition-state-connectivity` skill to make and document this decision.


## Debugging

### Forces plateauing or oscillating without converging

If forces plateau in the 0.1–0.5 eV/Å range without decreasing across many translation steps, the optimizer may be taking steps that are too large, or the dimer axis is poorly aligned with the true minimum-curvature mode.

For VTST, first try reducing `MAXMOVE` in INCAR (default 0.2 Å) to make
translation steps more conservative. If forces are oscillating rather than
plateauing and `RotNum > RotMax` is frequent, increase `DRotMax` in INCAR so the
dimer axis is better converged before each translation step. For ORCA/ASE, make
the analogous optimizer or mode-following adjustment inside the driver.

### Dimer walks to a minimum or an unrelated critical point

If a frequency calculation on the converged geometry yields zero imaginary frequencies, or the converged geometry is structurally unrelated to the expected reaction, the dimer was likely initialized with a mode that did not align with the reaction coordinate. For VASP, the fix is almost always to regenerate MODECAR more carefully from the NEB climbing image displacement rather than tuning parameters. For ORCA/ASE, regenerate the analogous driver mode/vector input.

This failure is also common when the starting geometry was too far from the saddle (climbing image forces above 0.3 eV/Å at handoff). In that case, further CI-NEB convergence is needed before switching to dimer.

### Forces unphysically large

If forces exceed roughly 3.0 eV/Å during the dimer run, the calculation has entered an unphysical geometry. Do not restart from the current geometry. Restart from the original CI geometry with a corrected mode direction and a smaller initial step size to prevent large translation steps early in the run. For VASP, this usually means a corrected `MODECAR` and smaller `MAXMOVE`.

### Multiple imaginary frequencies at convergence

If the frequency calculation on the converged geometry reveals more than one imaginary frequency, the dimer converged to a higher-order saddle, typically because the initial mode was pointing along a mode other than the lowest-curvature direction. Perturb the converged geometry along the second imaginary mode and re-run the dimer from the perturbed structure, or regenerate the initial mode from a fresh NEB run. For VASP, this usually means regenerating `MODECAR`.

### Rotation not converging (excessive rotation steps)

For VTST, if OUTCAR reports `RotNum > RotMax` on most translation steps and the
calculation is very slow, the dimer axis is far from the true minimum-curvature
mode. Start from an explicit `DRotMax=4`; increase it temporarily to 8–12 only
when the cap-hit fraction and torque justify the extra force evaluations. If
this does not help within one controlled restart, the starting geometry is
likely in a region that is too flat or too far from the saddle, and a better
starting point from NEB is needed rather than further parameter adjustment.

Interpret `NSW` as a force-evaluation budget. Derive translation steps from the
unique `Step` values in `DIMCAR`, and report raw evaluations and unique
translations separately.


## General guidance

1. Always verify saddle point character with a frequency calculation on the converged geometry before accepting the result as a TS.

2. A good initial mode direction matters more than any parameter tuning. For VTST, this is the input `MODECAR`. If a dimer run fails, the first intervention should be to improve the mode direction, not blindly adjust rotation or optimizer settings.

3. Dimer has no pathway information. If the starting geometry and mode are
wrong, no amount of parameter adjustment will recover the correct TS. If VFA
fails or the geometry is unrelated, improve the seed through a better path or
mode. If dimer and VFA succeed without a valid converged band containing that
same saddle, verify the result with native IRC rather than requiring convergence
of an earlier failed NEB. Do not add IRC when a valid converged band already
provides the documented connectivity evidence.

4. For VTST, use the documented `IOPT=2` recommendation as the default. If the forces are very large, noisy, or the search is far from the saddle, you can consider IOPT = 3 (Quick-Min). VTST describes it as less aggressive and better behaved in those conditions, but generally less efficient. In general it is usually more effective to stick to one optimizer and try other interventions, changing optimizers only when all other options have been exhausted.

5. Before submission, require explicit `DdR`, `DRotMax`, `DFNMin`, and `DFNMax`
in INCAR. Verify that `MODECAR` is finite, nonzero, normalized, and zero on
constrained degrees of freedom. Immediately after launch, compare the effective
values echoed by OUTCAR with the requested values.
