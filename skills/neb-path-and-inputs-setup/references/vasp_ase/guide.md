# VASP/ASE NEB and CI-NEB

Create `run_calculation.py` and copy/adapt the `vasp-ase-references` calculator
factory. Consume a path whose mapping and periodic interpolation have already
been inspected. Preserve atom ordering, cell, PBC, and consistent constraints
across images.

For FairChem v2 MLIP, load the UMA predictor once and pass it to a distinct
`FAIRChemCalculator` wrapper per image, retaining ASE's default calculator
ownership. For FairChem v1 EqV2, match the published serial workflow: reuse one
`OCPCalculator` and set `allow_shared_calculator=True`. For VASP, use a unique
directory and calculator per image. A shared calculator is incompatible with
image-parallel NEB. This backend initially runs one Python rank, so use serial
ASE NEB (`parallel=False`).

Use a physically appropriate ASE NEB method (current ASE recommends
`improvedtangent` over legacy `aseneb`). A coarse non-climbing relaxation and a
later climbing refinement can be useful, but decide from the path and prior
evidence rather than mechanically forcing phases. A refinement should start
from the relaxed earlier band, not a fresh interpolation.

Preserve the complete band trajectory and optimizer log. Write energies,
NEB-projected force convergence, candidate peak, settings, and artifact paths
to structured outputs. `neb_cineb_template.py` is an editable skeleton.

## Reading DyNEB and energy-weighted-spring bands

`eqv2_dyneb_template.py` implements the 20-image DyNEB protocol (FIRE,
`method="eb"`, springs 0.1–4.0 eV/Å² updated every 40 steps) some run
instructions ask for. Two things about its convergence signal are easy to
misread:

- `neb.get_residual()` and the optimizer's logged fmax are *whole-band*
  quantities. Dynamic relaxation loosens the criterion for images far from the
  peak, and stiff springs near the peak pin the global FIRE timestep, so the
  ascent flank and the flat product basin routinely sit at 0.3–0.6 eV/Å for
  hundreds of steps after the climbing image itself is below 0.05 eV/Å. A stage
  that hits its step limit with an interior highest-energy image whose
  *physical* force is below the climb target has found a saddle-region
  candidate; if `band_fidelity.py` also passes the chemically defined
  transition region, refine the candidate locally and run VFA rather than
  restarting the band. Do not require the complete band to have exactly one
  interior maximum: lower-energy extrema outside the transition region are
  allowed when the energy criterion still passes. The template records
  `peak_image_physical_fmax_eV_per_A`, per-image residuals,
  `saddle_region_force_converged`, and the global-profile extrema as separate
  diagnostics.
- The template aborts a stage when fmax has taken at most two distinct values
  for 15 consecutive steps (`stage_status` starts with `oscillation_abort`).
  Treat that like a step-limit exit: judge the band on its peak, not on the
  residual.
- The template checkpoints every 10 steps (`<stage>_band_latest.traj`,
  `<stage>_progress.json`). A job that hit its wall-time limit has no
  `neb_summary.json`; analyse the checkpoint band instead of resubmitting from
  scratch, and note `optimizer_steps` from the progress file.

Use the optimizer's `converged` boolean as the canonical numerical stage result;
do not override it solely because the raw whole-band residual is above target.
Neither `converged` nor `saddle_region_force_converged` says anything about
chemical fidelity. Run
`skills/neb-output-analysis/references/common/band_fidelity.py` on the final
band to diagnose transition-region shape and the global maximum. Those
criteria describe the EqV2 elementary-step benchmark; use the task and
chemical evidence to judge applicability to another workflow. Preserve
genuine multistep connections and necessary nonchemical bottlenecks, and do
not split automatically around every reported minimum. A surrogate band
supplies exploratory evidence when the task requires final DFT validation.
