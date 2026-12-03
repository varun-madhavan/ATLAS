# ORCA/ASE NEB — backend-specific input setup

Create a `run_calculation.py` driver in the attempt directory. The driver can implement IDPP interpolation, NEB, CI-NEB, restart behavior, and output writing using ASE plus ORCA calculators.

Use `references/orca_ase/neb_examples.py` for composable building blocks (e.g. `make_idpp_images`, `attach_image_calculators`, `run_neb`, `write_neb_outputs`); do not treat them as a required monolithic driver. See `references/orca_ase/neb_cineb_template.py` for a reference end-to-end template that you can modify as needed. The generic helpers those examples build on (`atomic_write_json`, `max_force`, `write_atoms`, ORCA calculator construction, environment handling) live in `skills/orca-ase-references/references/orca_ase_driver_utils.py` — copy or adapt them into your driver.

Note on the two interpolation entry points: `references/common/neb_interpolation.py` is for **generating and visually inspecting** the path before submission (Step 1) — use it to choose the atom mapping and to materialize an `initial_path.xyz` for the driver. The `make_idpp_images` helper in `neb_examples.py` is the lighter, in-driver interpolation for the NEB **run** itself. Do not conflate them: settle the path quality with the Step 1 tooling first, then have the driver consume or re-create that path. Since ORCA/ASE is the usual gas-phase / homogeneous case, prefer `interpolate_molecular` (rather than `interpolate`) for Step 1 — it rigid-body aligns the endpoints, which matters when there is no anchoring slab.

Recommended inputs:

- endpoint geometries copied or referenced from `workspace/inputs` or previous GO attempt outputs;
- an interpolated path file such as `initial_path.xyz`, if you want the interpolation step materialized before the driver runs;
- any driver-local settings needed for method/basis, charge, multiplicity, image count, force threshold, or step count.

Recommended outputs:

- `neb_summary.json` with convergence status, image energies, raw per-image forces, NEB-projected convergence forces, TS candidate image, and method metadata;
- `neb_energies.csv` for quick plotting and analysis;
- `neb_path.xyz` or `neb.traj` for visual inspection and restart decisions;
- `neb.log` plus ORCA per-image logs for debugging.

Use a separate ORCA label and scratch/output directory for each image calculator. Reusing one ORCA calculator across images can overwrite files and corrupt the run.

## Parallelism

Image force evaluations are independent, so the throughput-limiting choice is how cores are split between *images* and *each ORCA call*. For NEB drivers, interpret `ATLAS_ORCA_NPROCS` as the total process budget for the submitted NEB job, not as the per-image ORCA process count.

Require an explicit active image count in the driver, e.g. `N_ACTIVE_IMAGES = 8` for eight moving/interior NEB images. Derive the per-image ORCA `%pal` value from the total budget:

```python
total_orca_nprocs = orca_nprocs()
if total_orca_nprocs < N_ACTIVE_IMAGES:
    raise ValueError("requested fewer ORCA processes than active NEB images")
if total_orca_nprocs % N_ACTIVE_IMAGES != 0:
    raise ValueError("requested ORCA processes do not divide evenly across active NEB images")
orca_nprocs_per_image = total_orca_nprocs // N_ACTIVE_IMAGES
```

For a backend-resolved `ATLAS_ORCA_NPROCS=16` RM-shared job and eight active
images, this yields eight concurrent image calculations with `%pal nprocs 2 end`
each. Require exact divisibility; unused allocated cores are usually a sign that
the job resource policy and driver image count disagree.

Use `NEB(images, parallel=True)` for ORCA/ASE NEB drivers following this contract. Under the current ATLAS direct launch (`python run_calculation.py`), ASE has `world.size == 1` and uses Python threads for the moving images. Because ORCA runs as an external process and each image has a separate ORCA directory, this gives practical image-level concurrency without changing the backend launch mode. Do not launch the driver under MPI unless the backend also distinguishes Python image ranks from ORCA `%pal` ranks.

Parallel ORCA needs the executable's full path when `%pal nprocs > 1`; resolve `ATLAS_ORCA_COMMAND` with `shutil.which` rather than passing a bare `orca`.

## Two-phase setup

Implement the recommended two-phase strategy (coarse NEB then refined CI-NEB) through two runs of the driver. The CI-NEB phase must start from the *relaxed* coarse path, not a fresh interpolation — climbing from a raw IDPP guess can pull the path off the MEP. Run 1: `CLIMB=False`, a loose `FMAX` (e.g. 0.5), leave `INITIAL_PATH_XYZ` empty. Run 2: set `INITIAL_PATH_XYZ="neb_path.xyz"` (from run 1), `CLIMB=True`, tighten `FMAX` (e.g. 0.05). Keep `MAXSTEP=0.03` for both, matching the Transition1x optimizer settings.
