# How to run Sella calculations

## Start from the template

Create every Sella calculation in a fresh attempt directory. Do not reuse a
directory containing `POSCAR.original`, structured Sella outputs, or files from
an earlier attempt.

Use the applicable template (with modifications as needed):

- `assets/templates/sella/` for Sella; or
- `assets/templates/bond-aware-sella/` for BA-Sella.

Regardless of the algorithm used, the driver should be named `run_calculation.py`. 
Keep the `SELLA_VARIANT`, settings variant, driver contract, structured-output behavior, 
force-evaluation ledger, and one-rank child-VASP behavior intact.

Do not hard-code the Python, MPI, or VASP executable. ATLAS launches the driver
with the configured Python environment and supplies the reviewed VASP command
through the runtime environment.

## Prepare the common inputs

Provide these nonempty attempt-local files:

- `POSCAR`
- `MODECAR`
- `INCAR`
- `KPOINTS`
- `POTCAR`
- `sella_settings.json`
- `run_calculation.py`

Use a plausible near-saddle geometry for `POSCAR`. Preserve the intended atom
ordering, cell, periodicity, selective-dynamics flags, and level of theory from
the parent calculations.

`MODECAR` must contain exactly three finite Cartesian components per POSCAR
atom. Construct it from a physically meaningful estimate of the unstable mode,
such as the displacement between the neighboring images around a credible
CI-NEB maximum. Apply minimum-image handling where required, set fixed
Cartesian components to zero, and normalize the remaining vector. Confirm that
the projected mode is nonzero and represents the intended elementary event.

Use VASP inputs consistent with the endpoint and pathway calculations,
including functional, potentials, cutoff, k-points, spin, smearing, dipole
settings, and electronic convergence. 

The driver controls the ionic topology for each force evaluation and reasserts
the required single-point and one-rank settings. 


## Configure the attempt limits

Start from the applicable `sella_settings.json` template. The settings schema is
closed: replace the provided values as needed, but do not add, remove, or rename
fields.

Set:

- `fmax_eV_A` to the required projected-force convergence threshold;
- `max_optimizer_steps` to the optimizer-step limit;
- `max_force_evaluations` to an independent limit on VASP evaluations.

The force-evaluation and optimizer-step limits are separate because one
optimizer step does not necessarily correspond to exactly one VASP evaluation.


## Prepare the additional BA-Sella inputs

For BA-Sella, also provide:

- `sella_bond_provenance.json`;
- `bond_endpoint_initial.vasp`; and
- `bond_endpoint_final.vasp`.

Follow
[bond-specification-for-ba-sella.md](bond-specification-for-ba-sella.md) to
establish the endpoint mapping, atom roles, forming and breaking bonds,
periodic-image validity, hashes, review status, and selection rationale.
For OC20NEB inputs, use the ordered `atom_roles` records in
`reaction_metadata.json`; do not reconstruct slab and adsorbate identity from
the POSCAR geometry when the preserved OC20 tags are available.

The provenance `selected_bonds` list must exactly match the settings
`target_bonds` list, including order, provenance IDs, atom indices, and change
labels. The agent supplies this reviewed bond specification; the driver
constructs the collective direction. Do not create a separate bond-vector
input file.


## Check the attempt before submission

Before submitting, verify that:

1. the selected driver, `SELLA_VARIANT`, and settings variant agree;
2. the directory is a fresh attempt with no `POSCAR.original`;
3. every required file is present, nonempty, and contained within the attempt;
4. `POSCAR` and `MODECAR` have the same atom count and fixed-DOF convention;
5. the starting geometry and mode represent one plausible elementary event;
6. VASP inputs use the intended and internally consistent level of theory;
7. force, step, and time limits are explicit and affordable;
8. BA-Sella provenance is complete and reviewed when applicable; and
9. `run_calculation.py` is the configured Python-entrypoint filename.

Submit the job with `calculation_type="saddle"`. The backend supplies the
one-rank outer launch and the configured VASP executable. Do not launch Sella
and BA-Sella automatically as fallback copies of the same attempt.
