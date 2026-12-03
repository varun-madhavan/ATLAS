# ORCA/ASE dimer — backend-specific setup

For ORCA/ASE the dimer is an agent-authored Python driver using ASE and ORCA — there is no file-based VTST setup. Use `references/orca_ase/dimer_examples.py` for composable building blocks (e.g. `mode_from_neighbor_images`, `run_dimer`, `write_dimer_outputs`). See `references/orca_ase/dimer_template.py` for a reference end-to-end template that you can modify as needed. The generic helpers those examples build on (`atomic_write_json`, `max_force`, `write_atoms`, ORCA calculator construction, environment handling) live in `skills/orca-ase-references/references/orca_ase_driver_utils.py`. See the skill body for the backend-agnostic principles (seed quality / force threshold, and choosing the initial mode direction).

The attempt directory should contain `run_calculation.py`, the starting geometry, any initial mode/vector data used by the driver, and structured outputs such as `dimer_summary.json`, the final geometry, logs, and any trajectory files.

For saddle-character verification (see the skill body), run a driver-based finite-difference vibration calculation at the same level of theory; the converged transition vector is whatever mode/vector output the driver writes.
