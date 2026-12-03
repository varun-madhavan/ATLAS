# ORCA/ASE GO — backend-specific details

## Driver and inputs

Create a `run_calculation.py` driver in the attempt directory. The driver should read the geometry from `workspace/inputs` or from a geometry file copied into the attempt directory, construct an ASE ORCA calculator, run the optimization, and write parseable outputs.

Use `references/orca_ase/go_examples.py` as composable GO building blocks (e.g. `run_bfgs_optimization`, `restart_bfgs_optimization`, `read_force_history`, `write_go_outputs`) that you can *optionally* use / refer to for your analysis. See `references/orca_ase/endpoint_optimization_template.py` for a reference end-to-end template that you can modify as needed. The generic helpers those examples build on (`atomic_write_json`, `max_force`, `write_atoms`, ORCA calculator construction, environment handling) live in `skills/orca-ase-references/references/orca_ase_driver_utils.py` — copy or adapt them into your driver.

Recommended outputs:

- `go_summary.json` — convergence status, final energy, maximum force, method/basis metadata, and final geometry path.
- `optimized.xyz` or another ASE-readable final geometry.
- `opt.traj` and `opt.log` for restart/debugging evidence.

## Analyzing outputs

- First inspect the structured outputs written by the driver, e.g. `go_summary.json`, `optimized.xyz`, `opt.traj`, and `opt.log`. If the summary is missing or inconsistent, inspect the Python traceback and ORCA log files. Scheduler completion alone is not evidence that the optimization converged.
- Use the force threshold and SCF status reported by the driver and ORCA logs to judge convergence.
- Use the final geometry file written by the driver, e.g. `optimized.xyz`, as the converged geometry.

## Debugging

- Convergence interventions are owned by the driver: reduce the optimizer step size (`maxstep` in `run_bfgs_optimization`) when forces are large or oscillating, loosen an initial pre-relaxation target before tightening, increase `steps` if forces are still decreasing, or adjust ORCA SCF settings when the evidence points to electronic non-convergence.
