---
name: gaussian-references
description: Prepare, run, inspect, or debug Gaussian 16 molecular calculations, including ASE energies/forces, native optimization, frequency thermochemistry, checkpoints, and IRC.
---

Select `calculation_backend: gaussian` for an agent-authored `run_calculation.py` and its inputs. The host supplies command, CPU threads, memory, modules and environment. Use `ATLAS_GAUSSIAN_COMMAND`, `ATLAS_GAUSSIAN_NPROCS` and `ATLAS_GAUSSIAN_MEMORY`; keep image workers and calculator threads within that allocation. Run expensive calculations through submitted jobs.

Read [native and ASE guidance](references/guide.md) before preparing a driver. Copy/adapt [driver helpers](references/gaussian_driver_utils.py) for independent labels/scratch, native optimization, frequency evidence and checkpoint-aware IRC. Copy required helper files into the submitted attempt directory with your driver; temporary sandbox skill paths are not available to the remote job. Use the method skills for scientific strategy. Helpers expose evidence; you determine convergence, saddle character and connectivity.
