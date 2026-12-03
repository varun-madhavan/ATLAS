---
name: orca-ase-references
description: ORCA/ASE references, best practices, recommended defaults, and common pitfalls for agent-authored run_calculation.py drivers. Use when writing, reviewing, debugging, or analyzing ASE with ORCA backend drivers and their outputs to make sure you follow these best practices and don't make avoidable mistakes.
---

# ORCA/ASE references

This skill is calculator-specific. Use it when the ORCA/ASE backend is being used (typically for molecular / homogeneous / gas-phase reactions).

The ORCA/ASE backend expects an agent-authored Python driver file, normally `run_calculation.py`, inside each submitted `workspace/simulations/<run_label>/attempt_<N>/` directory. The backend launches that driver directly. It does not impose a fixed GO, NEB, dimer, or VFA workflow template.

The backend provides these environment hints:

- `ATLAS_ORCA_COMMAND`: ORCA executable command.
- `ATLAS_ORCA_NPROCS`: recommended ORCA process budget for the job. Non-NEB drivers usually use it directly as `%pal nprocs`; NEB drivers split it across active images.
- `OMP_NUM_THREADS`: thread count, initially expected to be `1`.

Do not write scheduler scripts. The orchestrator and scheduler handle launch mechanics.

## How to use these references

These files are shared, task-agnostic helpers for any ORCA/ASE driver. Copy, adapt, or ignore individual functions as needed for the chemistry and method — they are reference helpers, not a complete driver.

- `references/orca_ase_driver_utils.py`: common helper functions for ORCA calculator construction, environment handling, JSON output, geometry loading, and force summaries.
- `references/orca_output_parsing.py`: lightweight structured-output and ORCA-log parsing helpers.
- `references/orca_input_blocks.md`: ORCA method, `%pal`, SCF, and memory block examples.

## Driver expectations

A useful ORCA/ASE driver should:

1. Read its input geometry or path from files in the job directory or from `workspace/inputs`.
2. Construct ORCA calculators with separate labels/directories for independent calculations, especially NEB images.
3. Use `ATLAS_ORCA_NPROCS` when building `%pal nprocs ... end`. For non-NEB calculations, this is normally the per-calculation ORCA process count. For NEB calculations, treat it as the total process budget for the NEB job and divide it across the required active image count; see the ORCA/ASE NEB reference guide before writing a NEB driver.
4. Write structured outputs that later turns can parse without reading huge logs into context.
5. Write enough geometry output to inspect the result visually.

## Debugging guidance

For ORCA/ASE failures, distinguish:

- driver failures: Python exception, missing input geometry, bad path, or missing structured output;
- ASE optimization failures: forces not decreasing, geometry becomes unphysical, or step count exhausted;
- ORCA failures: SCF non-convergence, invalid method/basis, memory/process mismatch, or ORCA error termination.

Scheduler completion only means the Python driver reached a terminal process state. Scientific success must be inferred from driver outputs, ORCA logs, force/energy trends, and geometry inspection.
