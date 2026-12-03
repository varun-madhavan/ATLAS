# ORCA/ASE VFA — backend-specific details

## Driver and inputs

Create a `run_calculation.py` driver in the attempt directory. The driver should read the candidate TS geometry, construct an ORCA calculator consistent with the final GO/NEB/dimer level of theory, compute vibrational frequencies (see "Frequency routes" and "Scope of the Hessian" below), and write parseable outputs.

Use `references/orca_ase/frequency_examples.py` for composable building blocks (e.g. `run_vibrations`, `summarize_vibrations`, `write_vfa_summary`); do not treat them as a required monolithic driver. See `references/orca_ase/frequency_template.py` for a reference end-to-end template that you can modify as needed. The generic helpers those examples build on (`atomic_write_json`, ORCA calculator construction, environment handling) live in `skills/orca-ase-references/references/orca_ase_driver_utils.py` — copy or adapt them into your driver.

Recommended outputs:

- `vfa_summary.json` — frequencies, significant imaginary modes, threshold used, and whether the result is a first-order saddle.
- `frequencies.json` if a separate detailed frequency table is useful.
- `vib/` or equivalent ASE vibration scratch/output directory.

## Frequency routes

There are two ways to obtain frequencies with ORCA/ASE, and the choice changes how you read the spectrum:

- **ASE finite-difference vibrations** (`ase.vibrations.Vibrations`): displaces atoms numerically and diagonalizes the mass-weighted Hessian. ASE does **not** project out overall translation and rotation, so a non-periodic molecule produces 6 (5 if linear) extra near-zero modes that frequently show up as small *imaginary* values from numerical noise. You must expect these and discard them — do not count them as saddle-point modes.
- **ORCA native frequencies** (`! Freq` or `! NumFreq` in the ORCA input): ORCA projects out translation and rotation and reports clean frequencies and thermochemistry. This is usually the more robust choice for confirming a molecular TS. It writes the imaginary mode and a `.hess` file directly; note that the `orca_ase` backend does not currently sync `.hess`, so copy the frequencies you need into your own `vfa_summary.json`.

## Scope of the Hessian

- For a gas-phase or homogeneous molecular system, compute the **full** Hessian over **all** atoms (`indices=None` in ASE). The reaction coordinate involves the whole molecule; a partial Hessian over a subset will miss or distort the imaginary mode.
- Restrict the Hessian to a subset of atoms only when the remaining atoms are a genuinely frozen environment (e.g. a fixed surface slab or rigid framework).

## Analyzing outputs

- First inspect the driver-written `vfa_summary.json` or equivalent structured frequency output. If that output is missing or inconsistent, inspect the Python traceback, ASE vibration output, and ORCA logs.
- When applying the imaginary-mode cutoff (see the skill body), remember that ASE full-Hessian runs do not project out trans/rot, so set the cutoff above the system's actual numerical noise floor; ORCA native `! Freq` projects them out and avoids the ambiguity.

## Debugging

- To tighten the VFA convergence criteria, consider tighter SCF settings, a smaller finite-difference displacement, or tighter convergence in the calculation that generated the candidate TS. It can also help to tighten the convergence settings of the NEB or dimer calculation that generated the candidate TS.
