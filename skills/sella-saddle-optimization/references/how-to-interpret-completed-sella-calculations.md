# How to interpret completed Sella calculations

## Interpret the driver status

- `sella_evaluations.jsonl` for the geometry, hash, outcome, energy, forces,
  duration, and return code of every attempted VASP evaluation;
- `sella.log` and `sella.traj` for optimizer progression; and
- `ba_sella_updates.jsonl` for BA-Sella Hessian-update telemetry.

Treat scheduler state and driver status separately. Scheduler completion means
that the container exited; it does not establish optimizer convergence or
scientific success.

The supported statuses are:

- `running`: the driver had not recorded a terminal result when the summary was
  last written. If the scheduler is still active, continue monitoring. If the
  scheduler is terminal, treat this as an external interruption rather than
  inventing an optimizer result.
- `converged`: Sella satisfied its configured projected-force criterion. This
  is local optimizer convergence only.
- `optimizer_step_limit`: the optimizer returned without satisfying the force
  criterion before reaching its step limit.
- `force_evaluation_budget`: the independent VASP evaluation limit was reached.
- `vasp_failure`: a child VASP evaluation failed to launch, exited unsuccessfully,
  or returned invalid energy or forces.
- `driver_error`: input validation, provenance validation, BA-Sella Hessian
  handling, or other driver logic failed.

For nonconverged statuses, inspect the recorded error type and message before
choosing a recovery. Do not change optimization methods solely because of an
infrastructure, VASP, storage, or timeout failure.

## Identify the authoritative geometry

For `status="converged"`, use `final_optimizer_geometry` as the candidate only
after verifying that its file hash matches the hash in `sella_summary.json`.

For interrupted or failed attempts, use `last_successful_geometry` as the
recovery point only after verifying its hash. It is the last geometry for which
the driver recorded a successful VASP energy and force evaluation; it is not an
accepted transition state.

Do not infer the authoritative geometry from the mutable root `POSCAR`,
`CONTCAR`, the last trajectory frame, or whichever file has the newest
timestamp. If the required summary record is absent, unsafe, missing, or fails
hash verification, treat the geometry identity as unresolved.

`POSCAR.original` records the attempt's starting geometry and is not a result.

## Assess optimizer behavior

Use the summary and evaluation ledger to inspect:

- attempted, successful, and failed force-evaluation counts;
- optimizer-step count;
- projected maximum force relative to `fmax_eV_A`;
- energy and force progression;
- geometry evolution; and
- whether the mode remained associated with the intended elementary event.

A decreasing force trend and stable geometry evolution can justify a controlled
continuation after a limit. Oscillation, force growth, desorption, slab drift,
unrelated bond changes, or convergence toward another stationary point require
a scientific reassessment rather than a larger budget by default.

Inspect `sella_first_failure_raw` and retained VASP outputs only when diagnosing
a child-VASP failure. Treat the structured geometry ledger and hashes as the
authoritative evaluation history.

A `ValueError: dimension mismatch` raised from inside `scipy.sparse.linalg`
during the first Sella steps is a setup error, not a scientific result: the
internal Hessian is being built over a different number of degrees of freedom
than the vectors handed to it. The usual causes are an initial mode written for
the active atoms while Sella sees the full system (or the reverse), a
constraint applied to the seed but not reflected in the mode, and a candidate
whose atom count differs from the geometry the mode was derived from. Check
that the mode array, the constraint set, and the seed geometry all agree on
which degrees of freedom are free before adjusting any optimizer setting.

## Interpret BA-Sella telemetry

For BA-Sella, inspect `ba_sella_updates.jsonl` together with the reviewed bond
provenance:

- few or zero rank-one updates mean that the approximate lowest Hessian mode
  was already sufficiently aligned with the collective bond direction at that
  observer call;
- repeated large update counts mean that the unmodified approximate Hessian
  repeatedly disagreed with the reviewed bond direction;
- high post-update overlap establishes alignment only inside Sella's
  approximate Hessian;
- the reported lowest eigenvalue is not a vibrational Hessian eigenvalue; and
- target-bond distance changes support trajectory interpretation but do not
  prove endpoint connectivity.

Heavy BA correction is not stronger evidence of success. Recheck the starting
geometry, `MODECAR`, atom mapping, and selected bonds when the driver repeatedly
requires large corrections or cannot construct a valid collective direction.

## Recover from an incomplete attempt

Perform every restart in a new attempt directory. Preserve the previous attempt
and its structured records.

Seed recovery from the hash-verified `last_successful_geometry`. Reuse the
original `MODECAR` only if it remains a credible mode for the new starting
geometry; otherwise regenerate and document it. Retain the BA-Sella bond
specification only if the same reviewed elementary event and mapping still
apply.

Do not claim Hessian continuation. The current driver does not persist a
versioned Sella Hessian checkpoint, so a restart is a new optimization even
when it begins from a prior geometry.

Choose the recovery from the observed failure:

- after `optimizer_step_limit` or `force_evaluation_budget`, extend a limit only
  when the force, energy, and geometry history show credible progress and the
  additional cost is justified;
- after `vasp_failure`, diagnose the child-VASP evidence and correct the
  electronic, input, or runtime problem without changing the scientific method;
- after `driver_error`, correct the specific validation, provenance, or driver
  issue before resubmission; and
- after wrong-mode drift or convergence to an unrelated stationary point,
  reconsider the seed, `MODECAR`, reaction definition, or method selection.

## Validate a converged candidate

Treat `status="converged"` only as force convergence under the selected local
optimizer. Accept a transition state only for the exact hash-verified candidate
after:

1. vibrational analysis shows exactly one significant imaginary mode;
2. that mode represents the intended elementary reaction coordinate;
3. a valid converged NEB containing the same saddle, or bidirectional native
   IRC, establishes connectivity to the adjacent minima; and
4. the connected minima and pathway are consistent with the requested
   reaction.

BA-Sella overlap, rank-one updates, bond-distance changes, scheduler completion,
and optimizer convergence are diagnostic evidence, not transition-state
acceptance criteria. If validation uses a different geometry or an unverified
hash, it does not validate the Sella candidate.
