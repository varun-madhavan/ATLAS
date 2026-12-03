# ATLAS Runtime Contracts

This document maps contracts to their live sources. Do not duplicate full schemas in docs; inspect the Python models for exact fields.

## Authoritative Sources

- Core runtime actions: `atlas/core/schema.py`
- Persisted orchestrator artifacts: `atlas/orchestrator/schema.py`
- Calculation backend contract: `atlas/calculation_backends/base.py`, `atlas/calculation_backends/types.py`
- Scheduler contract: `atlas/scheduler/base.py`
- Artifact read/write helpers: `atlas/orchestrator/state.py`
- Submission and monitor behavior: `atlas/orchestrator/submission.py`, `atlas/orchestrator/monitor.py`

## Core Actions

The core agent returns exactly one structured action through `AtlasActionOutput`:

- `submit_jobs`: request scheduler submission for prepared directories, selecting a calculation backend per job from the run catalog.
- `progress_update`: nonterminal continuation; the orchestrator immediately re-invokes the agent with the prior SDK conversation history and caps consecutive updates.
- `wait_for_jobs`: pause agent execution until selected existing jobs satisfy an `any_terminal` or `all_terminal` condition; the monitor performs the wake-up.
- `final_success`: terminal successful TS report.
- `escalate`: terminal human decision request.
- `fatal_error`: terminal unrecoverable failure.

`AtlasJobSpec` includes `calculation_backend`, `time_limit`, and the existing path/reporting fields plus `calculation_type`, a
backend-neutral job-kind hint used by backends for resource policy. The ORCA/ASE
backend uses `calculation_type="neb"` to infer NEB resources from the driver's
`N_ACTIVE_IMAGES` constant; other ORCA/ASE calculation types use the configured
default ORCA process count.

Any action-shape change must update `atlas/core/schema.py`, downstream handling in `atlas/orchestrator/runner.py`, and tests in `test/atlas/test_config_and_schema.py` plus runner tests when behavior changes.

## Calculation Backend Boundary

A run declares `calculation_backends`, a nonempty catalog of available backend identities. Legacy singular `calculation_backend` configs normalize to a singleton catalog. Conflicting singular/plural declarations fail config validation. Each job selects explicitly in a multi-backend run; an omitted selector is inferred only for an unambiguous singleton. Jobs in one batch may use different backends while preserving `all_terminal` / `any_terminal` semantics. Inputs must already exist; this is not a dependency-DAG scheduler.

New job directories must not overlap each other or an unfinished/unaccounted job directory, including aliases resolving to the same directory and nested paths. This prevents driver/output collisions while other jobs remain active after an `any_terminal` wake-up.

The agent requests backend and time limit. It does not author CPU/task/thread/memory overrides. Backend policy and operator settings resolve those values. `ResourceRequest` carries the host-resolved CPU width and memory policy; `LaunchSpec` carries command, environment, modules and conda selection. Submission freezes the resolved values in `JobRecord.cpus_per_task` and `details.resolved_resources` / `details.resolved_launch`. Projection and scheduler submission use that same CPU width. One backend identity describes each job; composing multiple calculator engines inside one job is not implemented by this selector.

Finalization, retention, accounting fallback and cache storage dispatch by each durable job's recorded backend identity, including after restart. A missing legacy identity is inferred only for a singleton catalog. Missing identities in a multi-backend run are errors rather than silent defaults. The backend owns calculator-specific readiness checks, resource resolution, launch spec construction, optional cache lookup/storage, output retention policy, sandbox additions, and calculator-specific CPU accounting fallbacks.

The orchestrator owns when these hooks are called, budget/resource caps, job records, and monitor lifecycle. It must not hard-code rules such as required VASP input files; backend validation failures should surface as recoverable feedback to the agent. CPU budget refusal uses backend-prepared resources, including per-job threads, rather than the configured maximum allocation. Outstanding unaccounted jobs reserve their projected allowance across batches; completed actual accounting releases those reservations. A job rejected before scheduler submission is recorded with zero actual CPU hours. The case target/hard multiplier and scientific freedom within the overall allowance remain unchanged.

Finalization rebuilds `RuntimeState.used_cpu_hours` from synced, non-cache job records, including when there are no newly finalized jobs. An interrupted aggregate write therefore cannot permanently lose already recorded costs on the next tick.

## Persisted Artifacts

ATLAS writes run artifacts under `outputs/<run_id>/artifacts/` and monitor files under `outputs/<run_id>/.atlas_monitor/`.
The user-provided input bundle is snapshotted once under `outputs/<run_id>/input_bundle/` and exposed to the core agent as `workspace/inputs`.

Key contracts:

- `runtime_state.json`: `RuntimeState`; plural backend catalog plus legacy singleton label
- `agent_turns.jsonl`: core action history
- `job_batches.jsonl`: `JobBatchRecord`
- `job_records/*.json`: `JobRecord`
- `cache_events.jsonl`: `CacheEvent`
- `.atlas_monitor/control.json`: `MonitorControl`
- `terminal_report.json`: `TerminalReport`; plural backend catalog plus legacy singleton label
- `execution_provenance.jsonl`: `ExecutionProvenanceRecord`; start/restart config, runtime-source and skill fingerprints, including uncommitted source versions
- `accounting_summary.json`: `AccountingSummary`; rerunnable descriptive force counts, source/coverage information, scheduler-specific hardware units, and recorded token/pricing information

After terminal outcome persistence (`succeeded`, `escalated`, `fatal_error`, or
the separate `stopped` path), a best-effort accounting call writes the summary
atomically. Failure is logged without changing the outcome. Standalone analysis
uses `python -m atlas.orchestrator.accounting <run_dir>` and makes no scheduler,
pricing-network, or model calls. Counts use active-image native force records
or a calculator ledger, exclude cache restores/copied NEB endpoints, and retain
unknown/partial evidence. Ledger and native representations are not added.

`vasp_ase` runs Python drivers through the external GPU scheduler adapter. Its configured
`calculator_mode` and `mlip_runtime` select `ase_vasp`, `ase_mlip`, or
`ase_mlip_fairchem_v1`. `LaunchSpec.runtime_profile` and the scheduler's
`run_dir` submission argument retain the existing direct-runtime contract.
Multiple backends still require explicit per-job selection. The adapter calls the external scheduler through its configured command.

Model selection and checksum provenance live in the task/config metadata and
`mlip_model.json` from the existing calculator factory. `mlip_evaluations.jsonl`
records physical FairChem v2 force requests. Accounting resolves the durable
`vasp_ase` job's recorded calculator mode before separating DFT and MLIP
counts; missing evidence remains unknown. ASE cache hits add no requests.

`RuntimeState.agent_retry` records a retry scheduled through the monitor:
attempt number, category, error, and scheduling time. After in-process retries,
a retryable failure can enter `agent_retry_pending` up to
`resource_caps.max_agent_restarts`. A successful invocation clears that episode;
exhaustion persists a terminal failure. Model usage and terminal reports also
retain reasoning-token counts as a subset of output tokens.

If a price is missing for any recorded tokens, the run's total API spend is
`null`. Token counts and cost estimates for models with known rates are still
available in `accounting_summary.json`. A fresh run starts at zero. If an older
state has only a saved total, ATLAS keeps that value.

`RuntimeState.resume_pending` records an unacknowledged delayed-monitor wake-up, so a later tick can resume after an interrupted agent allocation even when its triggering batch has been closed. A durable pause/terminal action acknowledges it.

`RuntimeState.wait_condition` persists a `wait_for_jobs` request while the agent is
paused. It is independent of submission-batch status because a batch can be closed
after an `any_terminal` wake-up while other jobs from that batch remain active.

Any persisted artifact-shape change must update `atlas/orchestrator/schema.py`, state helpers, affected consumers, `docs/repo_map.yaml` if paths change, and relevant tests under `test/atlas/`.

## Validation Surface

- Action validation: `test/atlas/test_config_and_schema.py`
- Runner/action behavior: `test/atlas/test_runner_and_wrapper.py`
- Submission, cache, monitor, and terminal report behavior: `test/atlas/test_submission_cache_monitor.py`
- CLI behavior: `test/atlas/test_cli.py`

Generated legacy JSON Schema files are intentionally not part of ATLAS. The live Pydantic models are the contract source of truth.

## Delayed SLURM monitoring

`slurm.monitor_execution: sbatch` schedules named, delayed compute jobs using `--begin=now+<poll_minutes>minutes`; `cron_direct` remains the compatibility default. Monitor allocations use operator `slurm.monitor_job` settings and must fit a resumed agent invocation. Monitor resources do not inherit a calculation's memory request.

ATLAS starts `sbatch` for calculator jobs with only the variables listed in `_CALCULATOR_ENV` in `atlas/scheduler/slurm.py`. These cover account settings, executable and library paths, modules, Conda, the license server, and SLURM configuration. A site-specific `sbatch` wrapper must work with this environment. The submit command uses `--export=ALL` to pass this limited environment to the job. It omits the controller's API key and `AGENTIC_TS_ENV_FILE`. Use a site module or Conda activation script for other calculator settings. The compute script then applies the backend's launch settings.

Agent and delayed monitor allocations use `--export=ALL` with the controller's environment so a restarted agent can reach the model. A cron monitor reads the checkout's `.env` or the file named by `AGENTIC_TS_ENV_FILE` in the crontab environment.

Queued monitor successors are deduplicated under `.atlas_monitor/schedule.lock`, independently of `tick.lock`. A successor is armed before a delayed tick's work and rechecked afterward while work remains, including failed restarts. Successful batch/wait triggers coalesce into one restart inside the monitor allocation. Terminal/stop paths cancel queued successors; the current running monitor is not its own queued successor. No login-node cron entry is created in sbatch mode.
