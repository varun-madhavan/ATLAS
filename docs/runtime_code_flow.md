# ATLAS Runtime Code Flow

This guide is a function-by-function map of a normal ATLAS run using the
current default stack:

- calculation backend: `vasp`
- scheduler backend: `slurm`

Additional Python-driver backends support VASP/ASE, ORCA/ASE, Gaussian and xTB. A run may expose several backends and dispatch each job independently; the single-VASP walkthrough below remains a supported legacy configuration.

It is meant for new contributors who want to understand where runtime behavior
lives before editing the orchestrator, calculation backends, scheduler backends,
or persisted artifacts.

## Core Mental Model

ATLAS separates three responsibilities:

- The core agent decides scientific strategy and writes calculation inputs in
  the sandbox.
- A `CalculationBackend` owns calculator-specific semantics: input readiness,
  launch requirements, cache identity, output retention, sandbox additions, and
  calculator-specific accounting fallback.
- A `JobScheduler` owns external queue mechanics: submission, state query,
  cancellation, scheduler accounting, and monitor arm/disarm mechanics.

The orchestrator owns the ordering between these pieces. It should not know
VASP-specific rules such as which files a VASP job requires. Those rules belong
behind `VaspBackend`.

The core prompt gives the agent the concise runtime contract: an available calculation-backend catalog with selection per job, scheduler completion is not scientific success, and backend
validation failures are recoverable feedback. Scientific method skills remain
method-oriented, while calculator implementation guidance lives in
calculator-specific reference skills such as `vasp-references` and
`orca-ase-references`.

The handoff object between calculation backend and scheduler is
`PreparedCalculation`, defined in `atlas/calculation_backends/types.py`.

## Key Files

Runtime entrypoints:

- `run_atlas.py`
- `atlas/orchestrator/cli.py`
- `atlas/orchestrator/runner.py`
- `atlas/orchestrator/monitor.py`

Calculation backend contract:

- `atlas/calculation_backends/base.py`
- `atlas/calculation_backends/types.py`
- `atlas/calculation_backends/__init__.py`
- `atlas/calculation_backends/orca_ase/backend.py`
- `atlas/calculation_backends/vasp_ase/backend.py`
- `atlas/calculation_backends/vasp/backend.py`
- `atlas/calculation_backends/vasp/inputs.py`
- `atlas/calculation_backends/vasp/cache.py`

Scheduler contract:

- `atlas/scheduler/base.py`
- `atlas/scheduler/__init__.py`
- `atlas/scheduler/slurm.py`

Agent sandbox:

- `atlas/core/invoke.py`
- `atlas/agent_wrapper.py`
- `atlas/core/prompts/instructions.md`

Persisted state and records:

- `atlas/orchestrator/schema.py`
- `atlas/orchestrator/state.py`
- `atlas/orchestrator/submission.py`
- `atlas/orchestrator/cache.py`

## Important Data Types

`CalculationBackend` in `atlas/calculation_backends/base.py` defines the
calculator hook surface:

- `sandbox_context(...)`
- `prepare_for_submission(...)`
- `try_restore_cache(...)`
- `finalize_for_submission(...)`
- `store_successful_job(...)`
- `should_retain_artifact(...)`
- `fallback_actual_cpu_hours(...)`

Most hooks have safe no-op defaults. `prepare_for_submission(...)` is abstract
because every backend must tell the orchestrator how a job should launch.

`PreparedCalculation` in `atlas/calculation_backends/types.py` contains:

- `backend_name`: stored in job records and cache events.
- `resources`: a `ResourceRequest` with job-varying resource values such as
  `ntasks_per_node` and `time_limit`.
- `launch`: a `LaunchSpec` with scheduler-neutral execution data such as
  command, launch mode, runtime profile, modules, conda selection and per-job environment.
- `cache_key`: optional. Backends that do not support cache can leave this as
  `None`.
- `details`: backend-owned metadata, such as VASP `ncore`.

`JobScheduler` in `atlas/scheduler/base.py` defines scheduler mechanics:

- `submit_job(...)`
- `get_job_state(...)`
- `get_actual_cpu_hours(...)`
- `cancel_job(...)`
- `arm_monitor(...)`
- `disarm_monitor(...)`

The scheduler receives `ResourceRequest` and `LaunchSpec`; it does not inspect
calculator inputs.

## Start Flow

The CLI process begins in `run_atlas.py`, which loads environment variables and
calls `atlas.orchestrator.cli.main(...)`.

For `python run_atlas.py start --config configs/atlas.yaml`, the CLI calls
`start_run(...)` in `atlas/orchestrator/runner.py`.

`start_run(...)` does the host-side setup:

1. Load `AtlasConfig` through `load_atlas_config(...)`.
2. Record the current orchestrator and sandbox Python executables.
3. Resolve the timestamped run id.
4. Create the run layout with `initialize_run_layout(...)`.
5. Persist the resolved `config.yaml` into the run directory.
6. Validate live paths.
7. Snapshot `inputs_dir` once into `run_dir/input_bundle`.
8. Build `scheduler = get_scheduler(config)`.
9. Build `backend = get_calculation_backends(config)`, a catalog indexed by identity.
10. Enter `run_agent_until_pause(...)`.

For the current default config:

- `get_scheduler(config)` returns `SlurmScheduler(config.slurm)`.
- `get_calculation_backend(config)` returns `VaspBackend(config.vasp)`.

For `vasp_ase`, the existing backend submits an agent-authored
`run_calculation.py` with the configured ASE/VASP or FairChem runtime profile.
The full run directory is passed through the scheduler's `run_dir` argument.
Its MLIP calculator factory records model provenance and physical requests;
backend selection does not prescribe a scientific search sequence.

For `calculation_backend: orca_ase`, `get_calculation_backend(config)` returns
`OrcaAseBackend(config.orca_ase)`.

## Sandbox And Agent Invocation

`run_agent_until_pause(...)` builds the user prompt and calls
`invoke_core_agent(...)` in `atlas/core/invoke.py`.

`build_core_agent_wrapper(...)` constructs the sandbox manifest:

- `workspace/inputs` maps to `run_dir/input_bundle` and is read-only.
- `workspace/simulations` maps to `run_dir/simulation_directory`.
- `workspace/state` maps to `run_dir/artifacts`.
- `workspace/analysis_output` and `workspace/skills_scratch` are scratch areas.

Before returning the wrapper, `build_core_agent_wrapper(...)` asks the
calculation backend for sandbox additions:

```python
backend_context = merged_sandbox_context(config, run_dir)
```

Backend manifests/environment additions are merged with collision checks; generic thread/binding settings stay job-local in mixed catalogs. Backends cannot replace core workspace paths.

For VASP, `VaspBackend.sandbox_context(...)` grants the pseudopotential library
as a read-only host path and sets:

```text
ATLAS_PSEUDOPOTENTIAL_LIBRARY
```

For ORCA/ASE, `OrcaAseBackend.sandbox_context(...)` sets driver hints:

```text
ATLAS_ORCA_COMMAND
ATLAS_ORCA_NPROCS
OMP_NUM_THREADS
```

`AtlasAgentWrapper._run_with_agents_sdk(...)` turns those manifest specs into
actual sandbox entries and applies read-only permissions when requested.

The core agent writes calculation inputs under:

```text
workspace/simulations/<run_label>/attempt_<N>/
```

When it is ready, it returns one structured action from `atlas/core/schema.py`.

`progress_update` requests another agent invocation immediately and carries the prior
SDK conversation history into it. `wait_for_jobs` instead persists a job-terminal
condition, leaves the scheduler monitor armed, and returns from the runner without
another model call. The monitor clears a satisfied wait before restarting the agent
so batch and wait triggers produce one restart.

## Submit Jobs Flow

If the action is `submit_jobs`, `handle_action(...)` delegates to
`handle_submit_jobs(...)` in `atlas/orchestrator/runner.py`.

`handle_submit_jobs(...)` first performs generic orchestrator checks:

- per-batch job cap
- CPU budget hard refusal, including outstanding job reservations
- active job cap
- duplicate batch id
- max wall-time cap

Then it resolves the job backend (explicit for multi-backend runs) and asks that adapter to prepare each job:

```python
selected = select_calculation_backend(config, backend, job.calculation_backend)
prepared = resolve_prepared_calculation(selected.prepare_for_submission(job, job_dir, config), config)
```

For VASP, `VaspBackend.prepare_for_submission(...)`:

1. Calls `validate_vasp_input_presence(...)` to check VASP inputs.
2. Calls `compute_parallel_params(...)` to derive `ntasks_per_node` and `ncore`.
3. Parses `IMAGES` from `INCAR` when present.
4. Computes a VASP cache key before orchestrator mutations.
5. Returns `PreparedCalculation`.

The VASP `PreparedCalculation` contains:

- `ResourceRequest(ntasks_per_node=<computed>, time_limit=job.time_limit)`
- `LaunchSpec(command=[config.vasp.executable], mode=LaunchMode.MPI)`
- `cache_key="vasp:<fingerprint>"` when VASP cache is enabled
- `details={"ncore": ..., "images": ...}` when applicable

For ORCA/ASE, `OrcaAseBackend.prepare_for_submission(...)`:

1. Checks that the configured driver file exists and is non-empty in the job
   directory. The default is `run_calculation.py`.
2. Resolves the ORCA process budget. For `job.calculation_type == "neb"`, it
   parses the driver-level integer `N_ACTIVE_IMAGES` constant and requests
   `N_ACTIVE_IMAGES * config.orca_ase.neb_cores_per_image`; other calculation
   types use `config.orca_ase.orca_nprocs`.
3. Requests the resolved ORCA process budget as tasks on one node through
   `ResourceRequest`.
4. Returns a direct Python `LaunchSpec` such as
   `["python", "run_calculation.py"]`.
5. Injects ORCA launch hints including `ATLAS_ORCA_COMMAND`,
   `ATLAS_ORCA_NPROCS`, `OMP_NUM_THREADS`, and OpenMPI binding disablement.
6. Leaves `cache_key=None`, so shared simulation cache is disabled.

The ORCA/ASE driver is agent-authored. The backend provides environment hints
such as `ATLAS_ORCA_COMMAND` and `ATLAS_ORCA_NPROCS`; it does not impose a fixed
ASE workflow template.

If VASP readiness fails, `VaspBackend` raises
`CalculationBackendValidationError`. The runner converts this into a
recoverable rejection and feeds the message back to the agent. The orchestrator
does not define the VASP validation rules itself.

## Cache And Finalization Flow

After preparation, the runner enters the mutation phase.

For each job, it:

1. Creates a `JobRecord` through `create_job_record(...)` in
   `atlas/orchestrator/submission.py`.
2. Calls `backend.try_restore_cache(...)`.
3. If cache misses, calls `backend.finalize_for_submission(...)`.
4. Calls `scheduler.submit_job(...)`.
5. Stores the scheduler job id and marks the job record `SUBMITTED`.

For VASP:

- `try_restore_cache(...)` delegates to `atlas/orchestrator/cache.py` using the
  backend-produced cache key.
- `finalize_for_submission(...)` patches `NCORE` into `INCAR`.

For ORCA/ASE, the cache and finalization hooks are no-ops in the initial
implementation.

The ordering is important: VASP cache identity is computed before `NCORE` is
patched so the cache reflects agent-authored inputs rather than orchestrator
injections.

## SLURM Submission Flow

`SlurmScheduler.submit_job(...)` receives:

- the agent job spec
- the host job directory
- run-level `nodes`
- backend-produced `ResourceRequest`
- backend-produced `LaunchSpec`

It writes `atlas_submit_env.sh` into the job directory and calls `sbatch` with
the shared `atlas/references/submit.sh` script.

Resolved CPU threads, memory policy, modules and conda selection travel with each job and are recorded before submission. The mapping is intentionally generic:

- `resources.ntasks_per_node` becomes `--ntasks-per-node`.
- `resources.time_limit` becomes `--time`.
- `launch.mode` becomes `ATLAS_LAUNCH_MODE`.
- `launch.command` becomes `ATLAS_COMMAND`.
- `config.slurm.mpi_launcher` becomes `ATLAS_MPI_LAUNCHER`.

For VASP, this means `submit.sh` executes something equivalent to:

```bash
mpirun -np "$SLURM_NTASKS" vasp_std
```

No VASP-specific execution field is owned by `SlurmScheduler`.

For ORCA/ASE, this means `submit.sh` executes the configured Python driver
directly in the job directory and the driver is responsible for invoking ORCA
through ASE.

## Monitor Flow

When jobs are submitted, the runner calls `arm_monitor(...)`, which delegates
monitor lifecycle setup to the scheduler. For SLURM, legacy configs use cron; `slurm.monitor_execution: sbatch` instead queues delayed compute monitor jobs with no cron entry. Successors are deduplicated with a separate scheduling lock, rearmed while work remains and cancelled on terminal/stop paths. The monitor allocation also runs a resumed agent. A durable `resume_pending` marker preserves an unacknowledged wake-up across allocation interruption, and a successful pause/terminal action clears it.

Cron invokes:

```bash
python run_atlas.py <run_dir> monitor
```

The CLI reconstructs both runtime backends:

- `scheduler = get_scheduler(config)`
- `backend = get_calculation_backends(config)`

Then it calls `tick_monitor(...)` in `atlas/orchestrator/monitor.py`.

`tick_monitor(...)`:

1. Reads monitor control state.
2. Acquires a lock.
3. Calls `refresh_job_states(...)`, which asks the scheduler for current job
   states.
4. Calls `finalize_terminal_jobs(...)`.
5. Restarts ATLAS for a pending model retry or a satisfied batch/wait condition.
6. Disarms the monitor when no active jobs remain.

`finalize_terminal_jobs(...)` resolves each record's persisted backend identity (a missing legacy identity is inferred only from a singleton catalog), then uses the selected calculator and scheduler:

- It asks `backend.should_retain_artifact(...)` which files should be retained.
- It asks `scheduler.get_actual_cpu_hours(...)` for scheduler-native accounting.
- If scheduler accounting is unavailable, it asks
  `backend.fallback_actual_cpu_hours(...)`.
- If the job completed successfully, it calls `backend.store_successful_job(...)`.

For VASP:

- output retention excludes large files such as `POTCAR`, `WAVECAR`, `CHGCAR`,
  and `LOCPOT`;
- CPU fallback parses elapsed time from `OUTCAR`;
- successful jobs are stored in the shared VASP cache when cache is enabled.

For ORCA/ASE:

- output retention keeps common text, geometry, trajectory, script, and analysis
  artifacts;
- common large ORCA binary artifacts such as `.gbw` and `.cube` are excluded;
- shared simulation cache storage is disabled.

## Restart Flow

When the monitor sees a batch whose resume condition is met, it closes that
batch and calls `restart_atlas(...)`.

`restart_run(...)` in `atlas/orchestrator/runner.py` reloads the persisted
`run_dir/config.yaml`. Unlike first start, it does not require the original
`inputs_dir` to exist. It only requires that `run_dir/input_bundle` already
exists, because the input bundle was snapshotted at run start.

It then rebuilds the scheduler and calculation backend and re-enters
`run_agent_until_pause(...)`.

## Where State Is Stored

A run directory has this host layout:

```text
outputs/<run_id>/
  input_bundle/
  simulation_directory/
  artifacts/
    runtime_state.json
    agent_turns.jsonl
    job_batches.jsonl
    job_records/
    cache_events.jsonl
    terminal_report.json
  .atlas_monitor/
    control.json
    monitor.log
    restart.log
    tick.lock
  config.yaml
```

Important record types are defined in `atlas/orchestrator/schema.py`:

- `RuntimeState`
- `JobBatchRecord`
- `JobRecord`
- `CacheEvent`
- `TerminalReport`

`JobRecord` stores the backend identity, resolved task/thread counts and memory/launch/environment metadata, cache key, projected/actual CPU hours, scheduler job ID and state. `execution_provenance.jsonl` fingerprints config, runtime source and skills on start/restart; run/terminal metadata also retains the plural catalog.

## Adding A New Calculation Backend

To add ORCA, Gaussian, CP2K, or another backend:

1. Add a config model in `atlas/config.py`.
2. Add a backend package under `atlas/calculation_backends/<name>/`.
3. Implement `CalculationBackend.prepare_for_submission(...)`.
4. Implement optional hooks only when needed:
   `sandbox_context`, cache hooks, output retention, accounting fallback.
5. Register the backend in `get_calculation_backend(...)` and its config identity in the catalog; `get_calculation_backends(...)` builds the run catalog.
6. Add tests around runner submission, monitor finalization, and any backend
   preparation policy.

Avoid adding calculator-specific checks to `atlas/orchestrator/runner.py`.

## Adding A New Scheduler Backend

To add Azure or another scheduler:

1. Implement `JobScheduler` in a new scheduler module.
2. Map native states to the canonical `JobState` vocabulary.
3. Translate `ResourceRequest` and `LaunchSpec` into the scheduler's submission
   API.
4. Ensure terminal job outputs are materialized into the canonical host job
   directory before monitor finalization.
5. Register the scheduler in `get_scheduler(...)`.

Avoid teaching the scheduler about VASP, ORCA, Gaussian, or CP2K input files.

## Common Editing Rules

- Put calculator-specific validation behind `CalculationBackend`.
- Put queue-specific behavior behind `JobScheduler`.
- Keep the orchestrator responsible for hook ordering and persisted records.
- Keep the core agent responsible for scientific strategy and input authoring.
- Do not change persisted artifact fields without updating
  `atlas/orchestrator/schema.py`, `docs/atlas_contracts.md`, and tests.
