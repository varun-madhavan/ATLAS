# ATLAS Architecture

ATLAS is a sandbox-first transition-state search workflow. The live system has one durable core agent named `atlas`, repo-local scientific skills, calculation backend implementations, scheduler backend implementations, and a host-side orchestrator.

## Ownership Boundary

The core agent owns:

- scientific strategy
- calculation input authoring
- debugging and replanning
- returning one runtime action

The calculation backend owns:

- calculator-specific input readiness checks
- launch spec and resource resolution
- optional cache identity and storage policy
- sandbox additions and output retention policy
- calculator-specific accounting fallbacks

The scheduler owns:

- external job submission
- scheduler state queries
- cancellation
- scheduler-native CPU accounting
- monitor arm/disarm mechanics

The orchestrator owns:

- sandbox start/resume and file movement
- hook ordering across agent, backend, and scheduler
- runtime state, job records, and terminal reports
- CPU budget/resource guardrails
- monitor lifecycle

Do not move host-side side effects into the core agent.

## Runtime Layout

Host run directory:

```text
outputs/<run_id>/
  input_bundle/
  artifacts/
  simulation_directory/
  .atlas_monitor/
  config.yaml
```

Sandbox workspace:

```text
workspace/
  inputs/
  simulations/
  analysis_output/
  skills_scratch/
  state/
```

Submitted calculation jobs must live under:

```text
workspace/simulations/<run_label>/attempt_<N>/
```

## Runtime Actions

The core agent returns one structured action:

- `submit_jobs`
- `progress_update`
- `wait_for_jobs`
- `final_success`
- `escalate`
- `fatal_error`

The orchestrator validates job paths, resource caps, batch limits, and CPU-hour hard refusal. Calculator-specific input validation and cache policy are owned by the backend selected for each job from the configured catalog. Mixed-backend jobs share one run budget and ordinary batch/wait semantics. The host resolves resources and persists each job's backend, allocation and environment. Legacy single-backend runs remain supported. See `docs/atlas_contracts.md` for contract ownership.

## Monitor

The ATLAS monitor uses:

- `.atlas_monitor/control.json`
- `.atlas_monitor/monitor.log`
- `.atlas_monitor/restart.log`
- `.atlas_monitor/tick.lock`

`slurm.monitor_execution: sbatch` uses delayed self-rescheduling compute jobs; `cron_direct` retains the existing cron path for legacy configs. Both invoke:

```bash
python run_atlas.py <run_dir> monitor
```

In delayed mode the successor is queued under a scheduling lock, and terminal/stop conditions cancel queued successors. The monitor allocation must also support the resumed agent.

When a batch resume condition is met, the monitor closes the triggering batch and invokes:

```bash
python run_atlas.py <run_dir> restart
```

## Extending Methods

Add method knowledge as skills. A new method should usually require a new `skills/<method_name>/` directory, optional references, and focused tests under `test/atlas/`. Orchestrator changes are reserved for genuinely new external side effects.

Gaussian and xTB are independent CPU Python-driver backends. Native Gaussian frequency/IRC and thermochemistry helpers live in reusable skills, with scientific assessment owned by ATLAS. Source/config/skill fingerprints are retained in `execution_provenance.jsonl` at start and restart so uncommitted versions and protocol changes remain identifiable.

The existing `vasp_ase` Python-driver backend supports ASE/VASP and FairChem
v1/v2 MLIPs. Each configured instance chooses its calculator mode and runtime;
a run can enable this backend alongside native `vasp`. It requires an external
GPU scheduler that implements the selected runtime profile. UMA model construction and physical-evaluation
logging extend the existing calculator factory in `vasp-ase-references`.
Terminal resource summaries are derived from retained artifacts by
`atlas/orchestrator/accounting.py`, outside scientific decision policy.

When a model request fails, ATLAS retries it in the current process. If those
retries fail, the monitor can schedule a later attempt. ATLAS records this as
`agent_retry_pending`. Deterministic configuration errors and explicit agent
fatal actions remain terminal. Delayed SLURM monitoring retains its durable
wake-up and rearm behavior.

The SDK filesystem tool checks `view_image` paths against the workspace. The
wrapper reports a rejected path to the agent in the same turn. On Linux, the
SDK's local shell runs with the ATLAS account's file and network permissions.
The workspace path checks and `sandbox_network: false` do not restrict Linux
shell commands. Apply file and network restrictions at the OS or cluster level.
