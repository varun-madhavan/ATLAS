# Extend ATLAS

Run the examples below from the repository root. The calculator builds a launch command. The scheduler submits that command and tracks the job. A skill tells the agent how to perform a scientific task with the available calculators.

## Add a calculator

For a small example, add ASE's effective medium theory calculator (EMT) to a local checkout. EMT can evaluate copper without an external executable. The example uses the same Python driver interface as [the xTB backend](../atlas/calculation_backends/molecular.py).

1. In [atlas/config.py](../atlas/config.py), add `"emt"` to `BackendName` and add `emt: MolecularDriverConfig | None = None` to `AtlasConfig`. The field name must match the backend name.
2. Add this class to [atlas/calculation_backends/molecular.py](../atlas/calculation_backends/molecular.py). The parent class checks for a nonempty driver, sets the thread limits, and builds the launch command. EMT needs no extra environment variables.

```python
class EmtBackend(MolecularDriverBackend):
    name = "emt"

    def calculator_environment(self) -> dict[str, str]:
        return {}
```

3. Import `EmtBackend` in [atlas/calculation_backends/__init__.py](../atlas/calculation_backends/__init__.py). Add the case below inside `get_calculation_backend`, before the unknown-backend error.

```python
    if name == "emt":
        return EmtBackend(config.emt)
```

4. In a copy of the quickstart config, replace the calculator selection and its settings with this block. Keep the SLURM settings.

```yaml
calculation_backend: emt
emt:
  threads: 1
```

5. Save the config as `examples/quickstart/emt.yaml`. Check the factory from the repository root.

```bash
python - <<'PYTHON'
from atlas.calculation_backends import get_calculation_backend
from atlas.config import load_atlas_config

backend = get_calculation_backend(load_atlas_config("examples/quickstart/emt.yaml"))
print(type(backend).__name__, backend.config.threads)
PYTHON
```

The expected output is `EmtBackend 1`. For a calculation on bulk copper, save this short driver as `run_calculation.py` in an attempt directory. Run it locally with Python to check the energy before using the queue.

```python
from ase.build import bulk
from ase.calculators.emt import EMT

atoms = bulk("Cu", a=3.6)
atoms.calc = EMT()
print(atoms.get_potential_energy(), "eV")
```

The quickstart config in this example checks registration only. For a scientific run, use endpoints and instructions appropriate for the calculator.

For a native executable, subclass [CalculationBackend](../atlas/calculation_backends/base.py) directly. Implement `prepare_for_submission(job, job_dir, config)`. Check the input files and raise `CalculationBackendValidationError` if the agent can correct a missing or invalid input. Return a [PreparedCalculation](../atlas/calculation_backends/types.py) with the backend name, requested resources, and command. Add a skill or reference if the agent needs instructions for writing inputs or reading outputs.

For a run that uses several calculators, set `calculation_backends` to a list, supply settings for each one, and select the backend on each job. The catalog test submits the shipped xTB and Gaussian backends to a simulated queue and checks the saved launch environment for each job.

```bash
python -m pytest -q test/atlas/test_multi_backend.py::test_mixed_submission_persists_resources_and_job_local_environment
```

## Add a scheduler

See [SlurmScheduler](../atlas/scheduler/slurm.py) for a complete scheduler implementation. Its `submit_job` method submits the calculator command with the requested resources and returns the job ID from `sbatch`. Its `get_job_state` method checks the queue and falls back to accounting records after the job leaves it.

1. Implement [JobScheduler](../atlas/scheduler/base.py) under `atlas/scheduler/`. Implement submission, state lookup, cancellation, accounting, and both monitor hooks. A dry submission must return `None` and skip the queue call. For accounting, return `None` when no measurement exists.
2. Add the scheduler name to `AtlasConfig.scheduler_type` and define its settings in [atlas/config.py](../atlas/config.py). Validate the settings and supported calculator combinations. Set `poll_minutes` and `cpus_per_task` for the new scheduler. If it uses a different accounting unit, handle that unit in [the accounting report](../atlas/orchestrator/accounting.py).
3. Register the constructor in [get_scheduler](../atlas/scheduler/__init__.py). Put queue commands, native state mapping, and monitor setup in the scheduler class. The monitor calls the same scheduler again after a restart, so persist any state it needs across processes.

If your site runs SLURM, you can reuse its submission and monitor code. For example, the class below treats the SLURM `REQUEUED` state as pending.

```python
from atlas.scheduler.base import JobState
from atlas.scheduler.slurm import SlurmScheduler


class RequeueSlurmScheduler(SlurmScheduler):
    def get_job_state(self, scheduler_job_id: str) -> str | None:
        state = super().get_job_state(scheduler_job_id)
        return JobState.PENDING.value if state == "REQUEUED" else state
```

Save the class in `atlas/scheduler/requeue_slurm.py`. Add `map_requeued_to_pending: bool = False` to `SlurmConfig`. Import the class in `atlas/scheduler/__init__.py` and replace the existing SLURM factory case with the following code.

```python
    if config.scheduler_type == "slurm":
        if config.slurm.map_requeued_to_pending:
            return RequeueSlurmScheduler(config.slurm)
        return SlurmScheduler(config.slurm)
```

Set `map_requeued_to_pending: true` in the `slurm` section of your local config. To check selection, call `get_scheduler(config)` from `atlas.scheduler`. Its type should be `RequeueSlurmScheduler`. The selector stays `slurm` because this adapter uses the same queue, resource accounting, and monitor.

The SLURM submission tests check the job ID and the command passed to the queue. They also check that dry submissions skip the queue call.

```bash
python -m pytest -q test/atlas/test_scheduler.py::test_submit_job_calls_sbatch_and_returns_job_id test/atlas/test_scheduler.py::test_submit_job_dry_run_returns_none
```

## Add a workflow skill

Create a directory directly under the configured `skills_dir`. Give the directory and the skill the same name. For example, put the following text in `skills/check-endpoint-order/SKILL.md` to teach the agent an input check.

```markdown
---
name: check-endpoint-order
description: Check atom counts and element order before interpolating two endpoints.
---

Read both endpoint structures with ASE. Compare their atom counts and ordered
lists of chemical symbols. If either check fails, report the first difference
and ask for a verified atom mapping before interpolating the structures.
Matching symbols alone cannot distinguish two atoms of the same element.
```

The agent sees the name and description at startup. It loads the full skill when it needs the instructions. Put longer scripts or templates in the skill directory and refer to them by relative path. The [transition-state connectivity skill](../skills/transition-state-connectivity/SKILL.md) shows how to organize references for several calculators.

Run this check from the repository root after you add the skill.

```bash
python - <<'PY'
from pathlib import Path
from agents.sandbox.entries import LocalDir
from agents.sandbox.workspace_paths import SandboxPathGrant
from atlas.core.skills import RecoverableLocalDirLazySkillSource

root = Path("skills").resolve()
source = RecoverableLocalDirLazySkillSource(source=LocalDir(src=str(root)))
skills = source.list_skill_metadata(
    skills_path=".agents/skills",
    source_grants=(SandboxPathGrant(path=str(root), read_only=True),),
)
print(next(skill.description for skill in skills if skill.name == "check-endpoint-order"))
PY
```

The command should print the description from the new file. To exercise the skill in a live run, add `extra_instructions: "Use $check-endpoint-order before interpolating the endpoints."` to a run config. Inspect the saved agent iteration for the skill load and the atom-order check.
