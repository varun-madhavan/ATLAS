from __future__ import annotations

import os
import subprocess
from pathlib import Path, PurePosixPath
from unittest.mock import MagicMock

import pytest
import yaml

from atlas.calculation_backends import (
    get_calculation_backend,
    get_calculation_backends,
    merged_sandbox_context,
    select_calculation_backend,
)
from atlas.calculation_backends.types import LaunchSpec, ResourceRequest
from atlas.config import AtlasConfig, load_atlas_config
from atlas.core.schema import AtlasJobSpec, SubmitJobsAction
from atlas.orchestrator.monitor import finalize_terminal_jobs, tick_monitor
from atlas.orchestrator.runner import RecoverableActionError, handle_submit_jobs
from atlas.orchestrator.state import (
    initialize_run_layout,
    iter_job_records,
    read_job_batches,
    read_runtime_state,
    write_job_record,
)
from atlas.scheduler import JobScheduler
from atlas.scheduler.slurm import SlurmScheduler


def config_for(tmp_path, **overrides):
    return AtlasConfig.model_validate(
        {
            "run_id": "mixed",
            "inputs_dir": tmp_path / "inputs",
            "shared_cache_dir": tmp_path / "cache",
            "calculation_backends": ["gaussian", "xtb"],
            "gaussian": {
                "threads": 8,
                "modules": ["gaussian/G16_RevC01"],
                "conda_env": "molecular",
            },
            "xtb": {"threads": 2, "conda_env": "molecular"},
            "slurm": {"account": "test", "partition": "RM-shared", "memory": "120G"},
            "budget": {"total_cpu_hours": 100},
            **overrides,
        }
    )


def action_for(run_dir, mode="all_terminal", attempt=1):
    jobs = []
    for i, name in enumerate(["gaussian", "xtb"]):
        path = f"workspace/simulations/run_{i:03d}/attempt_{attempt}"
        folder = run_dir / "simulation_directory" / f"run_{i:03d}" / f"attempt_{attempt}"
        folder.mkdir(parents=True)
        (folder / "run_calculation.py").write_text("print('driver')\n")
        jobs.append(
            AtlasJobSpec(
                job_name=name,
                calculation_path=path,
                calculation_backend=name,
                group_id="reaction",
                time_limit="01:00:00",
            )
        )
    return SubmitJobsAction(batch_id="mixed", jobs=jobs, resume_mode=mode)


def scheduler_for():
    scheduler = MagicMock(spec=JobScheduler)
    scheduler.submit_job.side_effect = ["101", "102"]
    scheduler.get_actual_cpu_hours.return_value = None
    return scheduler


def test_catalog_validation_and_roundtrip(tmp_path):
    config = config_for(tmp_path)
    assert config.calculation_backend is None
    with pytest.raises(ValueError, match="explicitly"):
        get_calculation_backend(config)
    with pytest.raises(ValueError, match="unavailable"):
        config.resolve_calculation_backend("orca_ase")
    with pytest.raises(ValueError, match="conflicts"):
        config_for(tmp_path, calculation_backend="xtb")
    with pytest.raises(ValueError, match="unique"):
        config_for(tmp_path, calculation_backends=["xtb", "xtb"])
    with pytest.raises(ValueError, match="required"):
        config_for(tmp_path, xtb=None)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
    restored = load_atlas_config(path)
    assert restored.calculation_backends == ["gaussian", "xtb"]
    assert restored.calculation_backend is None


def test_legacy_singleton_normalization(tmp_path):
    config = config_for(tmp_path, calculation_backends=[], calculation_backend="xtb")
    assert config.calculation_backends == ["xtb"]
    assert get_calculation_backend(config).name == "xtb"
    assert (
        select_calculation_backend(config, get_calculation_backends(config), None).name
        == "xtb"
    )
    with pytest.raises(ValueError, match="explicitly"):
        config_for(tmp_path).resolve_calculation_backend(None)


def test_mixed_submission_persists_resources_and_job_local_environment(tmp_path):
    config = config_for(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "mixed", None, config.calculation_backends)
    action = action_for(run_dir)
    scheduler = scheduler_for()
    handle_submit_jobs(
        config, run_dir, action, scheduler, get_calculation_backends(config)
    )
    records = iter_job_records(run_dir)
    assert [
        (
            r.calculation_backend,
            r.ntasks_per_node,
            r.cpus_per_task,
            r.projected_cpu_hours,
        )
        for r in records
    ] == [
        ("gaussian", 1, 8, 8),
        ("xtb", 1, 2, 2),
    ]
    slurm = SlurmScheduler(config.slurm)
    for call, record in zip(scheduler.submit_job.call_args_list, records):
        resources, launch = call.kwargs["resources"], call.kwargs["launch"]
        assert launch.environment["OMP_NUM_THREADS"] == str(record.cpus_per_task)
        assert launch.conda_env == "molecular"
        cmd = slurm._build_sbatch_command(
            job=call.args[0],
            job_dir=call.args[1],
            submit_script=Path("submit.sh"),
            nodes=1,
            resources=resources,
        )
        assert f"--cpus-per-task={record.cpus_per_task}" in cmd
        assert not any(arg.startswith("--mem") for arg in cmd)
        assert record.details["resolved_launch"]["environment"] == launch.environment
    assert records[0].details["resolved_launch"]["modules"] == ["gaussian/G16_RevC01"]
    assert records[1].details["resolved_launch"]["modules"] == []
    assert (
        "OMP_NUM_THREADS"
        not in merged_sandbox_context(config, run_dir).environment_values
    )
    assert read_runtime_state(run_dir).calculation_backends == ["gaussian", "xtb"]


def test_invalid_mixed_selector_is_recoverable_before_mutations(tmp_path):
    config = config_for(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "mixed")
    action = action_for(run_dir)
    action.jobs[1].calculation_backend = None
    scheduler = scheduler_for()
    with pytest.raises(RecoverableActionError, match="explicitly"):
        handle_submit_jobs(
            config, run_dir, action, scheduler, get_calculation_backends(config)
        )
    assert not iter_job_records(run_dir)
    scheduler.submit_job.assert_not_called()


def test_budget_uses_each_jobs_resolved_cpu_width(tmp_path):
    config = config_for(
        tmp_path, budget={"total_cpu_hours": 6, "hard_refusal_multiplier": 1.5}
    )
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "mixed")
    scheduler = scheduler_for()
    with pytest.raises(RecoverableActionError, match="projected 10.0"):
        handle_submit_jobs(
            config,
            run_dir,
            action_for(run_dir),
            scheduler,
            get_calculation_backends(config),
        )
    scheduler.submit_job.assert_not_called()


@pytest.mark.parametrize(
    "mode,first_restarts", [("all_terminal", 0), ("any_terminal", 1)]
)
def test_mixed_batch_resume_and_finalization_use_recorded_backends(
    tmp_path, monkeypatch, mode, first_restarts
):
    config = config_for(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "mixed", None, config.calculation_backends)
    scheduler = scheduler_for()
    backends = get_calculation_backends(config)
    handle_submit_jobs(config, run_dir, action_for(run_dir, mode), scheduler, backends)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config.model_dump(mode="json")))
    stored = []
    for name, backend in backends.items():
        monkeypatch.setattr(
            backend,
            "store_successful_job",
            lambda *, record, **kw: stored.append(record.calculation_backend),
        )
    states = {"101": "COMPLETED", "102": "RUNNING"}
    scheduler.get_job_state.side_effect = states.get
    restarted = []
    monkeypatch.setattr(
        "atlas.orchestrator.monitor.restart_atlas",
        lambda *a: restarted.append(True) or 0,
    )
    tick_monitor(run_dir, tmp_path, scheduler=scheduler, backend=backends)
    assert len(restarted) == first_restarts
    assert stored == ["gaussian"]
    states["102"] = "COMPLETED"
    tick_monitor(run_dir, tmp_path, scheduler=scheduler, backend=backends)
    assert stored == ["gaussian", "xtb"]
    assert len(restarted) == 1
    assert read_runtime_state(run_dir).used_cpu_hours == 10
    assert all(r.resume_synced for r in iter_job_records(run_dir))
    # Re-finalizing/restarting cannot bill a job twice.
    finalize_terminal_jobs(
        run_dir, config, scheduler=scheduler, backend=get_calculation_backends(config)
    )
    assert read_runtime_state(run_dir).used_cpu_hours == 10


def test_ambiguous_old_job_identity_is_not_inferred(tmp_path):
    config = config_for(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "mixed")
    scheduler = scheduler_for()
    handle_submit_jobs(
        config,
        run_dir,
        action_for(run_dir),
        scheduler,
        get_calculation_backends(config),
    )
    record = iter_job_records(run_dir)[0]
    record.calculation_backend = None
    record.finalized = True
    write_job_record(run_dir, record)
    with pytest.raises(ValueError, match="explicitly"):
        finalize_terminal_jobs(
            run_dir,
            config,
            scheduler=scheduler,
            backend=get_calculation_backends(config),
        )


def test_molecular_retention_preserves_checkpoints_and_not_scratch(tmp_path):
    backend = get_calculation_backend(config_for(tmp_path), "gaussian")
    assert backend.should_retain_artifact(PurePosixPath("ts.chk"))
    assert backend.should_retain_artifact(PurePosixPath("ts.fchk"))
    assert not backend.should_retain_artifact(PurePosixPath("scratch/large.rwf"))


def test_slurm_exports_controller_credentials_only_to_monitor(tmp_path, monkeypatch):
    site = {
        "HOME": "/home/test", "PATH": "/site/bin", "MODULEPATH": "/site/modules",
        "LM_LICENSE_FILE": "27000@license", "CONDA_ENVS_PATH": "/site/envs",
        "SLURM_CONF": "/site/slurm.conf",
    }
    controller = {
        **site, "OPENAI_API_KEY": "test-key", "AGENTIC_TS_ENV_FILE": "/test/keys",
        "UNRELATED_TOKEN": "test-token", "SBATCH_EXPORT": "NONE",
    }
    monkeypatch.setattr(os, "environ", controller)
    submitted = []

    def fake_run(cmd, **kwargs):
        if cmd[0] == "squeue":
            return subprocess.CompletedProcess(cmd, 0, "", "")
        assert cmd[0] == "sbatch" and "--export=ALL" in cmd
        submitted.append(kwargs.get("env", os.environ).copy())
        return subprocess.CompletedProcess(cmd, 0, "Submitted batch job 700", "")

    monkeypatch.setattr("atlas.scheduler.slurm.subprocess.run", fake_run)
    scheduler = SlurmScheduler(config_for(tmp_path).slurm)
    job = action_for(tmp_path).jobs[0]
    scheduler.submit_job(
        job, tmp_path, nodes=1,
        resources=ResourceRequest(ntasks_per_node=1, time_limit=job.time_limit),
        launch=LaunchSpec(command=["g16"], environment={"OMP_NUM_THREADS": "8"}),
    )
    scheduler.submit_monitor_job(tmp_path, tmp_path, begin_minutes=30)

    assert submitted == [site, controller]
    script = (tmp_path / "atlas_submit_env.sh").read_text()
    assert "OMP_NUM_THREADS=8" in script
    assert "test-key" not in script and "/test/keys" not in script


def test_delayed_monitor_deduplicates_and_cancels_only_queued_successors(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("SBATCH_EXPORT", "NONE")
    config = config_for(tmp_path)
    config.slurm.monitor_execution = "sbatch"
    scheduler = SlurmScheduler(config.slurm)
    commands = []
    queued = []

    def fake_run(cmd, **kw):
        commands.append(cmd)
        if cmd[0] == "squeue":
            return subprocess.CompletedProcess(
                cmd, 0, "700 RUNNING\n" + "".join(f"{j} PENDING\n" for j in queued), ""
            )
        if cmd[0] == "sbatch":
            queued.append("701")
            return subprocess.CompletedProcess(cmd, 0, "Submitted batch job 701\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr("atlas.scheduler.slurm.subprocess.run", fake_run)
    scheduler.arm_monitor(tmp_path / "run", tmp_path, 30)
    scheduler.arm_monitor(tmp_path / "run", tmp_path, 30)
    submissions = [cmd for cmd in commands if cmd[0] == "sbatch"]
    assert len(submissions) == 1
    assert "--export=ALL" in submissions[0]
    assert "--begin=now+30minutes" in submissions[0]
    assert not any(arg.startswith("--mem") for arg in submissions[0])
    scheduler.disarm_monitor(tmp_path / "run")
    assert [cmd for cmd in commands if cmd[0] == "scancel"] == [["scancel", "701"]]


def test_delayed_tick_rearms_after_failed_restart(tmp_path, monkeypatch):
    config = config_for(tmp_path)
    config.slurm.monitor_execution = "sbatch"
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "mixed")
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config.model_dump(mode="json")))
    scheduler = scheduler_for()
    handle_submit_jobs(
        config,
        run_dir,
        action_for(run_dir),
        scheduler,
        get_calculation_backends(config),
    )
    scheduler.arm_monitor.reset_mock()
    scheduler.get_job_state.return_value = "COMPLETED"
    monkeypatch.setattr("atlas.orchestrator.monitor.restart_atlas", lambda *a: 1)
    assert (
        tick_monitor(
            run_dir,
            tmp_path,
            scheduler=scheduler,
            backend=get_calculation_backends(config),
        )
        == 1
    )
    assert scheduler.arm_monitor.call_count == 2
    assert read_job_batches(run_dir)[0].status == "open"


def test_running_jobs_reserve_the_shared_budget(tmp_path):
    config = config_for(
        tmp_path, budget={"total_cpu_hours": 10, "hard_refusal_multiplier": 1.5}
    )
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "mixed")
    action = action_for(run_dir)
    scheduler = scheduler_for()
    backends = get_calculation_backends(config)
    handle_submit_jobs(config, run_dir, action, scheduler, backends)
    action = action_for(run_dir, attempt=2)
    action.batch_id = "later_batch"
    with pytest.raises(RecoverableActionError, match="reserved 10.0"):
        handle_submit_jobs(config, run_dir, action, scheduler, backends)
    assert scheduler.submit_job.call_count == 2


def test_partial_mixed_submission_charges_no_unlaunched_work(tmp_path):
    config = config_for(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "mixed")
    scheduler = scheduler_for()
    scheduler.submit_job.side_effect = ["101", RuntimeError("queue rejected")]
    backends = get_calculation_backends(config)
    with pytest.raises(RecoverableActionError, match="partially submitted"):
        handle_submit_jobs(config, run_dir, action_for(run_dir), scheduler, backends)
    first, second = iter_job_records(run_dir)
    assert first.scheduler_job_id == "101" and not first.finalized
    assert second.state == "FAILED" and second.actual_cpu_hours == 0
    assert (
        second.resume_synced and second.details["accounting_source"] == "not_submitted"
    )
    scheduler.get_actual_cpu_hours.return_value = 1.25
    first.state, first.finalized = "COMPLETED", True
    write_job_record(run_dir, first)
    finalize_terminal_jobs(run_dir, config, scheduler=scheduler, backend=backends)
    assert read_runtime_state(run_dir).used_cpu_hours == 1.25


def test_mixed_cache_hooks_do_not_submit_or_charge_hit(tmp_path, monkeypatch):
    config = config_for(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "mixed")
    backends = get_calculation_backends(config)
    calls = []

    def restored(*, record, **kwargs):
        calls.append(record.calculation_backend)
        record.cache_hit, record.finalized, record.resume_synced = True, True, True
        record.actual_cpu_hours = 0.0
        record.state = "COMPLETED"
        return True

    monkeypatch.setattr(backends["xtb"], "try_restore_cache", restored)
    scheduler = scheduler_for()
    handle_submit_jobs(config, run_dir, action_for(run_dir), scheduler, backends)
    assert calls == ["xtb"] and scheduler.submit_job.call_count == 1
    gaussian, xtb = iter_job_records(run_dir)
    assert gaussian.scheduler_job_id == "101" and xtb.scheduler_job_id is None
    assert xtb.cache_hit and xtb.actual_cpu_hours == 0


def test_execution_provenance_detects_uncommitted_skill_changes(tmp_path):
    from atlas.orchestrator.state import append_execution_provenance
    import json

    config = config_for(tmp_path)
    config.skills_dir = tmp_path / "skills"
    config.skills_dir.mkdir()
    skill = config.skills_dir / "SKILL.md"
    skill.write_text("first")
    # Hidden credential-like files are outside the source fingerprint surface.
    (config.skills_dir / ".env").write_text("must not be read")
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "mixed")
    (run_dir / "config.yaml").write_text("run_id: mixed\n")
    append_execution_provenance(run_dir, config, "start")
    skill.write_text("second")
    append_execution_provenance(run_dir, config, "restart")
    records = [
        json.loads(line)
        for line in (run_dir / "artifacts/execution_provenance.jsonl")
        .read_text()
        .splitlines()
    ]
    assert records[0]["skills"]["tree_sha256"] != records[1]["skills"]["tree_sha256"]
    assert records[0]["config_sha256"] == records[1]["config_sha256"]
    assert set(records[0]["skills"]["files"]) == {"SKILL.md"}


@pytest.mark.parametrize("duration", ["-01:00:00", "00:00:00", "00:99:00", "00:00:99"])
def test_invalid_duration_cannot_bypass_compute_projection(duration):
    with pytest.raises(ValueError, match="time_limit"):
        AtlasJobSpec(
            job_name="x",
            calculation_path="workspace/simulations/run_1/attempt_1",
            group_id="r",
            time_limit=duration,
        )
    job = AtlasJobSpec(
        job_name="x",
        calculation_path="workspace/simulations/run_1/attempt_1",
        group_id="r",
        time_limit="90:00",
    )
    assert job.time_limit == "90:00"


def test_conflicting_backend_sandbox_additions_fail_explicitly(tmp_path, monkeypatch):
    from atlas.calculation_backends import BackendSandboxContext

    backends = get_calculation_backends(config_for(tmp_path))
    for name, backend in backends.items():
        monkeypatch.setattr(
            backend,
            "sandbox_context",
            lambda config, run_dir, value=name: BackendSandboxContext(
                environment_values={"ATLAS_COMMON_HINT": value}
            ),
        )
    monkeypatch.setattr(
        "atlas.calculation_backends.get_calculation_backends", lambda config: backends
    )
    with pytest.raises(ValueError, match="environment collision"):
        merged_sandbox_context(config_for(tmp_path), tmp_path)


def test_job_environment_applies_after_conda_activation(tmp_path):
    from dataclasses import replace
    import sys

    config = config_for(tmp_path)
    conda_sh = tmp_path / "conda.sh"
    conda_sh.write_text("conda() { export OMP_NUM_THREADS=99; return 0; }\n")
    config.slurm.conda_sh = str(conda_sh)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "mixed")
    action = action_for(run_dir)
    scheduler = scheduler_for()
    handle_submit_jobs(
        config, run_dir, action, scheduler, get_calculation_backends(config)
    )
    call = scheduler.submit_job.call_args_list[0]
    launch = replace(
        call.kwargs["launch"],
        modules=[],
        command=[
            sys.executable,
            "-c",
            "import os; print('THREADS=' + os.environ['OMP_NUM_THREADS'])",
        ],
    )
    SlurmScheduler(config.slurm)._render_submit_env(
        call.args[1],
        call.args[0],
        nodes=1,
        resources=call.kwargs["resources"],
        launch=launch,
    )
    script = Path(__file__).resolve().parents[2] / "atlas/references/submit.sh"
    result = subprocess.run(
        ["bash", str(script), str(call.args[1])],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.rstrip().endswith("THREADS=8")


def test_delayed_monitor_recovers_wakeup_after_trigger_was_closed(
    tmp_path, monkeypatch
):
    from atlas.orchestrator.state import write_runtime_state

    config = config_for(tmp_path)
    config.slurm.monitor_execution = "sbatch"
    run_dir = tmp_path / "run"
    state = initialize_run_layout(run_dir, "mixed")
    state.status, state.resume_pending = "jobs_active", True
    write_runtime_state(run_dir, state)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config.model_dump(mode="json")))
    scheduler = scheduler_for()
    restarted = []
    monkeypatch.setattr(
        "atlas.orchestrator.monitor.restart_atlas",
        lambda *args: restarted.append(True) or 0,
    )
    assert (
        tick_monitor(
            run_dir,
            tmp_path,
            scheduler=scheduler,
            backend=get_calculation_backends(config),
        )
        == 0
    )
    assert restarted == [True]
    assert not read_runtime_state(run_dir).resume_pending
    scheduler.arm_monitor.assert_called_once()


def test_finalization_recovers_cost_after_interrupted_aggregate_write(
    tmp_path, monkeypatch
):
    from atlas.orchestrator import monitor

    config = config_for(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "mixed")
    scheduler = scheduler_for()
    backends = get_calculation_backends(config)
    handle_submit_jobs(config, run_dir, action_for(run_dir), scheduler, backends)
    for record in iter_job_records(run_dir):
        record.finalized, record.state = True, "COMPLETED"
        write_job_record(run_dir, record)
    scheduler.get_actual_cpu_hours.return_value = 1.25
    original_write = monitor.write_runtime_state

    def interrupted(*args):
        raise OSError("interrupted aggregate write")

    monkeypatch.setattr(monitor, "write_runtime_state", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        finalize_terminal_jobs(run_dir, config, scheduler=scheduler, backend=backends)
    assert all(r.resume_synced for r in iter_job_records(run_dir))
    assert read_runtime_state(run_dir).used_cpu_hours == 0
    monkeypatch.setattr(monitor, "write_runtime_state", original_write)
    finalize_terminal_jobs(run_dir, config, scheduler=scheduler, backend=backends)
    assert read_runtime_state(run_dir).used_cpu_hours == 2.5
    assert scheduler.get_actual_cpu_hours.call_count == 2


@pytest.mark.parametrize("existing_batch", [False, True])
@pytest.mark.parametrize("alias", ["/.", "/nested"])
def test_mixed_jobs_cannot_share_or_overlap_an_unfinished_directory(
    tmp_path, existing_batch, alias
):
    config = config_for(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "mixed")
    scheduler = scheduler_for()
    backends = get_calculation_backends(config)
    action = action_for(run_dir)
    action.jobs[1].calculation_path = action.jobs[0].calculation_path + alias
    folder = run_dir / "simulation_directory" / Path(
        *PurePosixPath(action.jobs[1].calculation_path).parts[2:]
    )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run_calculation.py").write_text("print('driver')\n")
    if existing_batch:
        first = SubmitJobsAction(batch_id="first", jobs=[action.jobs[0]])
        handle_submit_jobs(config, run_dir, first, scheduler, backends)
        action = SubmitJobsAction(batch_id="second", jobs=[action.jobs[1]])
    with pytest.raises(RecoverableActionError, match="overlap"):
        handle_submit_jobs(config, run_dir, action, scheduler, backends)
    assert scheduler.submit_job.call_count == (1 if existing_batch else 0)
    assert len(iter_job_records(run_dir)) == (1 if existing_batch else 0)


def test_delayed_monitor_keeps_pending_agent_retry_armed(tmp_path, monkeypatch):
    from atlas.orchestrator.schema import AgentRetryState
    from atlas.orchestrator.state import write_runtime_state

    config = config_for(tmp_path)
    config.slurm.monitor_execution = "sbatch"
    run_dir = tmp_path / "run"
    state = initialize_run_layout(run_dir, "mixed", None, config.calculation_backends)
    state.status = "agent_retry_pending"
    state.agent_retry = AgentRetryState(attempt=1, last_failure_category="provider",
        last_error_type="APIError", last_error="temporary", scheduled_at="now")
    write_runtime_state(run_dir, state)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config.model_dump(mode="json")))
    scheduler = scheduler_for()
    monkeypatch.setattr("atlas.orchestrator.monitor.restart_atlas", lambda *a: 1)
    assert tick_monitor(run_dir, tmp_path, scheduler=scheduler, backend=get_calculation_backends(config)) == 1
    scheduler.arm_monitor.assert_called()
    scheduler.disarm_monitor.assert_not_called()
    assert read_runtime_state(run_dir).status == "agent_retry_pending"
