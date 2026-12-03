from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

from atlas.calculation_backends import get_calculation_backend
from atlas.calculation_backends.types import LaunchMode, LaunchSpec, ResourceRequest
from atlas.calculation_backends.vasp.cache import fingerprint_vasp_input_dir
from atlas.calculation_backends.vasp.inputs import validate_vasp_input_presence
from atlas.config import AtlasConfig
from atlas.core.schema import SubmitJobsAction
from atlas.orchestrator.monitor import (
    _wait_condition_status,
    finalize_terminal_jobs,
    restart_atlas,
    should_resume_any_batch,
    stop_monitor,
    tick_monitor,
)
from atlas.orchestrator.schema import (
    AgentRetryState,
    JobBatchRecord,
    JobRecord,
    JobWaitCondition,
)
from atlas.orchestrator.state import (
    append_job_batch,
    initialize_run_layout,
    monitor_dir,
    read_job_batches,
    read_job_record,
    read_monitor_control,
    read_runtime_state,
    write_job_record,
    write_monitor_control,
    write_runtime_state,
    write_terminal_report,
)
from atlas.scheduler import JobScheduler
from atlas.scheduler.slurm import SlurmScheduler
from atlas.utils.time import utc_now_iso


def make_config(tmp_path: Path, budget: float = 1000) -> AtlasConfig:
    return AtlasConfig.model_validate(
        {
            "run_id": "atlas_test",
            "inputs_dir": tmp_path / "inputs",
            "outputs_dir": tmp_path / "outputs",
            "shared_cache_dir": tmp_path / "cache",
            "calculation_backend": "vasp",
            "vasp": {"pseudopotential_library": tmp_path / "pseudos"},
            "skills_dir": tmp_path / "skills",
            "sandbox_network": False,
            "slurm": {
                "account": "acct",
                "partition": "RM",
                "modules": ["m1"],
                "memory": "1G",
            },
            "budget": {"total_cpu_hours": budget},
        }
    )


def make_mock_scheduler() -> JobScheduler:
    """Return a MagicMock that satisfies the JobScheduler interface."""
    scheduler = MagicMock(spec=JobScheduler)
    scheduler.get_job_state.return_value = None
    scheduler.get_actual_cpu_hours.return_value = None
    scheduler.cancel_job.return_value = MagicMock(failed_ids=[], message="")
    return scheduler


def write_minimal_vasp_inputs(job_dir: Path) -> None:
    job_dir.mkdir(parents=True, exist_ok=True)
    for name in ("INCAR", "KPOINTS", "POTCAR", "POSCAR"):
        (job_dir / name).write_text(f"{name}\n", encoding="utf-8")


def make_job_record(
    run_dir: Path, atlas_job_id: str, batch_id: str, state: str, finalized: bool
) -> JobRecord:
    now = utc_now_iso()
    return JobRecord(
        atlas_job_id=atlas_job_id,
        batch_id=batch_id,
        job_name=atlas_job_id,
        calculation_path="workspace/simulations/run_001_neb/attempt_1",
        host_job_dir=str(
            run_dir / "simulation_directory" / "run_001_neb" / "attempt_1"
        ),
        group_id="g1",
        nodes=1,
        ntasks_per_node=128,
        time_limit="00:10:00",
        projected_cpu_hours=1,
        state=state,
        finalized=finalized,
        created_at=now,
        updated_at=now,
    )


def test_validate_resource_caps_time_limit(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.resource_caps.max_time_limit = "02:00:00"

    base_job = {
        "job_name": "j",
        "calculation_path": "workspace/simulations/run_001_neb/attempt_1",
        "group_id": "g1",
    }
    from atlas.orchestrator.submission import validate_resource_caps
    from atlas.core.schema import AtlasJobSpec

    over_limit = AtlasJobSpec.model_validate({**base_job, "time_limit": "04:00:00"})
    try:
        validate_resource_caps(over_limit, config)
    except ValueError as exc:
        assert "time_limit" in str(exc)
    else:
        raise AssertionError("Expected ValueError for time_limit exceeding cap")

    under_limit = AtlasJobSpec.model_validate({**base_job, "time_limit": "01:00:00"})
    validate_resource_caps(under_limit, config)


def test_vasp_input_presence_validation(tmp_path: Path) -> None:
    job_dir = tmp_path / "job"
    write_minimal_vasp_inputs(job_dir)
    validate_vasp_input_presence(job_dir)
    (job_dir / "POTCAR").write_text("", encoding="utf-8")
    try:
        validate_vasp_input_presence(job_dir)
    except ValueError as exc:
        assert "POTCAR" in str(exc)
    else:
        raise AssertionError("empty POTCAR should fail validation")


def test_static_submit_command_and_env(tmp_path: Path) -> None:
    """Verify SlurmScheduler produces the expected sbatch command and env file."""
    config = make_config(tmp_path)
    job_dir = tmp_path / "job"
    write_minimal_vasp_inputs(job_dir)
    action = SubmitJobsAction.model_validate(
        {
            "batch_id": "b1",
            "jobs": [
                {
                    "job_name": "job1",
                    "calculation_path": "workspace/simulations/run_001_neb/attempt_1",
                    "group_id": "g1",
                    "time_limit": "01:00:00",
                }
            ],
        }
    )
    scheduler = SlurmScheduler(config.slurm)

    # Dry-run submit so sbatch isn't actually called; env file still written.
    result = scheduler.submit_job(
        action.jobs[0],
        job_dir,
        nodes=1,
        resources=ResourceRequest(ntasks_per_node=128, time_limit="01:00:00"),
        launch=LaunchSpec(command=["vasp_std"], mode=LaunchMode.MPI),
        dry_run=True,
    )
    assert result is None

    env_text = (job_dir / "atlas_submit_env.sh").read_text(encoding="utf-8")
    assert "ATLAS_COMMAND=(vasp_std)" in env_text
    assert "ATLAS_LAUNCH_MODE='mpi'" in env_text
    assert "ATLAS_JOB_NAME='job1'" in env_text
    assert "ATLAS_REQUESTED_NTASKS_PER_NODE='128'" in env_text

    # Verify _build_sbatch_command output directly.
    cmd = scheduler._build_sbatch_command(
        job=action.jobs[0],
        job_dir=job_dir,
        submit_script=tmp_path / "submit.sh",
        nodes=1,
        resources=ResourceRequest(ntasks_per_node=128, time_limit="01:00:00"),
    )
    assert cmd[0] == "sbatch"
    assert "--account=acct" in cmd
    assert "--partition=RM" in cmd
    assert str(tmp_path / "submit.sh") in cmd


def test_cache_fingerprint_excludes_potcar(tmp_path: Path) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    write_minimal_vasp_inputs(left)
    write_minimal_vasp_inputs(right)
    (left / "POTCAR").write_text("A\n", encoding="utf-8")
    (right / "POTCAR").write_text("B\n", encoding="utf-8")
    assert fingerprint_vasp_input_dir(left) == fingerprint_vasp_input_dir(right)


def test_any_and_all_terminal_resume_modes(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")
    append_job_batch(
        run_dir,
        JobBatchRecord(
            batch_id="b1",
            resume_mode="any_terminal",
            job_ids=["j1", "j2"],
            created_at=utc_now_iso(),
        ),
    )
    write_job_record(run_dir, make_job_record(run_dir, "j1", "b1", "COMPLETED", True))
    write_job_record(run_dir, make_job_record(run_dir, "j2", "b1", "RUNNING", False))
    assert should_resume_any_batch(
        run_dir, [make_job_record(run_dir, "j1", "b1", "COMPLETED", True)]
    )


def test_wait_condition_any_and_all_terminal_modes(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    state = initialize_run_layout(run_dir, "r1")
    records = [
        make_job_record(run_dir, "j1", "b1", "COMPLETED", True),
        make_job_record(run_dir, "j2", "b1", "RUNNING", False),
    ]
    state.wait_condition = JobWaitCondition(
        job_ids=["j1", "j2"],
        resume_mode="any_terminal",
        message="Wake after the first result.",
        created_at=utc_now_iso(),
    )

    assert _wait_condition_status(state, records)[0] is True
    state.wait_condition.resume_mode = "all_terminal"
    assert _wait_condition_status(state, records)[0] is False
    state.wait_condition.job_ids = ["missing"]
    ready, reason = _wait_condition_status(state, records)
    assert ready is True
    assert reason is not None
    assert "missing" in reason


def test_tick_monitor_resumes_wait_from_closed_batch(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    state = initialize_run_layout(run_dir, "r1")
    state.wait_condition = JobWaitCondition(
        job_ids=["j1"],
        resume_mode="all_terminal",
        message="Wait for the remaining job from a closed batch.",
        created_at=utc_now_iso(),
    )
    write_runtime_state(run_dir, state)
    append_job_batch(
        run_dir,
        JobBatchRecord(
            batch_id="closed_batch",
            resume_mode="any_terminal",
            job_ids=["j1"],
            created_at=utc_now_iso(),
            status="closed",
        ),
    )
    record = make_job_record(run_dir, "j1", "closed_batch", "COMPLETED", True)
    record.resume_synced = True
    write_job_record(run_dir, record)
    restart_calls: list[str] = []

    def fake_restart(rd, proj):
        assert read_runtime_state(rd).wait_condition is None
        restart_calls.append("called")
        return 0

    config = make_config(tmp_path)
    with (
        patch("atlas.orchestrator.monitor.restart_atlas", fake_restart),
        patch("atlas.orchestrator.monitor.load_atlas_config", return_value=config),
    ):
        rc = tick_monitor(
            run_dir,
            tmp_path / "project",
            scheduler=make_mock_scheduler(),
            backend=get_calculation_backend(config),
        )

    assert rc == 0
    assert restart_calls == ["called"]
    assert read_runtime_state(run_dir).wait_condition is None


def test_tick_monitor_leaves_unsatisfied_wait_paused(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    state = initialize_run_layout(run_dir, "r1")
    state.wait_condition = JobWaitCondition(
        job_ids=["j1"],
        resume_mode="all_terminal",
        message="Wait for the running job.",
        created_at=utc_now_iso(),
    )
    write_runtime_state(run_dir, state)
    write_job_record(run_dir, make_job_record(run_dir, "j1", "b1", "RUNNING", False))
    scheduler = make_mock_scheduler()
    scheduler.get_job_state.return_value = "RUNNING"
    restart_calls: list[str] = []
    config = make_config(tmp_path)

    with (
        patch(
            "atlas.orchestrator.monitor.restart_atlas",
            lambda rd, proj: restart_calls.append("called") or 0,
        ),
        patch("atlas.orchestrator.monitor.load_atlas_config", return_value=config),
    ):
        rc = tick_monitor(
            run_dir,
            tmp_path / "project",
            scheduler=scheduler,
            backend=get_calculation_backend(config),
        )

    assert rc == 0
    assert restart_calls == []
    assert read_runtime_state(run_dir).wait_condition is not None


def test_tick_monitor_restarts_pending_agent_without_active_jobs(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    state = initialize_run_layout(run_dir, "r1")
    state.status = "agent_retry_pending"
    state.agent_retry = AgentRetryState(
        attempt=1,
        last_failure_category="output_limit",
        last_error_type="ModelBehaviorError",
        last_error="reason=max_output_tokens",
        scheduled_at=utc_now_iso(),
    )
    write_runtime_state(run_dir, state)
    restart_calls: list[str] = []
    config = make_config(tmp_path)

    with (
        patch(
            "atlas.orchestrator.monitor.restart_atlas",
            lambda rd, proj: restart_calls.append("called") or 0,
        ),
        patch("atlas.orchestrator.monitor.load_atlas_config", return_value=config),
    ):
        rc = tick_monitor(
            run_dir,
            tmp_path / "project",
            scheduler=make_mock_scheduler(),
            backend=get_calculation_backend(config),
        )

    assert rc == 0
    assert restart_calls == ["called"]


def test_tick_monitor_coalesces_batch_and_wait_restart(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    state = initialize_run_layout(run_dir, "r1")
    state.wait_condition = JobWaitCondition(
        job_ids=["j1"],
        resume_mode="all_terminal",
        message="Wait for the submitted batch.",
        created_at=utc_now_iso(),
    )
    write_runtime_state(run_dir, state)
    append_job_batch(
        run_dir,
        JobBatchRecord(
            batch_id="b1",
            resume_mode="all_terminal",
            job_ids=["j1"],
            created_at=utc_now_iso(),
        ),
    )
    record = make_job_record(run_dir, "j1", "b1", "COMPLETED", True)
    record.resume_synced = True
    write_job_record(run_dir, record)
    restart_calls: list[str] = []

    def fake_restart(rd, proj):
        restart_calls.append("called")
        return 0

    config = make_config(tmp_path)
    with (
        patch("atlas.orchestrator.monitor.restart_atlas", fake_restart),
        patch("atlas.orchestrator.monitor.load_atlas_config", return_value=config),
    ):
        rc = tick_monitor(
            run_dir,
            tmp_path / "project",
            scheduler=make_mock_scheduler(),
            backend=get_calculation_backend(config),
        )

    assert rc == 0
    assert restart_calls == ["called"]
    assert read_runtime_state(run_dir).wait_condition is None
    batches = {batch.batch_id: batch for batch in read_job_batches(run_dir)}
    assert batches["b1"].status == "closed"


def test_finalize_terminal_jobs_accounts_syncs_and_caches_once(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")
    record = make_job_record(run_dir, "j1", "b1", "COMPLETED", True)
    job_dir = Path(record.host_job_dir)
    write_minimal_vasp_inputs(job_dir)
    (job_dir / "OUTCAR").write_text("done\n", encoding="utf-8")
    (job_dir / "WAVECAR").write_text("large\n", encoding="utf-8")
    record.cache_key = f"vasp:{fingerprint_vasp_input_dir(job_dir)}"
    write_job_record(run_dir, record)

    scheduler = make_mock_scheduler()
    scheduler.get_actual_cpu_hours.return_value = None  # triggers projected fallback

    finalize_terminal_jobs(
        run_dir,
        config,
        scheduler=scheduler,
        backend=get_calculation_backend(config),
    )
    finalized = read_job_record(run_dir, "j1")
    cache_key = f"vasp:{fingerprint_vasp_input_dir(job_dir)}"
    db_path = config.shared_cache_dir / "cache.sqlite"
    assert db_path.exists()

    import sqlite3
    import zlib

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    entry_row = conn.execute(
        "SELECT * FROM cache_entries WHERE cache_key = ?", (cache_key,)
    ).fetchone()
    assert entry_row is not None
    outcar_row = conn.execute(
        "SELECT * FROM cache_files WHERE cache_key = ? AND relative_path = 'OUTCAR'",
        (cache_key,),
    ).fetchone()
    assert outcar_row is not None
    assert zlib.decompress(outcar_row["compressed_content"]).decode("utf-8") == "done\n"
    potcar_row = conn.execute(
        "SELECT * FROM cache_files WHERE cache_key = ? AND relative_path = 'POTCAR'",
        (cache_key,),
    ).fetchone()
    assert potcar_row is None
    wavecar_row = conn.execute(
        "SELECT * FROM cache_files WHERE cache_key = ? AND relative_path = 'WAVECAR'",
        (cache_key,),
    ).fetchone()
    assert wavecar_row is None
    conn.close()

    assert finalized.resume_synced is True
    assert finalized.details["synced_outputs"] == [
        "INCAR",
        "KPOINTS",
        "OUTCAR",
        "POSCAR",
    ]
    # actual_cpu_hours falls back to projected (1.0) when get_actual_cpu_hours returns None
    assert read_runtime_state(run_dir).used_cpu_hours == 1

    # Second call is idempotent — CPU hours must not double-count.
    finalize_terminal_jobs(
        run_dir,
        config,
        scheduler=scheduler,
        backend=get_calculation_backend(config),
    )
    assert read_runtime_state(run_dir).used_cpu_hours == 1


def test_finalize_terminal_jobs_skips_cpu_and_store_for_cache_hits(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")
    record = make_job_record(run_dir, "j1", "b1", "COMPLETED", True)
    record.cache_hit = True
    job_dir = Path(record.host_job_dir)
    write_minimal_vasp_inputs(job_dir)
    (job_dir / "OUTCAR").write_text("cached\n", encoding="utf-8")
    write_job_record(run_dir, record)

    scheduler = make_mock_scheduler()
    finalize_terminal_jobs(
        run_dir,
        config,
        scheduler=scheduler,
        backend=get_calculation_backend(config),
    )

    assert read_runtime_state(run_dir).used_cpu_hours == 0
    assert read_job_record(run_dir, "j1").resume_synced is True

    db_path = config.shared_cache_dir / "cache.sqlite"
    assert not db_path.exists()


def test_restart_atlas_uses_persisted_python(monkeypatch, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")
    orchestrator_python = tmp_path / "env" / "bin" / "python"
    sandbox_python = tmp_path / "sandbox" / "bin" / "python"
    config = make_config(tmp_path)
    config.orchestrator_python = orchestrator_python
    config.sandbox_python = sandbox_python
    (run_dir / "config.yaml").write_text(
        json.dumps(config.model_dump(mode="json")), encoding="utf-8"
    )
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr("atlas.orchestrator.monitor.subprocess.run", fake_run)

    assert restart_atlas(run_dir, tmp_path / "project") == 0
    assert captured["cmd"][0] == str(orchestrator_python)
    assert captured["cmd"][1] == str(tmp_path / "project" / "run_atlas.py")
    assert captured["env"]["OPENAI_AGENTS_PYTHON"] == str(sandbox_python)
    assert "Command:" in (monitor_dir(run_dir) / "restart.log").read_text(
        encoding="utf-8"
    )


def test_terminal_report_generation(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")
    report = write_terminal_report(run_dir, "r1", "succeeded", {"ok": True})
    assert report.exists()
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["total_actual_cpu_hours"] == 0.0
    assert read_runtime_state(run_dir).status == "succeeded"


def test_terminal_report_includes_used_cpu_hours(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    state = initialize_run_layout(run_dir, "r1")
    state.used_cpu_hours = 12.5
    write_runtime_state(run_dir, state)
    report = write_terminal_report(run_dir, "r1", "succeeded", {"ok": True})
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["total_actual_cpu_hours"] == 12.5


def test_terminal_report_includes_api_spend(tmp_path: Path) -> None:
    """write_terminal_report recomputes USD from token counts and the pricing snapshot."""
    from atlas.orchestrator.schema import ModelUsage

    run_dir = tmp_path / "run"
    state = initialize_run_layout(run_dir, "r1")

    # Inject known token usage for a specific model
    state.per_model_token_usage = {
        "gpt-test-model": ModelUsage(
            input_tokens=1_000,
            output_tokens=500,
            cached_tokens=200,
            reasoning_tokens=175,
        )
    }
    write_runtime_state(run_dir, state)

    # Write a minimal pricing snapshot so load_cached_pricing returns known rates
    pricing_data = {
        "gpt-test-model": {
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 4e-6,
            "cache_read_input_token_cost": 0.25e-6,
        }
    }
    (run_dir / "artifacts" / "pricing_snapshot.json").write_text(
        json.dumps(pricing_data), encoding="utf-8"
    )

    report = write_terminal_report(run_dir, "r1", "succeeded", {"ok": True})
    payload = json.loads(report.read_text(encoding="utf-8"))

    # Expected: 800 non-cached input * 1e-6 + 200 cached * 0.25e-6 + 500 output * 4e-6
    expected_usd = 800 * 1e-6 + 200 * 0.25e-6 + 500 * 4e-6
    assert abs(payload["total_api_spend_usd"] - expected_usd) < 1e-12
    assert payload["total_input_tokens"] == 1_000
    assert payload["total_output_tokens"] == 500
    assert payload["total_cached_tokens"] == 200
    assert payload["total_reasoning_tokens"] == 175


def test_terminal_report_api_spend_zero_when_no_usage(tmp_path: Path) -> None:
    """With no token usage recorded, all spend fields are zero."""
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")

    report = write_terminal_report(run_dir, "r1", "succeeded", {"ok": True})
    payload = json.loads(report.read_text(encoding="utf-8"))

    assert payload["total_api_spend_usd"] == 0.0
    assert payload["total_input_tokens"] == 0
    assert payload["total_output_tokens"] == 0
    assert payload["total_cached_tokens"] == 0
    assert payload["total_reasoning_tokens"] == 0


def test_stop_monitor_updates_state(monkeypatch, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")
    scheduler = make_mock_scheduler()

    stop_monitor(run_dir, reason="test_stop", scheduler=scheduler)

    control = read_monitor_control(run_dir)
    assert control.stop_requested is True
    assert control.reason == "test_stop"
    assert read_runtime_state(run_dir).status == "stopped"
    scheduler.disarm_monitor.assert_called_once_with(run_dir)


def test_tick_monitor_removes_scheduler_entry_on_stop_requested(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")
    write_monitor_control(run_dir, stop_requested=True, reason="user_requested")

    scheduler = make_mock_scheduler()

    with patch(
        "atlas.orchestrator.monitor.load_atlas_config",
        return_value=make_config(tmp_path),
    ):
        rc = tick_monitor(
            run_dir,
            tmp_path / "project",
            scheduler=scheduler,
            backend=get_calculation_backend(make_config(tmp_path)),
        )

    assert rc == 0
    scheduler.disarm_monitor.assert_called_once_with(run_dir)


def test_tick_monitor_closes_batch_before_restart_even_on_failure(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")
    write_monitor_control(run_dir, stop_requested=False, reason="armed")

    append_job_batch(
        run_dir,
        JobBatchRecord(
            batch_id="b1",
            resume_mode="all_terminal",
            job_ids=["j1"],
            created_at=utc_now_iso(),
        ),
    )
    write_job_record(run_dir, make_job_record(run_dir, "j1", "b1", "COMPLETED", True))

    batch_was_closed_at_call_time: list[bool] = []

    def fake_restart(rd, proj):
        batches = read_job_batches(rd)
        batch_was_closed_at_call_time.append(
            any(b.batch_id == "b1" and b.status == "closed" for b in batches)
        )
        return 1

    scheduler = make_mock_scheduler()
    scheduler.get_job_state.return_value = "COMPLETED"

    with (
        patch("atlas.orchestrator.monitor.restart_atlas", fake_restart),
        patch(
            "atlas.orchestrator.monitor.load_atlas_config",
            return_value=make_config(tmp_path),
        ),
    ):
        rc = tick_monitor(
            run_dir,
            tmp_path / "project",
            scheduler=scheduler,
            backend=get_calculation_backend(make_config(tmp_path)),
        )

    assert rc == 1
    assert batch_was_closed_at_call_time == [True]
    batches = read_job_batches(run_dir)
    assert all(b.status == "closed" for b in batches if b.batch_id == "b1")


def test_tick_monitor_no_spurious_restart_when_newer_batch_active(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")
    write_monitor_control(run_dir, stop_requested=False, reason="armed")

    append_job_batch(
        run_dir,
        JobBatchRecord(
            batch_id="batch_a",
            resume_mode="all_terminal",
            job_ids=["j1"],
            created_at=utc_now_iso(),
        ),
    )
    record_j1 = make_job_record(run_dir, "j1", "batch_a", "COMPLETED", True)
    record_j1.resume_synced = True
    write_job_record(run_dir, record_j1)

    append_job_batch(
        run_dir,
        JobBatchRecord(
            batch_id="batch_b",
            resume_mode="all_terminal",
            job_ids=["j2"],
            created_at=utc_now_iso(),
        ),
    )
    write_job_record(
        run_dir, make_job_record(run_dir, "j2", "batch_b", "RUNNING", False)
    )

    restart_calls: list[str] = []

    def fake_restart(rd, proj):
        restart_calls.append("called")
        return 0

    scheduler = make_mock_scheduler()
    scheduler.get_job_state.return_value = "RUNNING"

    with (
        patch("atlas.orchestrator.monitor.restart_atlas", fake_restart),
        patch(
            "atlas.orchestrator.monitor.load_atlas_config",
            return_value=make_config(tmp_path),
        ),
    ):
        rc = tick_monitor(
            run_dir,
            tmp_path / "project",
            scheduler=scheduler,
            backend=get_calculation_backend(make_config(tmp_path)),
        )

    assert rc == 0
    assert len(restart_calls) == 1
    batches = {b.batch_id: b for b in read_job_batches(run_dir)}
    assert batches["batch_a"].status == "closed"
    assert batches["batch_b"].status == "open"


def test_atlas_fingerprint_ignores_incar_system_but_respects_physical_tags(
    tmp_path: Path,
) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    write_minimal_vasp_inputs(left)
    write_minimal_vasp_inputs(right)

    (left / "INCAR").write_text(
        "SYSTEM = run_alpha\nENCUT = 400\nEDIFFG = -0.05\n", encoding="utf-8"
    )
    (right / "INCAR").write_text(
        "SYSTEM = run_beta\nENCUT = 400\nEDIFFG = -0.05\n", encoding="utf-8"
    )

    assert fingerprint_vasp_input_dir(left) == fingerprint_vasp_input_dir(right)

    (right / "INCAR").write_text(
        "SYSTEM = run_beta\nENCUT = 450\nEDIFFG = -0.05\n", encoding="utf-8"
    )
    assert fingerprint_vasp_input_dir(left) != fingerprint_vasp_input_dir(right)


def test_atlas_fingerprint_tolerates_small_dipol_jitter(tmp_path: Path) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    write_minimal_vasp_inputs(left)
    write_minimal_vasp_inputs(right)

    (left / "INCAR").write_text(
        "ENCUT = 450\nDIPOL = 0.5199806585149123 0.5491357584988719 0.2966382230275197\n",
        encoding="utf-8",
    )
    (right / "INCAR").write_text(
        "ENCUT = 450\nDIPOL = 0.5200575978627852 0.5490452547424162 0.29658049363045896\n",
        encoding="utf-8",
    )

    assert fingerprint_vasp_input_dir(left) == fingerprint_vasp_input_dir(right)

    (right / "INCAR").write_text(
        "ENCUT = 450\nDIPOL = 0.5221 0.5490 0.2966\n", encoding="utf-8"
    )
    assert fingerprint_vasp_input_dir(left) != fingerprint_vasp_input_dir(right)


def test_atlas_fingerprint_normalizes_booleans_and_spacing(tmp_path: Path) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    write_minimal_vasp_inputs(left)
    write_minimal_vasp_inputs(right)

    (left / "INCAR").write_text(
        "  LREAL   =   T  \n  LASPH = .TRUE.\n", encoding="utf-8"
    )
    (right / "INCAR").write_text("LREAL = .TRUE.\nLASPH = TRUE\n", encoding="utf-8")

    assert fingerprint_vasp_input_dir(left) == fingerprint_vasp_input_dir(right)


def test_atlas_fingerprint_ignores_kpoints_comments_and_spacing(tmp_path: Path) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    write_minimal_vasp_inputs(left)
    write_minimal_vasp_inputs(right)

    (left / "KPOINTS").write_text(
        "Automatic mesh\n0\nGamma\n4 4 1\n0 0 0\n", encoding="utf-8"
    )
    (right / "KPOINTS").write_text(
        "Equivalent mesh with comments\n"
        "  0   # automatic generation\n"
        "gamma\n"
        "4   4   1      ! mesh\n"
        "0.0 0.0 0.0\n",
        encoding="utf-8",
    )

    assert fingerprint_vasp_input_dir(left) == fingerprint_vasp_input_dir(right)


def test_atlas_fingerprint_respects_kpoints_mesh_changes(tmp_path: Path) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    write_minimal_vasp_inputs(left)
    write_minimal_vasp_inputs(right)

    (left / "KPOINTS").write_text(
        "Automatic mesh\n0\nGamma\n4 4 1\n0 0 0\n", encoding="utf-8"
    )
    (right / "KPOINTS").write_text(
        "Automatic mesh\n0\nGamma\n5 4 1\n0 0 0\n", encoding="utf-8"
    )

    assert fingerprint_vasp_input_dir(left) != fingerprint_vasp_input_dir(right)
