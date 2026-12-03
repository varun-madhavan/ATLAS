"""Tests for atlas.scheduler — SlurmScheduler and the get_scheduler factory."""

from __future__ import annotations

import fcntl
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest

from atlas.calculation_backends.types import LaunchMode, LaunchSpec, ResourceRequest
from atlas.calculation_backends.vasp.backend import VaspBackend
from atlas.config import AtlasConfig, BrevConfig, SlurmConfig
from atlas.scheduler import (
    ACTIVE_STATES,
    SUCCESS_STATES,
    TERMINAL_FAILURE_STATES,
    TERMINAL_STATES,
    JobScheduler,
    JobState,
    get_scheduler,
)
from atlas.scheduler._cron import (
    build_monitor_cron_line as _build_monitor_cron_line,
    cron_schedule_for_minutes as _cron_schedule_for_minutes,
    monitor_id as _monitor_id,
    read_crontab_lines as _read_crontab_lines,
    write_crontab_lines as _write_crontab_lines,
)
from atlas.scheduler.slurm import SlurmScheduler


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_slurm_config(**overrides) -> SlurmConfig:
    defaults = {
        "account": "test_account",
        "partition": "RM",
        "modules": ["vasp/6.4"],
        "mpi_launcher": "mpirun",
        "cpus_per_task": 1,
        "conda_env": "base",
        "conda_sh": "/opt/example/miniconda3/etc/profile.d/conda.sh",
        "poll_minutes": 30,
    }
    return SlurmConfig.model_validate({**defaults, **overrides})


def make_scheduler(**overrides) -> SlurmScheduler:
    return SlurmScheduler(make_slurm_config(**overrides))


def make_resources(ntasks_per_node: int, time_limit: str) -> ResourceRequest:
    return ResourceRequest(ntasks_per_node=ntasks_per_node, time_limit=time_limit)


def make_launch(command: str = "vasp_std") -> LaunchSpec:
    return LaunchSpec(command=[command], mode=LaunchMode.MPI)


def make_atlas_config(tmp_path: Path) -> AtlasConfig:
    return AtlasConfig.model_validate(
        {
            "run_id": "test_run",
            "inputs_dir": tmp_path / "inputs",
            "outputs_dir": tmp_path / "outputs",
            "shared_cache_dir": tmp_path / "cache",
            "calculation_backend": "vasp",
            "vasp": {"pseudopotential_library": tmp_path / "pseudos"},
            "skills_dir": tmp_path / "skills",
            "scheduler_type": "slurm",
            "slurm": {
                "account": "acct",
                "modules": [],
            },
            "budget": {"total_cpu_hours": 100},
        }
    )


# ---------------------------------------------------------------------------
# State sets
# ---------------------------------------------------------------------------


def test_state_sets_cover_all_job_state_values() -> None:
    all_terminal = SUCCESS_STATES | TERMINAL_FAILURE_STATES
    assert all_terminal == TERMINAL_STATES
    for state in (
        JobState.PENDING,
        JobState.RUNNING,
        JobState.COMPLETING,
        # Local-only in-flight states must also be active so is_active() is
        # consistent with the orchestrator's view of in-progress records.
        JobState.CREATED,
        JobState.SUBMITTED,
    ):
        assert state.value in ACTIVE_STATES
    assert JobState.COMPLETED.value in SUCCESS_STATES
    for state in (JobState.FAILED, JobState.CANCELLED, JobState.TIMEOUT):
        assert state.value in TERMINAL_FAILURE_STATES
    # Local states must NOT be terminal
    for state in (JobState.CREATED, JobState.SUBMITTED, JobState.UNKNOWN):
        assert state.value not in TERMINAL_STATES


def test_scheduler_state_set_helpers() -> None:
    s = make_scheduler()
    assert s.is_active("PENDING")
    assert s.is_active("RUNNING")
    assert not s.is_active("COMPLETED")
    assert s.is_success("COMPLETED")
    assert not s.is_success("FAILED")
    assert s.is_terminal_failure("FAILED")
    assert s.is_terminal_failure("TIMEOUT")
    assert not s.is_terminal_failure("COMPLETED")
    assert s.is_terminal("COMPLETED")
    assert s.is_terminal("FAILED")
    assert not s.is_terminal("RUNNING")


# ---------------------------------------------------------------------------
# get_scheduler factory
# ---------------------------------------------------------------------------


def test_get_scheduler_returns_slurm_for_slurm_type(tmp_path: Path) -> None:
    config = make_atlas_config(tmp_path)
    scheduler = get_scheduler(config)
    assert isinstance(scheduler, SlurmScheduler)


def test_get_scheduler_raises_for_unknown_type(tmp_path: Path) -> None:
    config = make_atlas_config(tmp_path)
    config.scheduler_type = "unknown_backend"  # type: ignore[assignment]
    with pytest.raises(ValueError, match="Unknown scheduler_type"):
        get_scheduler(config)


def test_get_scheduler_returns_brev_for_brev_type(tmp_path: Path) -> None:
    from atlas.scheduler import BrevScheduler

    config = make_atlas_config(tmp_path)
    config.scheduler_type = "brev"  # type: ignore[assignment]
    config.brev = BrevConfig()
    scheduler = get_scheduler(config)
    assert isinstance(scheduler, BrevScheduler)
    # The factory injects the config's run id so arbiter submissions are
    # attributed to the ATLAS run (not the per-reaction group_id).
    assert scheduler._run_id == config.run_id


# ---------------------------------------------------------------------------
# SlurmScheduler.get_job_state
# ---------------------------------------------------------------------------


def test_get_job_state_returns_squeue_result_when_active() -> None:
    s = make_scheduler()
    squeue_result = MagicMock()
    squeue_result.stdout = "RUNNING\n"
    with patch("atlas.scheduler.slurm.subprocess.run", return_value=squeue_result):
        assert s.get_job_state("12345") == "RUNNING"


def test_get_job_state_falls_back_to_sacct_when_squeue_empty() -> None:
    s = make_scheduler()

    def fake_run(cmd, **kwargs):
        result = MagicMock()
        if "squeue" in cmd:
            result.stdout = ""
        else:
            result.stdout = "COMPLETED\n"
        return result

    with patch("atlas.scheduler.slurm.subprocess.run", side_effect=fake_run):
        assert s.get_job_state("12345") == "COMPLETED"


def test_get_job_state_preserves_long_sacct_state() -> None:
    s = make_scheduler()

    def fake_run(cmd, **kwargs):
        result = MagicMock()
        result.stdout = ""
        if cmd[0] == "sacct":
            field = cmd[cmd.index("-o") + 1]
            width = int(field.split("%", 1)[1]) if "%" in field else 10
            state = "OUT_OF_MEMORY"
            result.stdout = state if len(state) <= width else state[: width - 1] + "+"
        return result

    with patch("atlas.scheduler.slurm.subprocess.run", side_effect=fake_run):
        state = s.get_job_state("49837064")
    assert state == "OUT_OF_MEMORY"
    assert s.is_terminal_failure(state)


def test_get_job_state_returns_none_when_both_miss() -> None:
    s = make_scheduler()
    empty = MagicMock()
    empty.stdout = ""
    with patch("atlas.scheduler.slurm.subprocess.run", return_value=empty):
        assert s.get_job_state("12345") is None


def test_get_job_state_returns_none_for_empty_id() -> None:
    s = make_scheduler()
    assert s.get_job_state("") is None


def test_get_job_state_returns_none_when_squeue_not_found() -> None:
    s = make_scheduler()
    with patch(
        "atlas.scheduler.slurm.subprocess.run", side_effect=FileNotFoundError
    ):
        assert s.get_job_state("12345") is None


def test_get_job_state_strips_sacct_trailing_plus() -> None:
    s = make_scheduler()

    def fake_run(cmd, **kwargs):
        result = MagicMock()
        if "squeue" in cmd:
            result.stdout = ""
        else:
            result.stdout = "CANCELLED+\n"
        return result

    with patch("atlas.scheduler.slurm.subprocess.run", side_effect=fake_run):
        assert s.get_job_state("99") == "CANCELLED"


# ---------------------------------------------------------------------------
# SlurmScheduler.submit_job
# ---------------------------------------------------------------------------


def test_submit_job_dry_run_returns_none(tmp_path: Path) -> None:
    s = make_scheduler()
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "INCAR").write_text("ENCUT = 400\n", encoding="utf-8")

    from atlas.core.schema import AtlasJobSpec

    job = AtlasJobSpec.model_validate(
        {
            "job_name": "test_job",
            "calculation_path": "workspace/simulations/run/attempt_1",
            "group_id": "g1",
            "time_limit": "01:00:00",
        }
    )

    with patch("atlas.scheduler.slurm.subprocess.run") as mock_run:
        result = s.submit_job(
            job,
            job_dir,
            nodes=1,
            resources=make_resources(4, job.time_limit),
            launch=make_launch(),
            dry_run=True,
        )

    assert result is None
    mock_run.assert_not_called()
    assert (job_dir / "atlas_submit_env.sh").exists()


def test_submit_job_calls_sbatch_and_returns_job_id(tmp_path: Path) -> None:
    s = make_scheduler()
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "INCAR").write_text("ENCUT = 400\n", encoding="utf-8")

    from atlas.core.schema import AtlasJobSpec

    job = AtlasJobSpec.model_validate(
        {
            "job_name": "test_job",
            "calculation_path": "workspace/simulations/run/attempt_1",
            "group_id": "g1",
            "time_limit": "02:00:00",
        }
    )

    proc = MagicMock()
    proc.returncode = 0
    proc.stdout = "Submitted batch job 67890"
    proc.stderr = ""

    with patch("atlas.scheduler.slurm.subprocess.run", return_value=proc):
        result = s.submit_job(
            job,
            job_dir,
            nodes=1,
            resources=make_resources(16, job.time_limit),
            launch=make_launch(),
        )

    assert result == "67890"


def test_submit_job_raises_on_sbatch_failure(tmp_path: Path) -> None:
    s = make_scheduler()
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "INCAR").write_text("ENCUT = 400\n", encoding="utf-8")

    from atlas.core.schema import AtlasJobSpec

    job = AtlasJobSpec.model_validate(
        {
            "job_name": "test_job",
            "calculation_path": "workspace/simulations/run/attempt_1",
            "group_id": "g1",
            "time_limit": "01:00:00",
        }
    )

    proc = MagicMock()
    proc.returncode = 1
    proc.stdout = ""
    proc.stderr = "sbatch: error: Invalid account"

    with patch("atlas.scheduler.slurm.subprocess.run", return_value=proc):
        with pytest.raises(RuntimeError, match="sbatch failed"):
            s.submit_job(
                job,
                job_dir,
                nodes=1,
                resources=make_resources(4, job.time_limit),
                launch=make_launch(),
            )


def test_submit_job_sbatch_command_includes_required_flags(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("SBATCH_EXPORT", "NONE")
    s = make_scheduler(account="myaccount", partition="gpu", qos="high")
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "INCAR").write_text("ENCUT = 400\n", encoding="utf-8")

    from atlas.core.schema import AtlasJobSpec

    job = AtlasJobSpec.model_validate(
        {
            "job_name": "myjob",
            "calculation_path": "workspace/simulations/run/attempt_1",
            "group_id": "g1",
            "time_limit": "04:00:00",
        }
    )

    captured_cmd: list[list[str]] = []

    def capture_run(cmd, **kwargs):
        captured_cmd.append(cmd)
        r = MagicMock()
        r.returncode = 0
        r.stdout = "Submitted batch job 111"
        r.stderr = ""
        return r

    with patch("atlas.scheduler.slurm.subprocess.run", side_effect=capture_run):
        s.submit_job(
            job,
            job_dir,
            nodes=2,
            resources=make_resources(64, job.time_limit),
            launch=make_launch(),
        )

    assert len(captured_cmd) == 1
    cmd = captured_cmd[0]
    assert cmd[0] == "sbatch"
    assert "--export=ALL" in cmd
    assert "--account=myaccount" in cmd
    assert "--partition=gpu" in cmd
    assert "--qos=high" in cmd
    assert "--nodes=2" in cmd
    assert "--ntasks-per-node=64" in cmd
    assert "--time=04:00:00" in cmd


def test_submit_job_sbatch_command_preserves_memory_flag(tmp_path: Path) -> None:
    s = make_scheduler(memory="120G")
    job_dir = tmp_path / "job"
    job_dir.mkdir()

    from atlas.core.schema import AtlasJobSpec

    job = AtlasJobSpec.model_validate(
        {
            "job_name": "memjob",
            "calculation_path": "workspace/simulations/run/attempt_1",
            "group_id": "g1",
            "time_limit": "01:00:00",
        }
    )

    cmd = s._build_sbatch_command(
        job=job,
        job_dir=job_dir,
        submit_script=tmp_path / "submit.sh",
        nodes=1,
        resources=make_resources(4, job.time_limit),
    )

    assert "--mem=120G" in cmd
    assert not any(arg.startswith("--mem-per-cpu=") for arg in cmd)


def test_submit_job_sbatch_command_supports_mem_per_cpu(tmp_path: Path) -> None:
    s = make_scheduler(partition="RM-shared", mem_per_cpu="2000M")
    job_dir = tmp_path / "job"
    job_dir.mkdir()

    from atlas.core.schema import AtlasJobSpec

    job = AtlasJobSpec.model_validate(
        {
            "job_name": "orcamem",
            "calculation_path": "workspace/simulations/run/attempt_1",
            "group_id": "g1",
            "time_limit": "01:00:00",
        }
    )

    cmd = s._build_sbatch_command(
        job=job,
        job_dir=job_dir,
        submit_script=tmp_path / "submit.sh",
        nodes=1,
        resources=make_resources(16, job.time_limit),
    )

    assert "--partition=RM-shared" in cmd
    assert "--mem-per-cpu=2000M" in cmd
    assert not any(arg.startswith("--mem=") for arg in cmd)


def test_submit_env_file_contains_expected_vars(tmp_path: Path) -> None:
    s = make_scheduler(mpi_launcher="srun")
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "INCAR").write_text("ENCUT = 400\n", encoding="utf-8")

    from atlas.core.schema import AtlasJobSpec

    job = AtlasJobSpec.model_validate(
        {
            "job_name": "envtest",
            "calculation_path": "workspace/simulations/run/attempt_1",
            "group_id": "g1",
            "time_limit": "01:00:00",
        }
    )

    proc = MagicMock()
    proc.returncode = 0
    proc.stdout = "Submitted batch job 42"
    proc.stderr = ""

    with patch("atlas.scheduler.slurm.subprocess.run", return_value=proc):
        s.submit_job(
            job,
            job_dir,
            nodes=1,
            resources=make_resources(8, job.time_limit),
            launch=make_launch("vasp_gam"),
        )

    env_text = (job_dir / "atlas_submit_env.sh").read_text(encoding="utf-8")
    assert "ATLAS_JOB_NAME='envtest'" in env_text
    assert "ATLAS_COMMAND=(vasp_gam)" in env_text
    assert "ATLAS_LAUNCH_MODE='mpi'" in env_text
    assert "ATLAS_MPI_LAUNCHER='srun'" in env_text
    assert "ATLAS_REQUESTED_NTASKS_PER_NODE='8'" in env_text
    assert "export ATLAS_CONDA_ENV=base" in env_text
    assert (
        "export ATLAS_CONDA_SH=/opt/example/miniconda3/etc/profile.d/conda.sh"
        in env_text
    )


# ---------------------------------------------------------------------------
# SlurmScheduler.cancel_job
# ---------------------------------------------------------------------------


def test_cancel_job_success() -> None:
    s = make_scheduler()
    proc = MagicMock()
    proc.returncode = 0
    proc.stderr = ""

    with patch("atlas.scheduler.slurm.subprocess.run", return_value=proc):
        result = s.cancel_job("54321")

    assert result.cancelled_ids == ["54321"]
    assert result.failed_ids == []
    assert result.return_code == 0


def test_cancel_job_failure_populates_failed_ids() -> None:
    s = make_scheduler()
    proc = MagicMock()
    proc.returncode = 1
    proc.stderr = "Invalid job id"

    with patch("atlas.scheduler.slurm.subprocess.run", return_value=proc):
        result = s.cancel_job("99999")

    assert result.cancelled_ids == []
    assert result.failed_ids == ["99999"]
    assert "Invalid job id" in result.message


def test_cancel_job_returns_failed_when_scancel_not_found() -> None:
    s = make_scheduler()
    with patch(
        "atlas.scheduler.slurm.subprocess.run", side_effect=FileNotFoundError("no scancel")
    ):
        result = s.cancel_job("12345")

    assert result.failed_ids == ["12345"]
    assert result.return_code == 1


# ---------------------------------------------------------------------------
# SlurmScheduler.get_actual_cpu_hours
# ---------------------------------------------------------------------------


def test_get_actual_cpu_hours_uses_sacct_primary(tmp_path: Path) -> None:
    s = make_scheduler()
    proc = MagicMock()
    proc.stdout = "360000\n"  # 100 CPU-hours in seconds

    with patch("atlas.scheduler.slurm.subprocess.run", return_value=proc):
        result = s.get_actual_cpu_hours("42", tmp_path, nodes=1, ntasks_per_node=128)

    assert result == pytest.approx(100.0)


@pytest.mark.parametrize("cpus_per_task", [1, 4])
def test_vasp_backend_fallback_actual_cpu_hours_uses_root_outcar(
    tmp_path: Path, cpus_per_task: int
) -> None:
    backend = VaspBackend(make_atlas_config(tmp_path).vasp)
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "OUTCAR").write_text(
        "blah\n Elapsed time (sec): 3600.0\n", encoding="utf-8"
    )

    result = backend.fallback_actual_cpu_hours(
        record=SimpleNamespace(nodes=1, ntasks_per_node=4, cpus_per_task=cpus_per_task),
        job_dir=job_dir,
    )

    assert result == pytest.approx(4.0 * cpus_per_task)  # wall x ranks x threads


def test_get_actual_cpu_hours_returns_none_when_outcar_has_no_elapsed(
    tmp_path: Path,
) -> None:
    s = make_scheduler()
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "OUTCAR").write_text("no elapsed time here\n", encoding="utf-8")

    sacct_proc = MagicMock()
    sacct_proc.stdout = ""

    with patch("atlas.scheduler.slurm.subprocess.run", return_value=sacct_proc):
        result = s.get_actual_cpu_hours("42", job_dir, nodes=1, ntasks_per_node=4)

    assert result is None


def test_get_actual_cpu_hours_returns_none_when_no_sources_available(
    tmp_path: Path,
) -> None:
    s = make_scheduler()
    job_dir = tmp_path / "job"
    job_dir.mkdir()

    sacct_proc = MagicMock()
    sacct_proc.stdout = ""

    with patch("atlas.scheduler.slurm.subprocess.run", return_value=sacct_proc):
        result = s.get_actual_cpu_hours("", job_dir, nodes=1, ntasks_per_node=4)

    assert result is None


def test_vasp_backend_fallback_actual_cpu_hours_picks_middle_neb_outcar(
    tmp_path: Path,
) -> None:
    backend = VaspBackend(make_atlas_config(tmp_path).vasp)
    job_dir = tmp_path / "neb"
    job_dir.mkdir()
    for img in ("00", "01", "02", "03"):
        img_dir = job_dir / img
        img_dir.mkdir()
        (img_dir / "OUTCAR").write_text(
            f"Elapsed time (sec): {img}00.0\n", encoding="utf-8"
        )

    result = backend.fallback_actual_cpu_hours(
        record=SimpleNamespace(nodes=1, ntasks_per_node=2),
        job_dir=job_dir,
    )

    # _find_job_outcar picks index 1 (image "01" = elapsed 100s × 2 cores)
    assert result == pytest.approx(100.0 / 3600 * 2)


# ---------------------------------------------------------------------------
# SlurmScheduler.arm_monitor / disarm_monitor (cron management)
# (Consolidated from test_submission_cache_monitor.py)
# ---------------------------------------------------------------------------


def test_arm_monitor_upserts_cron_entry(tmp_path: Path) -> None:
    s = make_scheduler()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    project_root = tmp_path / "project"

    written_lines: list[list[str]] = []

    def fake_read() -> list[str]:
        return list(written_lines[-1]) if written_lines else []

    def fake_write(lines: list[str]) -> None:
        written_lines.append(lines)

    with (
        patch("atlas.scheduler._cron.read_crontab_lines", fake_read),
        patch("atlas.scheduler._cron.write_crontab_lines", fake_write),
    ):
        s.arm_monitor(run_dir, project_root, poll_minutes=30)
        s.arm_monitor(run_dir, project_root, poll_minutes=30)

    assert len(written_lines) == 1
    assert any("monitor" in line for line in written_lines[0])
    assert any(_monitor_id(run_dir) in line for line in written_lines[0])


def test_arm_monitor_replaces_existing_entry(tmp_path: Path) -> None:
    s = make_scheduler()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    project_root = tmp_path / "project"
    tag = f"ATLAS_MONITOR:{_monitor_id(run_dir)}"
    existing = [
        f"  # user's note # {tag}", "",
        f"*/30 * * * * old_command # {tag}",
        f"* * * * * echo {tag}", "PATH=/opt/bin", "",
    ]

    written: list[list[str]] = []

    with (
        patch("atlas.scheduler._cron.read_crontab_lines", return_value=existing),
        patch("atlas.scheduler._cron.write_crontab_lines", side_effect=written.append),
    ):
        s.arm_monitor(run_dir, project_root, poll_minutes=30)

    final = written[0]
    assert final[:2] == existing[:2]
    assert final[2].endswith(f" # {tag}")
    assert "old_command" not in final[2]
    assert final[3:] == existing[3:]


def test_disarm_monitor_removes_cron_entry(tmp_path: Path) -> None:
    s = make_scheduler()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    tag = f"ATLAS_MONITOR:{_monitor_id(run_dir)}"
    existing = [
        f"*/30 * * * * some_command # {tag}",
        "*/5 * * * * other_command # ATLAS_MONITOR:zzz",
    ]

    written: list[list[str]] = []

    with (
        patch("atlas.scheduler._cron.read_crontab_lines", return_value=existing),
        patch("atlas.scheduler._cron.write_crontab_lines", side_effect=written.append),
    ):
        s.disarm_monitor(run_dir)

    final = written[0]
    assert not any(tag in line for line in final)
    assert any("ATLAS_MONITOR:zzz" in line for line in final)


def test_disarm_monitor_noop_when_no_entry(tmp_path: Path) -> None:
    s = make_scheduler()
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    written: list[list[str]] = []

    with (
        patch("atlas.scheduler._cron.read_crontab_lines", return_value=[]),
        patch("atlas.scheduler._cron.write_crontab_lines", side_effect=written.append),
    ):
        s.disarm_monitor(run_dir)

    assert written == []


def test_monitors_for_two_runs_keep_both_cron_entries(tmp_path, monkeypatch):
    scheduler = make_scheduler()
    entries = ["* * * * * user_job"]
    first_read = Event()
    second_lock_attempt = Event()
    flock = fcntl.flock

    def lock(file, flags):
        if first_read.is_set():
            second_lock_attempt.set()
        flock(file, flags)

    def read():
        snapshot = list(entries)
        if not first_read.is_set():
            first_read.set()
            assert second_lock_attempt.wait(timeout=5)
        return snapshot

    def write(new_entries):
        entries[:] = new_entries

    monkeypatch.setattr("atlas.scheduler._cron.fcntl.flock", lock)
    monkeypatch.setattr("atlas.scheduler._cron.read_crontab_lines", read)
    monkeypatch.setattr("atlas.scheduler._cron.write_crontab_lines", write)
    runs = [tmp_path / "first", tmp_path / "second"]
    with ThreadPoolExecutor(2) as workers:
        first = workers.submit(scheduler.arm_monitor, runs[0], tmp_path, 30)
        assert first_read.wait(timeout=5)
        second = workers.submit(scheduler.arm_monitor, runs[1], tmp_path, 30)
        first.result()
        second.result()

    assert entries == ["* * * * * user_job"] + [
        _build_monitor_cron_line(run_dir=run, project_root=tmp_path, poll_minutes=30)
        for run in runs
    ]


# ---------------------------------------------------------------------------
# Cron helper unit tests
# ---------------------------------------------------------------------------


def test_cron_schedule_for_minutes_valid() -> None:
    assert _cron_schedule_for_minutes(30) == "*/30 * * * *"
    assert _cron_schedule_for_minutes(15) == "*/15 * * * *"
    assert _cron_schedule_for_minutes(1) == "*/1 * * * *"
    assert _cron_schedule_for_minutes(60) == "*/60 * * * *"


def test_cron_schedule_for_minutes_invalid() -> None:
    with pytest.raises(ValueError):
        _cron_schedule_for_minutes(7)
    with pytest.raises(ValueError):
        _cron_schedule_for_minutes(0)
    with pytest.raises(ValueError):
        _cron_schedule_for_minutes(61)


def test_monitor_id_is_deterministic(tmp_path: Path) -> None:
    run_dir = tmp_path / "myrun"
    assert _monitor_id(run_dir) == _monitor_id(run_dir)
    assert len(_monitor_id(run_dir)) == 12


def test_build_monitor_cron_line_contains_run_dir_and_tag(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    project_root = tmp_path / "project"
    line = _build_monitor_cron_line(
        run_dir=run_dir,
        project_root=project_root,
        poll_minutes=30,
    )
    assert "monitor" in line
    assert _monitor_id(run_dir) in line
    assert str(run_dir) in line


@pytest.mark.parametrize("prefix", ["", "crontab: "])
def test_read_crontab_lines_returns_empty_for_new_user(prefix) -> None:
    proc = subprocess.CompletedProcess(["crontab", "-l"], 1, "", prefix + "no crontab for atlas\n")
    with patch("atlas.scheduler._cron.subprocess.run", return_value=proc):
        assert _read_crontab_lines() == []


@pytest.mark.parametrize("result", [
    FileNotFoundError("crontab"),
    subprocess.CompletedProcess(["crontab", "-l"], 1, "", "permission denied"),
    subprocess.CompletedProcess(["crontab", "-l"], 1, "some jobs", "no crontab for atlas"),
])
def test_arm_stops_if_crontab_cannot_be_read(tmp_path, result) -> None:
    with (
        patch("atlas.scheduler._cron.read_crontab_lines", _read_crontab_lines),
        patch("atlas.scheduler._cron.write_crontab_lines") as write,
        patch("atlas.scheduler._cron.subprocess.run", side_effect=[result]),
        pytest.raises((subprocess.CalledProcessError, FileNotFoundError)),
    ):
        make_scheduler().arm_monitor(tmp_path / "run", tmp_path, 30)
    write.assert_not_called()


def test_read_preserves_blank_lines_and_spaces() -> None:
    proc = subprocess.CompletedProcess(["crontab", "-l"], 0, "  # note  \n\n* * * * * job  \n\n", "")
    with patch("atlas.scheduler._cron.subprocess.run", return_value=proc):
        assert _read_crontab_lines() == ["  # note  ", "", "* * * * * job  ", ""]


def test_write_crontab_lines_passes_payload_to_stdin() -> None:
    captured: dict = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["input"] = kwargs.get("input")

    with patch("atlas.scheduler._cron.subprocess.run", side_effect=fake_run):
        _write_crontab_lines(["  # note  ", "", "line2  ", ""])

    assert captured["cmd"] == ["crontab", "-"]
    assert captured["input"] == "  # note  \n\nline2  \n\n"
