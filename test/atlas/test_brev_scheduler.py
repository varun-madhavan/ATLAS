"""Tests for the external GPU queue client."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from atlas.calculation_backends.types import (
    LaunchMode,
    LaunchSpec,
    ResourceRequest,
    RuntimeProfile,
)
from atlas.config import BrevConfig
from atlas.scheduler.brev import BrevScheduler, _PROJECT_ROOT, _time_limit_seconds


RUN_ID = "example_run"


def make_scheduler(**over) -> BrevScheduler:
    return BrevScheduler(BrevConfig(**over), run_id=RUN_ID)


def fake_proc(stdout: str = "", returncode: int = 0, stderr: str = "") -> MagicMock:
    proc = MagicMock()
    proc.stdout = stdout
    proc.stderr = stderr
    proc.returncode = returncode
    return proc


def job(**over) -> SimpleNamespace:
    base = dict(group_id="grp1", calculation_type="neb")
    base.update(over)
    return SimpleNamespace(**base)


# --- submit ------------------------------------------------------------------


def test_submit_builds_arbiter_command_and_returns_job_id() -> None:
    s = make_scheduler()
    resources = ResourceRequest(ntasks_per_node=6, time_limit="00:30:00")
    launch = LaunchSpec(command=["vasp_std"], mode=LaunchMode.MPI)
    with patch("atlas.scheduler.brev.subprocess.run",
               return_value=fake_proc(stdout="abc123\n")) as run:
        job_id = s.submit_job(job(), Path("/w/j"), nodes=1,
                              resources=resources, launch=launch)
    assert job_id == "abc123"
    cmd = run.call_args.args[0]
    assert cmd[:2] == ["arbiter", "submit"]
    # --run carries the ATLAS run id (injected at construction), NOT group_id.
    assert "--run" in cmd and cmd[cmd.index("--run") + 1] == RUN_ID
    assert cmd[cmd.index("--type") + 1] == "neb"
    assert cmd[cmd.index("--ranks") + 1] == "6"          # ranks == ntasks_per_node
    assert cmd[cmd.index("--time-limit") + 1] == "1800"  # 30 min -> seconds
    assert cmd[cmd.index("--job-dir") + 1] == "/w/j"


def test_submit_dry_run_returns_none_without_calling_arbiter() -> None:
    s = make_scheduler()
    resources = ResourceRequest(ntasks_per_node=1, time_limit="00:10:00")
    launch = LaunchSpec(command=["vasp_std"], mode=LaunchMode.MPI)
    with patch("atlas.scheduler.brev.subprocess.run") as run:
        assert s.submit_job(job(), Path("/w/j"), nodes=1,
                            resources=resources, launch=launch, dry_run=True) is None
    run.assert_not_called()


def test_submit_passes_config_flag_when_set() -> None:
    s = make_scheduler(arbiter_config="/etc/arbiter.toml")
    resources = ResourceRequest(ntasks_per_node=8, time_limit="01:00:00")
    launch = LaunchSpec(command=["vasp_std"], mode=LaunchMode.MPI)
    with patch("atlas.scheduler.brev.subprocess.run",
               return_value=fake_proc(stdout="x")) as run:
        s.submit_job(job(), Path("/w/j"), nodes=1, resources=resources, launch=launch)
    cmd = run.call_args.args[0]
    assert cmd[:4] == ["arbiter", "--config", "/etc/arbiter.toml", "submit"]


def test_arbiter_cli_runs_from_scheduler_checkout() -> None:
    s = make_scheduler()
    with patch(
        "atlas.scheduler.brev.subprocess.run",
        return_value=fake_proc(stdout="RUNNING\n"),
    ) as run:
        assert s.get_job_state("j1") == "RUNNING"

    assert run.call_args.kwargs["cwd"] == _PROJECT_ROOT


def test_submit_raises_on_arbiter_failure() -> None:
    s = make_scheduler()
    resources = ResourceRequest(ntasks_per_node=6, time_limit="00:30:00")
    launch = LaunchSpec(command=["vasp_std"], mode=LaunchMode.MPI)
    with patch("atlas.scheduler.brev.subprocess.run",
               return_value=fake_proc(returncode=2, stderr="boom")):
        with pytest.raises(RuntimeError, match="arbiter submit failed"):
            s.submit_job(job(), Path("/w/j"), nodes=1, resources=resources, launch=launch)


def test_submit_direct_ase_profile_passes_run_dir_and_profile() -> None:
    s = make_scheduler()
    resources = ResourceRequest(ntasks_per_node=1, time_limit="00:30:00")
    launch = LaunchSpec(
        command=["python", "run_calculation.py"],
        mode=LaunchMode.DIRECT,
        runtime_profile=RuntimeProfile.ASE_MLIP,
    )
    with patch(
        "atlas.scheduler.brev.subprocess.run",
        return_value=fake_proc(stdout="mlip1\n"),
    ) as run:
        job_id = s.submit_job(
            job(), Path("/data/run/simulation_directory/job/attempt_1"),
            nodes=1, resources=resources, launch=launch,
            run_dir=Path("/data/run"),
        )

    assert job_id == "mlip1"
    cmd = run.call_args.args[0]
    assert cmd[cmd.index("--run-dir") + 1] == "/data/run"
    assert cmd[cmd.index("--profile") + 1] == "ase_mlip"
    assert cmd[cmd.index("--launch-mode") + 1] == "direct"
    assert cmd[-3:] == ["--", "python", "run_calculation.py"]


def test_submit_passes_fairchem_v1_profile() -> None:
    s = make_scheduler()
    resources = ResourceRequest(ntasks_per_node=1, time_limit="00:30:00")
    launch = LaunchSpec(
        command=["python", "run_calculation.py"],
        mode=LaunchMode.DIRECT,
        runtime_profile=RuntimeProfile.ASE_MLIP_FAIRCHEM_V1,
    )
    with patch(
        "atlas.scheduler.brev.subprocess.run",
        return_value=fake_proc(stdout="eqv2-1\n"),
    ) as run:
        job_id = s.submit_job(
            job(), Path("/data/run/simulation_directory/job/attempt_1"),
            nodes=1, resources=resources, launch=launch,
            run_dir=Path("/data/run"),
        )

    assert job_id == "eqv2-1"
    cmd = run.call_args.args[0]
    assert cmd[cmd.index("--profile") + 1] == "ase_mlip_fairchem_v1"


def test_submit_rejects_direct_launch_with_default_profile() -> None:
    s = make_scheduler()
    resources = ResourceRequest(ntasks_per_node=1, time_limit="00:30:00")
    launch = LaunchSpec(command=["vasp_std"], mode=LaunchMode.DIRECT)

    with pytest.raises(ValueError, match="default Brev submissions require"):
        s.submit_job(
            job(), Path("/w/j"), nodes=1, resources=resources, launch=launch,
            run_dir=Path("/w/run"),
        )


# --- state -------------------------------------------------------------------


def test_get_job_state_returns_canonical_state() -> None:
    s = make_scheduler()
    with patch("atlas.scheduler.brev.subprocess.run",
               return_value=fake_proc(stdout="RUNNING\n")):
        assert s.get_job_state("j1") == "RUNNING"


def test_get_job_state_maps_unknown_and_empty_to_none() -> None:
    s = make_scheduler()
    assert s.get_job_state("") is None
    with patch("atlas.scheduler.brev.subprocess.run",
               return_value=fake_proc(stdout="UNKNOWN\n")):
        assert s.get_job_state("j1") is None
    with patch("atlas.scheduler.brev.subprocess.run",
               return_value=fake_proc(returncode=1)):
        assert s.get_job_state("j1") is None


# --- cancel ------------------------------------------------------------------


def test_cancel_success_populates_cancelled_ids() -> None:
    s = make_scheduler()
    with patch("atlas.scheduler.brev.subprocess.run",
               return_value=fake_proc(stdout="CANCELLED\n")):
        result = s.cancel_job("j1")
    assert result.cancelled_ids == ["j1"]
    assert result.failed_ids == []


def test_cancel_unknown_result_is_failure() -> None:
    s = make_scheduler()
    with patch("atlas.scheduler.brev.subprocess.run",
               return_value=fake_proc(stdout="UNKNOWN\n")):
        result = s.cancel_job("j1")
    assert result.failed_ids == ["j1"]
    assert result.cancelled_ids == []


# --- usage / accounting ------------------------------------------------------


def test_get_actual_cpu_hours_returns_occupancy_float() -> None:
    s = make_scheduler()
    with patch("atlas.scheduler.brev.subprocess.run",
               return_value=fake_proc(stdout="3.250000\n")):
        got = s.get_actual_cpu_hours("j1", Path("/w/j"), nodes=1, ntasks_per_node=6)
    assert got == 3.25


def test_get_actual_cpu_hours_none_on_error_or_empty_id() -> None:
    s = make_scheduler()
    assert s.get_actual_cpu_hours("", Path("/w/j"), nodes=1, ntasks_per_node=6) is None
    with patch("atlas.scheduler.brev.subprocess.run",
               return_value=fake_proc(returncode=1)):
        assert s.get_actual_cpu_hours("j1", Path("/w/j"), nodes=1, ntasks_per_node=6) is None
    with patch("atlas.scheduler.brev.subprocess.run",
               return_value=fake_proc(stdout="not-a-number")):
        assert s.get_actual_cpu_hours("j1", Path("/w/j"), nodes=1, ntasks_per_node=6) is None


# --- monitor (delegates to shared cron) --------------------------------------


def test_arm_disarm_monitor_delegate_to_cron(tmp_path: Path) -> None:
    s = make_scheduler()
    with patch("atlas.scheduler.brev._cron.arm_monitor") as arm, \
         patch("atlas.scheduler.brev._cron.disarm_monitor") as disarm:
        s.arm_monitor(tmp_path, tmp_path, poll_minutes=30, python_path=None)
        s.disarm_monitor(tmp_path)
    arm.assert_called_once()
    disarm.assert_called_once()


# --- helpers -----------------------------------------------------------------


def test_time_limit_seconds() -> None:
    assert _time_limit_seconds("01:00:00") == 3600
    assert _time_limit_seconds("00:30:00") == 1800
    assert _time_limit_seconds("45:00") == 2700  # MM:SS
