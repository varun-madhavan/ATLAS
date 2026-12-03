from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from atlas.calculation_backends.types import LaunchMode, LaunchSpec, ResourceRequest
from atlas.config import AtlasConfig, BrevConfig, SlurmConfig, VaspConfig
from atlas.core.schema import AtlasJobSpec
from atlas.scheduler.brev import BrevScheduler
from atlas.scheduler.slurm import SlurmScheduler


def _job(calculation_type: str = "other") -> AtlasJobSpec:
    return AtlasJobSpec.model_validate(
        {
            "job_name": "sella_1",
            "calculation_path": "workspace/simulations/sella/attempt_1",
            "group_id": "reaction_1",
            "time_limit": "01:00:00",
            "calculation_type": calculation_type,
        }
    )


def _proc(stdout: str = "job-1\n") -> MagicMock:
    proc = MagicMock()
    proc.returncode = 0
    proc.stdout = stdout
    proc.stderr = ""
    return proc


def test_saddle_calculation_type_is_backend_neutral_metadata() -> None:
    job = _job("saddle")

    assert job.calculation_type == "saddle"


def test_launch_spec_allows_scheduler_owned_command_and_rejects_empty() -> None:
    assert LaunchSpec(command=None, mode=LaunchMode.MPI).command is None
    with pytest.raises(ValueError, match="empty"):
        LaunchSpec(command=[], mode=LaunchMode.MPI)


def test_vasp_python_launch_config_is_generic_and_disabled_by_default() -> None:
    config = VaspConfig(pseudopotential_library=Path("/pseudos"))
    assert config.python_entrypoint == "run_calculation.py"
    assert config.python_executable == "python"
    assert config.python_entrypoint_enabled is False
    assert "python_environment" not in config.model_dump()


def test_vasp_python_entrypoint_must_stay_in_attempt_directory() -> None:
    with pytest.raises(ValidationError, match="attempt directory"):
        VaspConfig(
            pseudopotential_library=Path("/pseudos"),
            python_entrypoint="../run_calculation.py",
        )


def test_vasp_python_executable_accepts_name_or_absolute_path() -> None:
    assert (
        VaspConfig(
            pseudopotential_library=Path("/pseudos"),
            python_executable="python3",
        ).python_executable
        == "python3"
    )
    assert (
        VaspConfig(
            pseudopotential_library=Path("/pseudos"),
            python_executable="/opt/venv/bin/python",
        ).python_executable
        == "/opt/venv/bin/python"
    )


def test_orca_ase_brev_is_rejected_during_config_validation(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="orca_ase.*brev"):
        AtlasConfig.model_validate(
            {
                "run_id": "r1",
                "inputs_dir": tmp_path / "inputs",
                "shared_cache_dir": tmp_path / "cache",
                "skills_dir": tmp_path / "skills",
                "calculation_backend": "orca_ase",
                "orca_ase": {},
                "scheduler_type": "brev",
                "brev": {},
                "budget": {"total_cpu_hours": 10},
            }
        )


def test_brev_forwards_explicit_command_and_environment() -> None:
    scheduler = BrevScheduler(BrevConfig(), run_id="r1")
    launch = LaunchSpec(
        command=["/opt/atlas-sella/venv/bin/python", "run_calculation.py"],
        mode=LaunchMode.MPI,
        environment={
            "ATLAS_VASP_COMMAND": "/workspace/vasp/bin/vasp_std",
            "JAX_PLATFORMS": "cpu",
        },
    )
    with patch("atlas.scheduler.brev.subprocess.run", return_value=_proc()) as run:
        scheduler.submit_job(
            _job("saddle"),
            Path("/workspace/job"),
            nodes=1,
            resources=ResourceRequest(ntasks_per_node=1, time_limit="01:00:00"),
            launch=launch,
        )

    cmd = run.call_args.args[0]
    assert cmd[-3:] == [
        "--",
        "/opt/atlas-sella/venv/bin/python",
        "run_calculation.py",
    ]
    assert "ATLAS_VASP_COMMAND=/workspace/vasp/bin/vasp_std" in cmd
    assert "JAX_PLATFORMS=cpu" in cmd
    assert cmd[cmd.index("--type") + 1] == "saddle"


def test_brev_scheduler_owned_command_remains_commandless() -> None:
    scheduler = BrevScheduler(BrevConfig(), run_id="r1")
    launch = LaunchSpec(command=None, mode=LaunchMode.MPI)
    with patch("atlas.scheduler.brev.subprocess.run", return_value=_proc()) as run:
        scheduler.submit_job(
            _job("endpoint"),
            Path("/workspace/job"),
            nodes=1,
            resources=ResourceRequest(ntasks_per_node=1, time_limit="01:00:00"),
            launch=launch,
        )

    cmd = run.call_args.args[0]
    assert "--env" not in cmd
    assert "--" not in cmd


def test_brev_rejects_direct_launch_before_calling_arbiter() -> None:
    scheduler = BrevScheduler(BrevConfig(), run_id="r1")
    launch = LaunchSpec(command=["python", "driver.py"], mode=LaunchMode.DIRECT)
    with patch("atlas.scheduler.brev.subprocess.run") as run:
        with pytest.raises(ValueError, match="MPI"):
            scheduler.submit_job(
                _job(),
                Path("/workspace/job"),
                nodes=1,
                resources=ResourceRequest(
                    ntasks_per_node=1,
                    time_limit="01:00:00",
                ),
                launch=launch,
            )
    run.assert_not_called()


def test_slurm_rejects_scheduler_owned_command_without_writing(tmp_path: Path) -> None:
    scheduler = SlurmScheduler(SlurmConfig(account="acct"))
    job_dir = tmp_path / "job"
    job_dir.mkdir()

    with pytest.raises(ValueError, match="explicit command"):
        scheduler.submit_job(
            _job("endpoint"),
            job_dir,
            nodes=1,
            resources=ResourceRequest(ntasks_per_node=1, time_limit="01:00:00"),
            launch=LaunchSpec(command=None, mode=LaunchMode.MPI),
        )

    assert list(job_dir.iterdir()) == []
