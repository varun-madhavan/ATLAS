from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from atlas.calculation_backends import get_calculation_backend
from atlas.calculation_backends.base import CalculationBackendValidationError
from atlas.config import AtlasConfig
from atlas.core.schema import AtlasJobSpec, SubmitJobsAction
from atlas.orchestrator.runner import RecoverableActionError, handle_submit_jobs
from atlas.orchestrator.state import (
    initialize_run_layout,
    read_job_batches,
    read_job_record,
)
from atlas.scheduler import JobScheduler
from atlas.utils.paths import sandbox_path_to_host_simulation_dir


POSCAR = """H2
1.0
5 0 0
0 5 0
0 0 5
H
2
Selective dynamics
Direct
0.0 0.0 0.0 F F F
0.2 0.0 0.0 T T T
"""


def _python_driver_job(calculation_type: str = "other") -> AtlasJobSpec:
    return AtlasJobSpec(
        job_name="python_driver",
        calculation_path="workspace/simulations/sella/attempt_1",
        group_id="g1",
        time_limit="01:00:00",
        calculation_type=calculation_type,
    )


def _write_sella_inputs(path: Path, *, variant: str = "regular") -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "POSCAR").write_text(POSCAR, encoding="utf-8")
    (path / "INCAR").write_text("ENCUT = 400\n", encoding="utf-8")
    (path / "KPOINTS").write_text("Gamma\n", encoding="utf-8")
    (path / "POTCAR").write_text("potcar\n", encoding="utf-8")
    (path / "MODECAR").write_text("0 0 0\n1 0 0\n", encoding="utf-8")
    (path / "sella_settings.json").write_text(
        json.dumps(
            {
                "variant": variant,
                "fmax_eV_A": 0.05,
                "max_optimizer_steps": 20,
                "max_force_evaluations": 40,
            }
        ),
        encoding="utf-8",
    )
    (path / "run_calculation.py").write_text(
        f'SELLA_VARIANT = "{variant}"\n', encoding="utf-8"
    )


def _brev_config(tmp_path: Path, *, entrypoint_enabled: bool = True) -> AtlasConfig:
    arbiter = tmp_path / "arbiter.toml"
    arbiter.write_text(
        'vasp_bin = "/workspace/vasp/bin/vasp_std"\n', encoding="utf-8"
    )
    return AtlasConfig.model_validate(
        {
            "run_id": "r1",
            "inputs_dir": tmp_path / "inputs",
            "shared_cache_dir": tmp_path / "cache",
            "skills_dir": tmp_path / "skills",
            "calculation_backend": "vasp",
            "vasp": {
                "pseudopotential_library": tmp_path / "pseudos",
                "python_entrypoint": "run_calculation.py",
                "python_executable": "/opt/atlas-sella/venv/bin/python",
                "python_entrypoint_enabled": entrypoint_enabled,
            },
            "scheduler_type": "brev",
            "brev": {"arbiter_config": str(arbiter)},
            "budget": {"total_cpu_hours": 100},
        }
    )


def test_vasp_backend_launches_python_entrypoint_without_method_knowledge(
    tmp_path: Path,
) -> None:
    config = _brev_config(tmp_path)
    job_dir = tmp_path / "attempt"
    job_dir.mkdir()
    (job_dir / "run_calculation.py").write_text(
        'print("agent-authored calculation")\n', encoding="utf-8"
    )

    backend = get_calculation_backend(config)
    prepared = backend.prepare_for_submission(
        _python_driver_job("other"), job_dir, config
    )
    backend.finalize_for_submission(
        prepared=prepared,
        job_dir=job_dir,
        config=config,
    )

    assert prepared.resources.ntasks_per_node == 1
    assert prepared.cache_key is None
    assert prepared.launch.command == [
        "/opt/atlas-sella/venv/bin/python",
        "run_calculation.py",
    ]
    assert prepared.launch.environment["ATLAS_VASP_COMMAND"].endswith("vasp_std")
    assert prepared.launch.environment == {
        "ATLAS_VASP_COMMAND": "/workspace/vasp/bin/vasp_std"
    }
    assert prepared.details["driver_filename"] == "run_calculation.py"
    assert prepared.details["execution_mode"] == "python_entrypoint"
    assert (
        backend.fallback_actual_cpu_hours(
            record=SimpleNamespace(
                details={"prepared": {"execution_mode": "python_entrypoint"}}
            ),
            job_dir=job_dir,
        )
        is None
    )


@pytest.mark.parametrize(
    ("driver_text", "match"),
    [
        ("", "nonempty regular"),
        ("SELLA_VARIANT =\n", "valid Python"),
    ],
)
def test_vasp_backend_rejects_unusable_python_entrypoint(
    tmp_path: Path, driver_text: str, match: str
) -> None:
    config = _brev_config(tmp_path)
    job_dir = tmp_path / "attempt"
    _write_sella_inputs(job_dir)
    (job_dir / "run_calculation.py").write_text(driver_text, encoding="utf-8")

    with pytest.raises(CalculationBackendValidationError, match=match):
        get_calculation_backend(config).prepare_for_submission(
            _python_driver_job(), job_dir, config
        )


def test_vasp_backend_rejects_disabled_python_entrypoint(tmp_path: Path) -> None:
    config = _brev_config(tmp_path, entrypoint_enabled=False)
    job_dir = tmp_path / "attempt"
    _write_sella_inputs(job_dir)

    with pytest.raises(CalculationBackendValidationError, match="disabled"):
        get_calculation_backend(config).prepare_for_submission(
            _python_driver_job(), job_dir, config
        )


def _slurm_config(tmp_path: Path) -> AtlasConfig:
    return AtlasConfig.model_validate(
        {
            "run_id": "r1",
            "inputs_dir": tmp_path / "inputs",
            "shared_cache_dir": tmp_path / "cache",
            "skills_dir": tmp_path / "skills",
            "calculation_backend": "vasp",
            "vasp": {
                "pseudopotential_library": tmp_path / "pseudos",
                "cache_enabled": False,
            },
            "scheduler_type": "slurm",
            "slurm": {"account": "acct"},
            "budget": {"total_cpu_hours": 1000},
        }
    )


def test_partial_submission_persists_submitted_id_and_finalizes_unsent_job(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = _slurm_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1", "vasp")
    action = SubmitJobsAction.model_validate(
        {
            "batch_id": "pair",
            "jobs": [
                {
                    "job_name": f"job_{index}",
                    "calculation_path": f"workspace/simulations/job_{index}/attempt_1",
                    "group_id": "g1",
                    "time_limit": "00:10:00",
                }
                for index in range(2)
            ],
        }
    )
    for job in action.jobs:
        job_dir = sandbox_path_to_host_simulation_dir(run_dir, job.calculation_path)
        job_dir.mkdir(parents=True)
        for name in ("INCAR", "KPOINTS", "POTCAR", "POSCAR"):
            (job_dir / name).write_text(name, encoding="utf-8")
    scheduler = MagicMock(spec=JobScheduler)
    scheduler.submit_job.side_effect = ["scheduler-1", RuntimeError("queue down")]
    monkeypatch.setattr("atlas.orchestrator.runner.arm_monitor", MagicMock())

    with pytest.raises(RecoverableActionError, match="partially submitted"):
        handle_submit_jobs(
            config, run_dir, action, scheduler, get_calculation_backend(config)
        )

    assert read_job_record(run_dir, "atlas_job_000001").scheduler_job_id == "scheduler-1"
    failed = read_job_record(run_dir, "atlas_job_000002")
    assert failed.state == "FAILED"
    assert failed.finalized is True
    assert read_job_batches(run_dir)[0].status == "open"
    assert scheduler.submit_job.call_count == 2
