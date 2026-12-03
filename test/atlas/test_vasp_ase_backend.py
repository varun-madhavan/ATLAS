from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from atlas.calculation_backends import VaspAseBackend, get_calculation_backend
from atlas.calculation_backends.base import CalculationBackendValidationError
from atlas.calculation_backends.types import LaunchMode, RuntimeProfile
from atlas.config import AtlasConfig
from atlas.core.schema import AtlasJobSpec
from atlas.core.schema import SubmitJobsAction
from atlas.orchestrator.runner import (
    RecoverableActionError,
    build_core_user_prompt,
    handle_submit_jobs,
)
from atlas.orchestrator.state import initialize_run_layout, iter_job_records
from atlas.scheduler import JobScheduler


def make_config(
    tmp_path: Path, mode: str = "mlip", mlip_runtime: str = "fairchem_v2"
) -> AtlasConfig:
    return AtlasConfig.model_validate(
        {
            "run_id": "vasp_ase_test",
            "inputs_dir": tmp_path / "inputs",
            "outputs_dir": tmp_path / "outputs",
            "shared_cache_dir": tmp_path / "cache",
            "skills_dir": tmp_path / "skills",
            "sandbox_network": False,
            "calculation_backend": "vasp_ase",
            "vasp_ase": {
                "calculator_mode": mode,
                "mlip_runtime": mlip_runtime,
            },
            "scheduler_type": "brev",
            "brev": {},
            "budget": {"total_cpu_hours": 100},
        }
    )


def make_job() -> AtlasJobSpec:
    return AtlasJobSpec.model_validate(
        {
            "job_name": "neb",
            "calculation_path": "workspace/simulations/run_001_neb/attempt_1",
            "group_id": "reaction_1",
            "time_limit": "02:00:00",
            "calculation_type": "neb",
        }
    )


@pytest.mark.parametrize(
    ("mode", "profile"),
    [("vasp", RuntimeProfile.ASE_VASP), ("mlip", RuntimeProfile.ASE_MLIP)],
)
def test_prepare_uses_direct_python_and_selected_profile(
    tmp_path: Path, mode: str, profile: RuntimeProfile
) -> None:
    config = make_config(tmp_path, mode)
    backend = get_calculation_backend(config)
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "run_calculation.py").write_text("", encoding="utf-8")

    prepared = backend.prepare_for_submission(make_job(), job_dir, config)

    assert isinstance(backend, VaspAseBackend)
    assert prepared.backend_name == "vasp_ase"
    assert prepared.cache_key is None
    assert prepared.resources.ntasks_per_node == 1
    assert prepared.resources.time_limit == "02:00:00"
    assert prepared.launch.command == ["python", "run_calculation.py"]
    assert prepared.launch.mode is LaunchMode.DIRECT
    assert prepared.launch.runtime_profile is profile
    assert prepared.details["calculator_mode"] == mode


def test_fairchem_v1_selects_additive_runtime_profile(tmp_path: Path) -> None:
    config = make_config(tmp_path, "mlip", "fairchem_v1")
    backend = get_calculation_backend(config)
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "run_calculation.py").write_text("", encoding="utf-8")

    prepared = backend.prepare_for_submission(make_job(), job_dir, config)

    assert prepared.launch.runtime_profile is RuntimeProfile.ASE_MLIP_FAIRCHEM_V1
    assert prepared.details["mlip_runtime"] == "fairchem_v1"


def test_mlip_runtime_defaults_to_existing_fairchem_v2_profile(tmp_path: Path) -> None:
    payload = make_config(tmp_path).model_dump()
    del payload["vasp_ase"]["mlip_runtime"]

    config = AtlasConfig.model_validate(payload)
    backend = get_calculation_backend(config)
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "run_calculation.py").write_text("", encoding="utf-8")

    prepared = backend.prepare_for_submission(make_job(), job_dir, config)

    assert config.vasp_ase.mlip_runtime == "fairchem_v2"
    assert prepared.launch.runtime_profile is RuntimeProfile.ASE_MLIP


def test_prepare_checks_only_that_entrypoint_is_a_file(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    backend = get_calculation_backend(config)

    with pytest.raises(CalculationBackendValidationError, match="run_calculation.py"):
        backend.prepare_for_submission(make_job(), tmp_path / "missing", config)

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "run_calculation.py").write_text("not valid Python", encoding="utf-8")
    prepared = backend.prepare_for_submission(make_job(), job_dir, config)
    assert prepared.launch.command == ["python", "run_calculation.py"]


def test_config_requires_mode_and_brev(tmp_path: Path) -> None:
    payload = make_config(tmp_path).model_dump()
    payload["vasp_ase"] = None
    with pytest.raises(ValueError, match="vasp_ase config is required"):
        AtlasConfig.model_validate(payload)

    payload = make_config(tmp_path).model_dump()
    payload["scheduler_type"] = "slurm"
    payload["slurm"] = {"account": "acct"}
    with pytest.raises(ValueError, match="requires scheduler_type"):
        AtlasConfig.model_validate(payload)


def test_prompt_identifies_calculator_mode(tmp_path: Path) -> None:
    config = make_config(tmp_path, "mlip")
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1", config.calculation_backend)

    prompt = build_core_user_prompt(run_dir, config)

    assert "Available calculation backends: vasp_ase" in prompt
    assert "ASE calculator mode: mlip" in prompt
    assert "MLIP runtime: fairchem_v2" in prompt


def test_missing_entrypoint_rejects_batch_before_scheduler_submission(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1", config.calculation_backend)
    action = SubmitJobsAction.model_validate(
        {"batch_id": "b1", "jobs": [make_job().model_dump()]}
    )
    scheduler = MagicMock(spec=JobScheduler)

    with pytest.raises(RecoverableActionError, match="run_calculation.py"):
        handle_submit_jobs(
            config=config,
            run_dir=run_dir,
            action=action,
            scheduler=scheduler,
            backend=get_calculation_backend(config),
        )

    scheduler.submit_job.assert_not_called()
    assert iter_job_records(run_dir) == []
