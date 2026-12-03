from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from atlas.calculation_backends import OrcaAseBackend, get_calculation_backend
from atlas.calculation_backends.base import CalculationBackendValidationError
from atlas.calculation_backends.types import LaunchMode
from atlas.config import AtlasConfig, load_atlas_config, validate_live_config_paths
from atlas.core.schema import AtlasJobSpec, SubmitJobsAction
from atlas.orchestrator.monitor import finalize_terminal_jobs
from atlas.orchestrator.runner import handle_submit_jobs
from atlas.orchestrator.schema import JobRecord
from atlas.orchestrator.state import (
    initialize_run_layout,
    read_job_record,
    read_runtime_state,
    write_job_record,
)
from atlas.scheduler import JobScheduler
from atlas.utils.paths import sandbox_path_to_host_simulation_dir
from atlas.utils.time import utc_now_iso


def make_orca_config(
    tmp_path: Path, *, nprocs: int = 4, neb_cores_per_image: int = 2
) -> AtlasConfig:
    return AtlasConfig.model_validate(
        {
            "run_id": "orca_test",
            "inputs_dir": tmp_path / "inputs",
            "outputs_dir": tmp_path / "outputs",
            "shared_cache_dir": tmp_path / "cache",
            "skills_dir": tmp_path / "skills",
            "sandbox_network": False,
            "calculation_backend": "orca_ase",
            "orca_ase": {
                "driver_filename": "run_calculation.py",
                "python_executable": "python",
                "orca_command": "/opt/orca/orca",
                "orca_nprocs": nprocs,
                "neb_cores_per_image": neb_cores_per_image,
                "omp_num_threads": 1,
            },
            "slurm": {"account": "acct"},
            "budget": {"total_cpu_hours": 1000},
        }
    )


def make_job(
    time_limit: str = "00:30:00", *, calculation_type: str = "other"
) -> AtlasJobSpec:
    payload = {
        "job_name": "orca_go",
        "calculation_path": "workspace/simulations/run_001_go/attempt_1",
        "group_id": "reaction_1",
        "time_limit": time_limit,
        "calculation_type": calculation_type,
    }
    return AtlasJobSpec.model_validate(payload)


def write_driver(job_dir: Path, *, n_active_images: int | None = None) -> None:
    job_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    if n_active_images is not None:
        lines.append(f"N_ACTIVE_IMAGES = {n_active_images}\n")
    lines.append("from pathlib import Path\nPath('orca.out').write_text('done\\n')\n")
    (job_dir / "run_calculation.py").write_text("".join(lines), encoding="utf-8")


def make_mock_scheduler() -> MagicMock:
    scheduler = MagicMock(spec=JobScheduler)
    scheduler.get_actual_cpu_hours.return_value = None
    return scheduler


def test_orca_ase_config_loads_without_vasp_paths(tmp_path: Path) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_path = config_dir / "orca.yaml"
    config_path.write_text(
        """
run_id: orca_test
inputs_dir: inputs
outputs_dir: outputs
shared_cache_dir: outputs/cache
skills_dir: skills
sandbox_network: false
calculation_backend: orca_ase
orca_ase:
  driver_filename: run_calculation.py
  python_executable: python
  orca_command: orca
  orca_nprocs: 2
slurm:
  account: test_account
budget:
  total_cpu_hours: 100
""",
        encoding="utf-8",
    )
    (tmp_path / "inputs").mkdir()
    (tmp_path / "skills").mkdir()

    config = load_atlas_config(config_path)

    assert config.calculation_backend == "orca_ase"
    assert config.orca_ase is not None
    assert config.vasp is None
    assert config.inputs_dir == tmp_path / "inputs"
    validate_live_config_paths(config)
    assert isinstance(get_calculation_backend(config), OrcaAseBackend)


def test_orca_ase_prepare_builds_direct_python_launch(tmp_path: Path) -> None:
    config = make_orca_config(tmp_path, nprocs=6)
    backend = get_calculation_backend(config)
    job = make_job()
    job_dir = tmp_path / "job"
    write_driver(job_dir)

    prepared = backend.prepare_for_submission(job, job_dir, config)

    assert prepared.backend_name == "orca_ase"
    assert prepared.cache_key is None
    assert prepared.resources.ntasks_per_node == 6
    assert prepared.resources.time_limit == "00:30:00"
    assert prepared.launch.mode == LaunchMode.DIRECT
    assert prepared.launch.command == ["python", "run_calculation.py"]
    assert prepared.launch.environment["ATLAS_ORCA_COMMAND"] == "/opt/orca/orca"
    assert prepared.launch.environment["ATLAS_ORCA_NPROCS"] == "6"
    assert prepared.launch.environment["OMPI_MCA_hwloc_base_binding_policy"] == "none"
    assert prepared.details["driver_filename"] == "run_calculation.py"


def test_orca_ase_prepare_sizes_neb_from_active_images(tmp_path: Path) -> None:
    config = make_orca_config(tmp_path, nprocs=1, neb_cores_per_image=2)
    backend = get_calculation_backend(config)
    job = make_job(calculation_type="neb")
    job_dir = tmp_path / "job"
    write_driver(job_dir, n_active_images=8)

    prepared = backend.prepare_for_submission(job, job_dir, config)

    assert prepared.resources.ntasks_per_node == 16
    assert prepared.launch.environment["ATLAS_ORCA_NPROCS"] == "16"
    assert prepared.details["orca_nprocs"] == 16
    assert prepared.details["neb_active_images"] == 8
    assert prepared.details["neb_cores_per_image"] == 2


def test_orca_ase_prepare_rejects_neb_without_active_images(tmp_path: Path) -> None:
    config = make_orca_config(tmp_path)
    backend = get_calculation_backend(config)
    job = make_job(calculation_type="neb")
    job_dir = tmp_path / "job"
    write_driver(job_dir)

    with pytest.raises(CalculationBackendValidationError, match="N_ACTIVE_IMAGES"):
        backend.prepare_for_submission(job, job_dir, config)


def test_orca_ase_prepare_rejects_missing_driver(tmp_path: Path) -> None:
    config = make_orca_config(tmp_path)
    backend = get_calculation_backend(config)

    with pytest.raises(CalculationBackendValidationError, match="driver file"):
        backend.prepare_for_submission(make_job(), tmp_path / "missing", config)


def test_orca_ase_sandbox_context_exposes_driver_hints(tmp_path: Path) -> None:
    config = make_orca_config(tmp_path, nprocs=3)
    backend = get_calculation_backend(config)

    context = backend.sandbox_context(config, tmp_path / "run")

    assert context.environment_values == {
        "ATLAS_ORCA_COMMAND": "/opt/orca/orca",
        "ATLAS_ORCA_NPROCS": "3",
        "OMPI_MCA_hwloc_base_binding_policy": "none",
        "OMP_NUM_THREADS": "1",
    }
    assert context.read_only_path_grants == []


def test_orca_ase_submit_jobs_uses_backend_launch_without_cache(
    monkeypatch, tmp_path: Path
) -> None:
    config = make_orca_config(tmp_path, nprocs=5)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1", config.calculation_backend)
    action = SubmitJobsAction.model_validate(
        {
            "batch_id": "b1",
            "jobs": [make_job().model_dump()],
        }
    )
    job_dir = sandbox_path_to_host_simulation_dir(
        run_dir, action.jobs[0].calculation_path
    )
    write_driver(job_dir)
    scheduler = make_mock_scheduler()
    scheduler.submit_job.return_value = "12345"
    monkeypatch.setattr("atlas.orchestrator.runner.arm_monitor", lambda *args, **kwargs: None)

    handle_submit_jobs(
        config=config,
        run_dir=run_dir,
        action=action,
        scheduler=scheduler,
        backend=get_calculation_backend(config),
    )

    record = read_job_record(run_dir, "atlas_job_000001")
    assert record.calculation_backend == "orca_ase"
    assert record.ntasks_per_node == 5
    assert record.cache_key is None
    assert record.details["prepared"]["orca_nprocs"] == 5
    scheduler.submit_job.assert_called_once()
    _, _, kwargs = scheduler.submit_job.mock_calls[0]
    assert kwargs["resources"].ntasks_per_node == 5
    assert kwargs["launch"].mode == LaunchMode.DIRECT
    assert kwargs["launch"].command == ["python", "run_calculation.py"]


def test_orca_ase_monitor_finalization_has_no_cache_policy(tmp_path: Path) -> None:
    config = make_orca_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1", config.calculation_backend)
    now = utc_now_iso()
    job_dir = run_dir / "simulation_directory" / "run_001_go" / "attempt_1"
    write_driver(job_dir)
    (job_dir / "orca.out").write_text("done\n", encoding="utf-8")
    (job_dir / "final.xyz").write_text("1\n\nH 0 0 0\n", encoding="utf-8")
    (job_dir / "large.gbw").write_text("binary placeholder\n", encoding="utf-8")
    record = JobRecord(
        atlas_job_id="atlas_job_000001",
        batch_id="b1",
        job_name="orca_go",
        calculation_path="workspace/simulations/run_001_go/attempt_1",
        host_job_dir=str(job_dir),
        group_id="reaction_1",
        calculation_backend="orca_ase",
        nodes=1,
        ntasks_per_node=4,
        time_limit="00:30:00",
        projected_cpu_hours=2.0,
        state="COMPLETED",
        finalized=True,
        created_at=now,
        updated_at=now,
    )
    write_job_record(run_dir, record)
    scheduler = make_mock_scheduler()

    finalize_terminal_jobs(
        run_dir,
        config,
        scheduler=scheduler,
        backend=get_calculation_backend(config),
    )

    finalized = read_job_record(run_dir, "atlas_job_000001")
    assert finalized.resume_synced is True
    assert finalized.details["synced_outputs"] == [
        "final.xyz",
        "orca.out",
        "run_calculation.py",
    ]
    assert read_runtime_state(run_dir).used_cpu_hours == 2.0
    assert not (config.shared_cache_dir / "cache.sqlite").exists()
