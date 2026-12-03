from pathlib import Path, PurePosixPath
from unittest.mock import patch

import pytest

from atlas.calculation_backends import get_calculation_backends, resolve_prepared_calculation
from atlas.calculation_backends.base import CalculationBackendValidationError
from atlas.calculation_backends.types import LaunchMode, RuntimeProfile
from atlas.config import AtlasConfig
from atlas.core.schema import AtlasJobSpec
from atlas.scheduler import get_scheduler


def hybrid_config(tmp_path, **overrides):
    return AtlasConfig.model_validate({
        "run_id": "hybrid", "inputs_dir": tmp_path / "inputs",
        "outputs_dir": tmp_path / "outputs", "shared_cache_dir": tmp_path / "cache",
        "calculation_backends": ["vasp", "vasp_ase"], "vasp": {"pseudopotential_library": tmp_path, "cache_enabled": False},
        "vasp_ase": {"calculator_mode": "mlip", "mlip_runtime": "fairchem_v2"},
        "scheduler_type": "brev", "brev": {}, "budget": {"total_cpu_hours": 500},
        **overrides,
    })


def test_hybrid_catalog_requires_per_job_selection_and_supported_runtime(tmp_path):
    config = hybrid_config(tmp_path)
    assert set(get_calculation_backends(config)) == {"vasp", "vasp_ase"}
    with pytest.raises(ValueError, match="explicitly"):
        config.resolve_calculation_backend(None)
    with pytest.raises(ValueError, match="requires scheduler_type"):
        hybrid_config(tmp_path, scheduler_type="slurm", slurm={"account": "test"})
    with pytest.raises(ValueError, match="nodes=1"):
        hybrid_config(tmp_path, resource_caps={"nodes": 2})


def test_mlip_readiness_launch_allocation_and_deployed_arbiter_flags(tmp_path):
    config = hybrid_config(tmp_path)
    job_dir = config.outputs_dir / config.run_id / "simulation_directory/run_001/attempt_1"
    job_dir.mkdir(parents=True)
    job = AtlasJobSpec(job_name="uma", calculation_backend="vasp_ase", group_id="r",
                       calculation_path="workspace/simulations/run_001/attempt_1",
                       time_limit="00:10:00", calculation_type="neb")
    backend = get_calculation_backends(config)["vasp_ase"]
    with pytest.raises(CalculationBackendValidationError):
        backend.prepare_for_submission(job, job_dir, config)
    (job_dir / "run_calculation.py").write_text("print('driver')\n")
    prepared = resolve_prepared_calculation(backend.prepare_for_submission(job, job_dir, config), config)
    assert prepared.resources.ntasks_per_node == prepared.resources.cpus_per_task == 1
    assert prepared.launch.mode == LaunchMode.DIRECT
    assert prepared.launch.runtime_profile == RuntimeProfile.ASE_MLIP
    assert prepared.cache_key is None
    backend.finalize_for_submission(prepared=prepared, job_dir=job_dir, config=config)
    assert (job_dir / prepared.launch.environment["TMPDIR"]).is_dir()
    assert not backend.should_retain_artifact(PurePosixPath(".runtime_cache/compiled.so"))
    assert backend.should_retain_artifact(PurePosixPath("mlip_evaluations.jsonl"))
    with patch("atlas.scheduler.brev.subprocess.run") as run:
        run.return_value.returncode = 0
        run.return_value.stdout = "job-id\n"
        assert get_scheduler(config).submit_job(
            job, job_dir, nodes=1, resources=prepared.resources, launch=prepared.launch,
            run_dir=config.outputs_dir / config.run_id,
        ) == "job-id"
    args = run.call_args.args[0]
    assert args[args.index("--profile") + 1] == "ase_mlip"
    assert args[args.index("--launch-mode") + 1] == "direct"
    assert args[args.index("--run-dir") + 1] == str(config.outputs_dir / config.run_id)
    assert args[-2:] == ["python", "run_calculation.py"]


def test_mixed_brev_batch_keeps_profiles_costs_and_resume_backend_identity(tmp_path):
    from unittest.mock import MagicMock
    from atlas.core.schema import SubmitJobsAction
    from atlas.orchestrator.runner import handle_submit_jobs
    from atlas.orchestrator.monitor import finalize_terminal_jobs, refresh_job_states
    from atlas.orchestrator.state import initialize_run_layout, iter_job_records
    from atlas.scheduler import JobScheduler

    config = hybrid_config(tmp_path)
    run_dir = config.outputs_dir / config.run_id
    initialize_run_layout(run_dir, config.run_id, None, config.calculation_backends)
    jobs = []
    for i, name in enumerate(config.calculation_backends):
        folder = run_dir / f"simulation_directory/run_{i:03d}/attempt_1"
        folder.mkdir(parents=True)
        if name == "vasp":
            for filename in ("INCAR", "KPOINTS", "POTCAR", "POSCAR"):
                (folder / filename).write_text("IMAGES=2\n" if filename == "INCAR" else "input\n")
        else:
            (folder / "run_calculation.py").write_text("print('driver')\n")
        jobs.append(AtlasJobSpec(
            job_name=name, calculation_backend=name, group_id="reaction",
            calculation_path=f"workspace/simulations/run_{i:03d}/attempt_1",
            time_limit="01:00:00", calculation_type="neb",
        ))
    scheduler = MagicMock(spec=JobScheduler)
    scheduler.submit_job.side_effect = ["dft-job", "mlip-job"]
    scheduler.get_actual_cpu_hours.return_value = 0.25
    backends = get_calculation_backends(config)
    handle_submit_jobs(config, run_dir, SubmitJobsAction(batch_id="mixed", jobs=jobs), scheduler, backends)
    records = iter_job_records(run_dir)
    assert [(r.calculation_backend, r.projected_cpu_hours) for r in records] == [("vasp", 2), ("vasp_ase", 1)]
    assert [call.kwargs["launch"].runtime_profile for call in scheduler.submit_job.call_args_list] == [RuntimeProfile.DEFAULT, RuntimeProfile.ASE_MLIP]
    assert all(call.kwargs["run_dir"] == run_dir for call in scheduler.submit_job.call_args_list)
    # Reconstruct the catalog as on restart; persisted backend identities drive finalization.
    scheduler.get_job_state.return_value = "COMPLETED"
    refreshed = refresh_job_states(run_dir, scheduler=scheduler)
    finalize_terminal_jobs(run_dir, config, refreshed, scheduler=scheduler, backend=get_calculation_backends(config))
    assert all(r.finalized and r.resume_synced for r in iter_job_records(run_dir))
