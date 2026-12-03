from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml

from atlas.agent_wrapper import AtlasAgentWrapper, AtlasAgentWrapperResult
from atlas.calculation_backends import get_calculation_backend
from atlas.calculation_backends.vasp.cache import fingerprint_vasp_input_dir
from atlas.config import AtlasConfig, load_atlas_config
from atlas.core.invoke import build_core_agent_wrapper
from atlas.core.schema import (
    FinalSuccessAction,
    ProgressUpdateAction,
    SubmitJobsAction,
    WaitForJobsAction,
)
from atlas.orchestrator.runner import (
    PROGRESS_CONTINUATION_PROMPT,
    RecoverableActionError,
    _clear_pending_wait_for_restart,
    build_core_user_prompt,
    handle_submit_jobs,
    handle_wait_for_jobs,
    run_agent_until_pause,
    start_run,
)
from atlas.orchestrator.schema import AgentRetryState, JobBatchRecord, JobWaitCondition
from atlas.orchestrator.state import (
    append_job_batch,
    initialize_run_layout,
    read_job_record,
    read_runtime_state,
    write_job_record,
    write_runtime_state,
)
from atlas.orchestrator.submission import next_atlas_job_id
from atlas.scheduler import JobScheduler
from atlas.utils.paths import sandbox_path_to_host_simulation_dir
from atlas.utils.time import utc_now_iso


def make_mock_scheduler() -> MagicMock:
    return MagicMock(spec=JobScheduler)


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
            "slurm": {"account": "acct"},
            "budget": {"total_cpu_hours": budget},
        }
    )


def make_final_success_action() -> FinalSuccessAction:
    ts_path = "workspace/simulations/neb/ts/POSCAR"
    return FinalSuccessAction.model_validate(
        {
            "action_type": "final_success",
            "transition_state_geometry_path": ts_path,
            "barrier_estimate": "0.5 eV",
            "ts_step_description": "TS found",
            "validation_rationale": "Force, VFA, and NEB connectivity converged.",
            "details": {
                "details_format": "atlas.final_success.v1",
                "transition_states": [
                    {
                        "id": "TS1",
                        "geometry_path": ts_path,
                        "connectivity": {
                            "method": "converged_neb",
                            "status": "verified",
                        },
                    }
                ],
            },
        }
    )


def write_config(path: Path, tmp_path: Path) -> None:
    path.write_text(
        f"""
run_id: atlas_test
run_metadata:
  campaign_id: persistence_test
  software:
    atlas_commit: deadbeef
inputs_dir: {tmp_path / "inputs"}
outputs_dir: {tmp_path / "outputs"}
shared_cache_dir: {tmp_path / "cache"}
calculation_backend: vasp
vasp:
  pseudopotential_library: {tmp_path / "pseudos"}
skills_dir: {tmp_path / "skills"}
sandbox_network: false
slurm:
  account: acct
budget:
  total_cpu_hours: 100
""",
        encoding="utf-8",
    )


def write_minimal_vasp_inputs(job_dir: Path) -> None:
    job_dir.mkdir(parents=True, exist_ok=True)
    for name in ("INCAR", "KPOINTS", "POTCAR", "POSCAR"):
        (job_dir / name).write_text(f"{name}\n", encoding="utf-8")


def test_start_dry_run_creates_layout(tmp_path: Path) -> None:
    config_path = tmp_path / "atlas.yaml"
    write_config(config_path, tmp_path)

    run_dir = start_run(config_path, dry_run=True)

    assert (run_dir / "artifacts" / "runtime_state.json").exists()
    assert (run_dir / "simulation_directory").exists()
    assert (run_dir / ".atlas_monitor").exists()
    assert (run_dir / "config.yaml").exists()
    # The persisted run_id is the resolved (timestamped) id and matches the run
    # dir, so restarts/monitor — and the brev scheduler's --run attribution —
    # all agree on one run identity.
    persisted = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert persisted["run_id"] == run_dir.name
    assert persisted["run_id"].startswith("atlas_test_")
    assert persisted["run_metadata"] == {
        "campaign_id": "persistence_test",
        "software": {"atlas_commit": "deadbeef"},
    }


def test_two_starts_in_one_second_keep_separate_state(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("atlas.config.local_timestamp_for_run_id", lambda zone: "20261203_120000")
    config_path = tmp_path / "atlas.yaml"
    write_config(config_path, tmp_path)
    first = start_run(config_path, dry_run=True)
    first_state = read_runtime_state(first)
    first_state.status = "succeeded"
    write_runtime_state(first, first_state)

    second = start_run(config_path, dry_run=True)

    assert first.name == "atlas_test_20261203_120000"
    assert second.name.startswith(first.name + "_")
    assert read_runtime_state(first) == first_state
    for path in (first, second):
        assert read_runtime_state(path).run_id == path.name
        assert load_atlas_config(path / "config.yaml").run_id == path.name


def test_start_preserves_virtualenv_interpreters_for_restart(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "atlas.yaml"
    write_config(config_path, tmp_path)
    agent_python = tmp_path / "agent-python"
    sandbox_python = tmp_path / "sandbox-python"
    for interpreter in (agent_python, sandbox_python):
        interpreter.symlink_to(sys.executable)
    monkeypatch.setattr(sys, "executable", str(agent_python))
    monkeypatch.setenv("OPENAI_AGENTS_PYTHON", str(sandbox_python))

    run_dir = start_run(config_path, dry_run=True)
    saved = load_atlas_config(run_dir / "config.yaml")
    assert saved.orchestrator_python == agent_python
    assert saved.sandbox_python == sandbox_python


def test_wrapper_saves_iteration_traces(tmp_path: Path) -> None:
    instructions = tmp_path / "instructions.md"
    instructions.write_text("Return a test action.", encoding="utf-8")
    wrapper = AtlasAgentWrapper(
        name="atlas",
        model="test-model",
        instructions_path=instructions,
        output_type=SubmitJobsAction,
        outputs_save_path=tmp_path / "iterations",
    )

    captured: dict = {}
    history = [{"role": "user", "content": "hi"}]

    async def fake_runner(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            final_output={
                "action_type": "submit_jobs",
                "batch_id": "b1",
                "jobs": [
                    {
                        "job_name": "job",
                        "calculation_path": "workspace/simulations/run_001_neb/attempt_1",
                        "group_id": "g1",
                        "time_limit": "00:10:00",
                    }
                ],
            },
            to_input_list=lambda: history,
        )

    result = asyncio.run(wrapper.run(user_prompt="hi", runner=fake_runner))

    assert result.status == "SUCCESS"
    assert result.iteration_dir is not None
    assert result.conversation_history == history
    assert captured["user_prompt"] == "hi"
    assert captured["agent_input"] == "hi"
    assert (result.iteration_dir / "system_prompt.json").exists()
    assert (result.iteration_dir / "conversation_history.json").exists()


def test_wrapper_keeps_continuation_history_separate_from_user_prompt(
    tmp_path: Path,
) -> None:
    instructions = tmp_path / "instructions.md"
    instructions.write_text("Return a test action.", encoding="utf-8")
    wrapper = AtlasAgentWrapper(
        name="atlas",
        model="test-model",
        instructions_path=instructions,
        output_type=SubmitJobsAction,
        outputs_save_path=tmp_path / "iterations",
    )
    prior_conversation = [
        {"role": "user", "content": "Inspect the workspace."},
        {"role": "assistant", "content": "Inspection complete."},
    ]
    captured: dict = {}

    async def fake_runner(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            final_output=make_submit_action(),
            to_input_list=lambda: [],
        )

    result = asyncio.run(
        wrapper.run(
            user_prompt="Continue the same task.",
            prior_conversation=prior_conversation,
            runner=fake_runner,
        )
    )

    assert result.status == "SUCCESS"
    assert captured["user_prompt"] == "Continue the same task."
    assert isinstance(captured["user_prompt"], str)
    assert captured["agent_input"] == [
        *prior_conversation,
        {"role": "user", "content": "Continue the same task."},
    ]
    assert prior_conversation == [
        {"role": "user", "content": "Inspect the workspace."},
        {"role": "assistant", "content": "Inspection complete."},
    ]


def test_wrapper_sets_openai_agents_python(monkeypatch, tmp_path: Path) -> None:
    instructions = tmp_path / "instructions.md"
    instructions.write_text("instructions", encoding="utf-8")
    wrapper = AtlasAgentWrapper(
        name="atlas",
        model="test-model",
        instructions_path=instructions,
        output_type=SubmitJobsAction,
        outputs_save_path=tmp_path / "iterations",
    )

    monkeypatch.delenv("OPENAI_AGENTS_PYTHON", raising=False)
    assert wrapper.sandbox_environment_values()["OPENAI_AGENTS_PYTHON"] == str(Path(sys.executable).absolute())

    explicit_python = tmp_path / "python"
    monkeypatch.setenv("OPENAI_AGENTS_PYTHON", str(explicit_python))
    assert wrapper.sandbox_environment_values()["OPENAI_AGENTS_PYTHON"] == str(explicit_python)

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("OPENAI_AGENTS_PYTHON", "~/miniconda3/bin/python")
    assert wrapper.sandbox_environment_values()["OPENAI_AGENTS_PYTHON"] == str(
        home / "miniconda3" / "bin" / "python"
    )


def test_local_shell_masks_controller_credentials(tmp_path, monkeypatch) -> None:
    from agents.sandbox import Manifest
    from agents.sandbox.manifest import Environment
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    credentials = {"OPENAI_API_KEY": "test-key", "AGENTIC_TS_ENV_FILE": "/test/keys"}
    monkeypatch.setattr(os, "environ", {"PATH": "/usr/bin", **credentials})
    wrapper = AtlasAgentWrapper(
        name="atlas", model="test-model", output_type=SubmitJobsAction,
        instructions_path=tmp_path / "instructions.md", outputs_save_path=tmp_path,
        environment_values={"OMP_NUM_THREADS": "4", **credentials},
    )
    manifest = Manifest(
        root=str(tmp_path), environment=Environment(value=wrapper.sandbox_environment_values())
    )

    async def shell_environment():
        client = UnixLocalSandboxClient()
        session = await client.create(manifest=manifest)
        try:
            env, _ = await session._inner._resolved_exec_context()
            return env
        finally:
            await client.delete(session)

    env = asyncio.run(shell_environment())
    assert env["OMP_NUM_THREADS"] == "4"
    for key, value in credentials.items():
        assert env[key] == ""
        assert os.environ[key] == value


def test_core_wrapper_grants_pseudopotential_library_without_copying(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.agents.core.max_output_tokens = 128_000
    config.vasp.pseudopotential_library.mkdir(parents=True)
    config.skills_dir.mkdir(parents=True)
    run_dir = tmp_path / "run"
    (run_dir / "input_bundle").mkdir(parents=True)
    (run_dir / "simulation_directory").mkdir(parents=True)
    (run_dir / "artifacts").mkdir(parents=True)

    wrapper = build_core_agent_wrapper(config, run_dir)

    assert wrapper.manifest_entries["workspace/inputs"]["src"] == run_dir / "input_bundle"
    assert wrapper.manifest_entries["workspace/inputs"]["read_only"] is True
    assert "workspace/pseudopotentials" not in wrapper.manifest_entries
    assert config.skills_dir in wrapper.read_only_path_grants
    assert config.vasp.pseudopotential_library in wrapper.read_only_path_grants
    assert wrapper.max_output_tokens == 128_000
    assert (
        wrapper.sandbox_environment_values()["ATLAS_PSEUDOPOTENTIAL_LIBRARY"]
        == str(config.vasp.pseudopotential_library)
    )


def test_budget_refusal_raises_recoverable_error(tmp_path: Path) -> None:
    config = make_config(tmp_path, budget=1)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")
    action = SubmitJobsAction.model_validate(
        {
            "batch_id": "b1",
            "jobs": [
                {
                    "job_name": "too_big",
                    "calculation_path": "workspace/simulations/run_001_neb/attempt_1",
                    "group_id": "g1",
                    "time_limit": "01:00:00",
                }
            ],
        }
    )
    job_dir = sandbox_path_to_host_simulation_dir(
        run_dir, action.jobs[0].calculation_path
    )
    write_minimal_vasp_inputs(job_dir)

    with pytest.raises(RecoverableActionError, match="CPU budget"):
        handle_submit_jobs(
            config=config,
            run_dir=run_dir,
            action=action,
            scheduler=make_mock_scheduler(),
            backend=get_calculation_backend(config),
        )


def test_submit_jobs_budget_uses_backend_prepared_resources(
    monkeypatch, tmp_path: Path
) -> None:
    config = AtlasConfig.model_validate(
        {
            "run_id": "orca_budget_test",
            "inputs_dir": tmp_path / "inputs",
            "outputs_dir": tmp_path / "outputs",
            "shared_cache_dir": tmp_path / "cache",
            "calculation_backend": "orca_ase",
            "orca_ase": {
                "driver_filename": "run_calculation.py",
                "python_executable": "python",
                "orca_command": "orca",
                "orca_nprocs": 1,
                "neb_cores_per_image": 2,
                "omp_num_threads": 1,
            },
            "skills_dir": tmp_path / "skills",
            "sandbox_network": False,
            "slurm": {"account": "acct"},
            "budget": {"total_cpu_hours": 2},
        }
    )
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1", config.calculation_backend)
    action = SubmitJobsAction.model_validate(
        {
            "batch_id": "b1",
            "jobs": [
                {
                    "job_name": "orca_go",
                    "calculation_path": "workspace/simulations/run_001_go/attempt_1",
                    "group_id": "g1",
                    "time_limit": "01:00:00",
                    "calculation_type": "endpoint",
                }
            ],
        }
    )
    job_dir = sandbox_path_to_host_simulation_dir(
        run_dir, action.jobs[0].calculation_path
    )
    job_dir.mkdir(parents=True)
    (job_dir / "run_calculation.py").write_text("print('ok')\n", encoding="utf-8")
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
    assert record.ntasks_per_node == 1
    assert record.projected_cpu_hours == 1.0
    _, _, kwargs = scheduler.submit_job.mock_calls[0]
    assert kwargs["resources"].ntasks_per_node == 1


def test_submit_jobs_cache_hit_skips_sbatch(monkeypatch, tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")
    action = SubmitJobsAction.model_validate(
        {
            "batch_id": "b1",
            "jobs": [
                {
                    "job_name": "cached",
                    "calculation_path": "workspace/simulations/run_001_neb/attempt_1",
                    "group_id": "g1",
                    "time_limit": "00:10:00",
                }
            ],
        }
    )
    job_dir = sandbox_path_to_host_simulation_dir(run_dir, action.jobs[0].calculation_path)
    write_minimal_vasp_inputs(job_dir)
    cache_key = f"vasp:{fingerprint_vasp_input_dir(job_dir)}"
    import sqlite3
    import zlib
    from atlas.orchestrator.cache import _connect_cache_db
    conn = _connect_cache_db(config.shared_cache_dir)
    now = utc_now_iso()
    conn.execute(
        "INSERT INTO cache_entries (cache_key, created_at, updated_at) VALUES (?, ?, ?)",
        (cache_key, now, now),
    )
    conn.execute(
        "INSERT INTO cache_files (cache_key, relative_path, compressed_content, size_bytes) VALUES (?, ?, ?, ?)",
        (cache_key, "OUTCAR", zlib.compress(b"cached\n"), 7),
    )
    conn.commit()
    conn.close()

    mock_sched = make_mock_scheduler()
    mock_sched.submit_job.side_effect = AssertionError("sbatch should not run on cache hit")
    monkeypatch.setattr("atlas.orchestrator.runner.arm_monitor", lambda *args, **kwargs: None)

    handle_submit_jobs(
        config=config,
        run_dir=run_dir,
        action=action,
        scheduler=mock_sched,
        backend=get_calculation_backend(config),
    )

    assert (job_dir / "OUTCAR").read_text(encoding="utf-8") == "cached\n"
    assert read_runtime_state(run_dir).status == "jobs_active"


def test_next_atlas_job_id_skips_existing_ids() -> None:
    assert next_atlas_job_id(["atlas_job_000001", "atlas_job_000003"]) == "atlas_job_000004"


def make_submit_action(batch_id: str = "b1", n_jobs: int = 1) -> SubmitJobsAction:
    jobs = [
        {
            "job_name": f"job_{i}",
            "calculation_path": f"workspace/simulations/run_{i:03d}_neb/attempt_1",
            "group_id": "g1",
            "time_limit": "00:10:00",
        }
        for i in range(n_jobs)
    ]
    return SubmitJobsAction.model_validate({"batch_id": batch_id, "jobs": jobs})


def make_job_record_for_runner(run_dir: Path, atlas_job_id: str, batch_id: str = "b_old") -> None:
    from atlas.orchestrator.schema import JobRecord

    now = utc_now_iso()
    record = JobRecord(
        atlas_job_id=atlas_job_id,
        batch_id=batch_id,
        job_name=atlas_job_id,
        calculation_path="workspace/simulations/run_000_neb/attempt_1",
        host_job_dir=str(run_dir / "simulation_directory" / "run_000_neb" / "attempt_1"),
        group_id="g1",
        nodes=1,
        ntasks_per_node=128,
        time_limit="00:10:00",
        projected_cpu_hours=1.0,
        state="SUBMITTED",
        finalized=False,
        created_at=now,
        updated_at=now,
    )
    write_job_record(run_dir, record)


def test_max_active_jobs_per_run_enforced(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")
    for i in range(config.resource_caps.max_active_jobs_per_run):
        make_job_record_for_runner(run_dir, f"atlas_job_{i:06d}")

    action = make_submit_action(batch_id="b_new", n_jobs=1)
    with pytest.raises(RecoverableActionError, match="max_active_jobs_per_run"):
        handle_submit_jobs(
            config=config,
            run_dir=run_dir,
            action=action,
            scheduler=make_mock_scheduler(),
            backend=get_calculation_backend(config),
        )


def test_duplicate_batch_id_rejected(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")
    append_job_batch(
        run_dir,
        JobBatchRecord(
            batch_id="b1",
            resume_mode="all_terminal",
            job_ids=[],
            created_at=utc_now_iso(),
        ),
    )

    action = make_submit_action(batch_id="b1")
    with pytest.raises(RecoverableActionError, match="b1"):
        handle_submit_jobs(
            config=config,
            run_dir=run_dir,
            action=action,
            scheduler=make_mock_scheduler(),
            backend=get_calculation_backend(config),
        )


def test_recovery_loop_retries_on_recoverable_error(monkeypatch, tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")

    oversized = make_submit_action(n_jobs=config.resource_caps.max_jobs_per_batch + 1)
    success = make_final_success_action()
    calls = iter([oversized, success])

    async def fake_invoke(**kwargs):
        return AtlasAgentWrapperResult(status="SUCCESS", final_output=next(calls))

    monkeypatch.setattr("atlas.orchestrator.runner.invoke_core_agent", fake_invoke)

    asyncio.run(
        run_agent_until_pause(
            config=config,
            run_dir=run_dir,
            scheduler=make_mock_scheduler(),
            backend=get_calculation_backend(config),
        )
    )

    state = read_runtime_state(run_dir)
    assert state.status == "succeeded"
    events_text = (run_dir / "artifacts" / "run_events.jsonl").read_text(encoding="utf-8")
    assert "recovery_attempt" in events_text


def test_recovery_loop_writes_fatal_after_exhaustion(monkeypatch, tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")

    oversized = make_submit_action(n_jobs=config.resource_caps.max_jobs_per_batch + 1)

    async def fake_invoke(**kwargs):
        return AtlasAgentWrapperResult(status="SUCCESS", final_output=oversized)

    monkeypatch.setattr("atlas.orchestrator.runner.invoke_core_agent", fake_invoke)

    with pytest.raises(RuntimeError, match="Exhausted"):
        asyncio.run(
            run_agent_until_pause(
                config=config,
                run_dir=run_dir,
                scheduler=make_mock_scheduler(),
                backend=get_calculation_backend(config),
            )
        )

    state = read_runtime_state(run_dir)
    assert state.status == "fatal_error"
    report = (run_dir / "artifacts" / "terminal_report.json").read_text(encoding="utf-8")
    assert "Exhausted" in report


def test_recovery_loop_fatal_on_sdk_failure(monkeypatch, tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")

    async def fake_invoke(**kwargs):
        raise RuntimeError("agent died")

    monkeypatch.setattr("atlas.orchestrator.runner.invoke_core_agent", fake_invoke)

    with pytest.raises(RuntimeError, match="agent died"):
        asyncio.run(
            run_agent_until_pause(
                config=config,
                run_dir=run_dir,
                scheduler=make_mock_scheduler(),
                backend=get_calculation_backend(config),
            )
        )

    state = read_runtime_state(run_dir)
    assert state.status == "fatal_error"
    report = (run_dir / "artifacts" / "terminal_report.json").read_text(encoding="utf-8")
    assert "agent died" in report


def test_retryable_sdk_failure_schedules_persisted_restart(
    monkeypatch, tmp_path: Path
) -> None:
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")

    async def fake_invoke(**kwargs):
        exc = RuntimeError("ATLAS core agent failed: incomplete response")
        exc.wrapper_result = AtlasAgentWrapperResult(
            status="FAILURE",
            error=RuntimeError("status=incomplete; reason=max_output_tokens"),
            attempts_used=3,
            failure_category="output_limit",
            retryable=True,
        )
        raise exc

    monkeypatch.setattr("atlas.orchestrator.runner.invoke_core_agent", fake_invoke)
    scheduler = make_mock_scheduler()

    asyncio.run(
        run_agent_until_pause(
            config=config,
            run_dir=run_dir,
            scheduler=scheduler,
            backend=get_calculation_backend(config),
        )
    )

    state = read_runtime_state(run_dir)
    assert state.status == "agent_retry_pending"
    assert state.agent_retry is not None
    assert state.agent_retry.attempt == 1
    assert state.agent_retry.last_failure_category == "output_limit"
    assert not (run_dir / "artifacts" / "terminal_report.json").exists()
    scheduler.arm_monitor.assert_called_once()


def test_retryable_sdk_failure_becomes_fatal_after_restart_budget(
    monkeypatch, tmp_path: Path
) -> None:
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")
    state = read_runtime_state(run_dir)
    state.status = "agent_retry_pending"
    state.agent_retry = AgentRetryState(
        attempt=config.resource_caps.max_agent_restarts,
        last_failure_category="model_protocol",
        last_error_type="ModelBehaviorError",
        last_error="bad tool call",
        scheduled_at=utc_now_iso(),
    )
    write_runtime_state(run_dir, state)

    async def fake_invoke(**kwargs):
        exc = RuntimeError("ATLAS core agent failed: bad tool call")
        exc.wrapper_result = AtlasAgentWrapperResult(
            status="FAILURE",
            error=RuntimeError("bad tool call"),
            attempts_used=3,
            failure_category="model_protocol",
            retryable=True,
        )
        raise exc

    monkeypatch.setattr("atlas.orchestrator.runner.invoke_core_agent", fake_invoke)

    with pytest.raises(RuntimeError, match="bad tool call"):
        asyncio.run(
            run_agent_until_pause(
                config=config,
                run_dir=run_dir,
                scheduler=make_mock_scheduler(),
                backend=get_calculation_backend(config),
            )
        )

    state = read_runtime_state(run_dir)
    assert state.status == "fatal_error"
    events = (run_dir / "artifacts" / "run_events.jsonl").read_text(encoding="utf-8")
    assert "core_agent_restart_exhausted" in events


def test_successful_agent_restart_clears_retry_state(monkeypatch, tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")
    state = read_runtime_state(run_dir)
    state.status = "agent_retry_pending"
    state.agent_retry = AgentRetryState(
        attempt=1,
        last_failure_category="structured_output",
        last_error_type="ValidationError",
        last_error="invalid action",
        scheduled_at=utc_now_iso(),
    )
    write_runtime_state(run_dir, state)

    async def fake_invoke(**kwargs):
        return AtlasAgentWrapperResult(
            status="SUCCESS", final_output=make_final_success_action()
        )

    monkeypatch.setattr("atlas.orchestrator.runner.invoke_core_agent", fake_invoke)
    asyncio.run(
        run_agent_until_pause(
            config=config,
            run_dir=run_dir,
            scheduler=make_mock_scheduler(),
            backend=get_calculation_backend(config),
        )
    )

    state = read_runtime_state(run_dir)
    assert state.status == "succeeded"
    assert state.agent_retry is None


def test_permission_error_records_failed_path(monkeypatch, tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")

    async def fake_invoke(**kwargs):
        cause = PermissionError(13, "Permission denied", "REPORT")
        raise RuntimeError(f"ATLAS core agent failed: {cause}") from cause

    monkeypatch.setattr("atlas.orchestrator.runner.invoke_core_agent", fake_invoke)
    with pytest.raises(RuntimeError, match="Permission denied.*REPORT"):
        asyncio.run(
            run_agent_until_pause(
                config=config,
                run_dir=run_dir,
                scheduler=make_mock_scheduler(),
                backend=get_calculation_backend(config),
            )
        )

    report = json.loads((run_dir / "artifacts/terminal_report.json").read_text())
    assert report["status"] == "fatal_error"
    assert "REPORT" in report["payload"]["error"]


def test_build_core_user_prompt_includes_stop_context(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")

    state = read_runtime_state(run_dir)
    state.status = "stopped"
    state.stop_reason = "user_requested"
    write_runtime_state(run_dir, state)

    make_job_record_for_runner(run_dir, "atlas_job_000001", batch_id="b1")
    from atlas.orchestrator.state import read_job_record, write_job_record as _wjr
    record = read_job_record(run_dir, "atlas_job_000001")
    record.state = "CANCELLED"
    _wjr(run_dir, record)

    # Stop context should be injected while status == "stopped"
    prompt = build_core_user_prompt(run_dir, config)
    assert "previously stopped" in prompt
    assert "user_requested" in prompt
    assert "atlas_job_000001" in prompt
    assert "workspace/simulations/run_000_neb/attempt_1" in prompt

    # After a successful restart transitions status away from "stopped",
    # stop context must NOT persist into subsequent prompts
    state = read_runtime_state(run_dir)
    state.status = "jobs_active"
    write_runtime_state(run_dir, state)
    prompt_after = build_core_user_prompt(run_dir, config)
    assert "previously stopped" not in prompt_after


def test_build_core_user_prompt_lists_active_job_identifiers(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")
    make_job_record_for_runner(run_dir, "atlas_job_000013", batch_id="neb_batch")

    prompt = build_core_user_prompt(run_dir, config)

    assert "Active ATLAS jobs" in prompt
    assert "atlas_job_000013" in prompt
    assert "state=SUBMITTED" in prompt
    assert "batch=neb_batch" in prompt
    assert "wait_for_jobs" in prompt


def test_wait_for_jobs_pauses_without_reinvoking_agent(
    monkeypatch, tmp_path: Path
) -> None:
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")
    make_job_record_for_runner(run_dir, "atlas_job_000013", batch_id="neb_batch")
    action = WaitForJobsAction(
        job_ids=["atlas_job_000013"],
        message="Wait for the active NEB before selecting a saddle.",
    )
    calls: list[int] = []

    async def fake_invoke(**kwargs):
        calls.append(1)
        return AtlasAgentWrapperResult(status="SUCCESS", final_output=action)

    monkeypatch.setattr("atlas.orchestrator.runner.invoke_core_agent", fake_invoke)
    scheduler = make_mock_scheduler()

    asyncio.run(
        run_agent_until_pause(
            config=config,
            run_dir=run_dir,
            scheduler=scheduler,
            backend=get_calculation_backend(config),
        )
    )

    assert calls == [1]
    state = read_runtime_state(run_dir)
    assert state.status == "jobs_active"
    assert state.wait_condition is not None
    assert state.wait_condition.job_ids == ["atlas_job_000013"]
    assert not (run_dir / "artifacts" / "terminal_report.json").exists()
    scheduler.arm_monitor.assert_called_once()


def test_wait_for_jobs_rejects_unknown_job_ids(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")
    action = WaitForJobsAction(
        job_ids=["atlas_job_999999"],
        message="Wait for a job that does not exist.",
    )

    with pytest.raises(RecoverableActionError, match="unknown ATLAS job IDs"):
        handle_wait_for_jobs(
            config=config,
            run_dir=run_dir,
            action=action,
            scheduler=make_mock_scheduler(),
        )


def test_wait_for_jobs_rejects_an_already_satisfied_condition(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")
    make_job_record_for_runner(run_dir, "atlas_job_000013", batch_id="neb_batch")
    record = read_job_record(run_dir, "atlas_job_000013")
    record.state = "COMPLETED"
    record.finalized = True
    write_job_record(run_dir, record)

    with pytest.raises(RecoverableActionError, match="already satisfied"):
        handle_wait_for_jobs(
            config=config,
            run_dir=run_dir,
            action=WaitForJobsAction(
                job_ids=["atlas_job_000013"],
                message="Wait for an already completed job.",
            ),
            scheduler=make_mock_scheduler(),
        )


def test_explicit_restart_clears_pending_wait(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    state = initialize_run_layout(run_dir, "r1")
    state.wait_condition = JobWaitCondition(
        job_ids=["atlas_job_000013"],
        resume_mode="all_terminal",
        message="Wait for the active NEB.",
        created_at=utc_now_iso(),
    )
    write_runtime_state(run_dir, state)

    _clear_pending_wait_for_restart(run_dir)

    assert read_runtime_state(run_dir).wait_condition is None
    events = (run_dir / "artifacts" / "run_events.jsonl").read_text(encoding="utf-8")
    assert "wait_condition_cleared_on_restart" in events


def test_progress_update_then_success(monkeypatch, tmp_path: Path) -> None:
    """progress_update followed by final_success completes the run normally."""
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")

    success = FinalSuccessAction.model_validate(
        {
            "action_type": "final_success",
            "transition_state_geometry_path": "workspace/simulations/neb/ts/POSCAR",
            "barrier_estimate": "0.5 eV",
            "ts_step_description": "TS found",
            "validation_rationale": "converged",
        }
    )
    progress_history = [
        {"role": "user", "content": "Inspect the workspace."},
        {"role": "assistant", "content": "Returned progress_update."},
    ]
    calls: list[dict] = []

    async def fake_invoke(**kwargs):
        calls.append(kwargs)
        action = ProgressUpdateAction(message="Still working...") if len(calls) == 1 else success
        history = progress_history if len(calls) == 1 else []
        return AtlasAgentWrapperResult(
            status="SUCCESS", final_output=action, conversation_history=history
        )

    monkeypatch.setattr("atlas.orchestrator.runner.invoke_core_agent", fake_invoke)

    asyncio.run(
        run_agent_until_pause(
            config=config,
            run_dir=run_dir,
            scheduler=make_mock_scheduler(),
            backend=get_calculation_backend(config),
        )
    )

    assert len(calls) == 2
    assert calls[0]["prior_conversation"] is None
    assert isinstance(calls[0]["user_prompt"], str)
    assert calls[1]["prior_conversation"] == progress_history
    assert calls[1]["user_prompt"] == PROGRESS_CONTINUATION_PROMPT
    assert isinstance(calls[1]["user_prompt"], str)
    state = read_runtime_state(run_dir)
    assert state.status == "succeeded"
    events_text = (run_dir / "artifacts" / "run_events.jsonl").read_text(encoding="utf-8")
    assert "progress_update" in events_text


def test_repeated_progress_updates_replace_continuation_history(
    monkeypatch, tmp_path: Path
) -> None:
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")
    success = FinalSuccessAction.model_validate(
        {
            "action_type": "final_success",
            "transition_state_geometry_path": "workspace/simulations/neb/ts/POSCAR",
            "barrier_estimate": "0.5 eV",
            "ts_step_description": "TS found",
            "validation_rationale": "converged",
        }
    )
    first_history = [
        {"role": "user", "content": "initial"},
        {"role": "assistant", "content": "first progress"},
    ]
    second_history = [
        *first_history,
        {"role": "user", "content": PROGRESS_CONTINUATION_PROMPT},
        {"role": "assistant", "content": "second progress"},
    ]
    calls: list[dict] = []

    async def fake_invoke(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return AtlasAgentWrapperResult(
                status="SUCCESS",
                final_output=ProgressUpdateAction(message="first"),
                conversation_history=first_history,
            )
        if len(calls) == 2:
            return AtlasAgentWrapperResult(
                status="SUCCESS",
                final_output=ProgressUpdateAction(message="second"),
                conversation_history=second_history,
            )
        return AtlasAgentWrapperResult(status="SUCCESS", final_output=success)

    monkeypatch.setattr("atlas.orchestrator.runner.invoke_core_agent", fake_invoke)

    asyncio.run(
        run_agent_until_pause(
            config=config,
            run_dir=run_dir,
            scheduler=make_mock_scheduler(),
            backend=get_calculation_backend(config),
        )
    )

    assert calls[0]["prior_conversation"] is None
    assert calls[1]["prior_conversation"] == first_history
    assert calls[2]["prior_conversation"] == second_history


def test_progress_update_consecutive_limit(monkeypatch, tmp_path: Path) -> None:
    """Exceeding max_consecutive_progress_updates → fatal_error terminal report."""
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")

    async def fake_invoke(**kwargs):
        return AtlasAgentWrapperResult(
            status="SUCCESS", final_output=ProgressUpdateAction(message="Still working...")
        )

    monkeypatch.setattr("atlas.orchestrator.runner.invoke_core_agent", fake_invoke)

    with pytest.raises(RuntimeError, match="consecutively"):
        asyncio.run(
            run_agent_until_pause(
                config=config,
                run_dir=run_dir,
                scheduler=make_mock_scheduler(),
                backend=get_calculation_backend(config),
            )
        )

    state = read_runtime_state(run_dir)
    assert state.status == "fatal_error"
    report = (run_dir / "artifacts" / "terminal_report.json").read_text(encoding="utf-8")
    assert "consecutively" in report


def test_progress_update_counter_resets_on_other_action(monkeypatch, tmp_path: Path) -> None:
    """Counter resets when the agent returns a non-progress_update action.

    Sequence: 4 progress_updates, then a rejected submit_jobs (resets counter to 0),
    then 4 more progress_updates, then success. Total progress_updates = 8 but never
    5 consecutive → should NOT hit the cap (default cap is 5).
    """
    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")

    oversized = make_submit_action(n_jobs=config.resource_caps.max_jobs_per_batch + 1)
    success = make_final_success_action()
    # 4 progress_updates, 1 rejected submit, 4 progress_updates, 1 success
    sequence = (
        [ProgressUpdateAction(message="step")] * 4
        + [oversized]
        + [ProgressUpdateAction(message="step")] * 4
        + [success]
    )
    calls = iter(sequence)

    async def fake_invoke(**kwargs):
        return AtlasAgentWrapperResult(status="SUCCESS", final_output=next(calls))

    monkeypatch.setattr("atlas.orchestrator.runner.invoke_core_agent", fake_invoke)

    asyncio.run(
        run_agent_until_pause(
            config=config,
            run_dir=run_dir,
            scheduler=make_mock_scheduler(),
            backend=get_calculation_backend(config),
        )
    )

    state = read_runtime_state(run_dir)
    assert state.status == "succeeded"


def test_agent_wrapper_retries_on_transient_errors(tmp_path: Path) -> None:
    import httpx
    from unittest.mock import patch

    instructions = tmp_path / "instructions.md"
    instructions.write_text("instructions", encoding="utf-8")
    wrapper = AtlasAgentWrapper(
        name="atlas",
        model="test-model",
        instructions_path=instructions,
        output_type=SubmitJobsAction,
        outputs_save_path=tmp_path / "iterations",
    )

    call_count = 0
    sleep_calls: list[float] = []

    async def fake_runner(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise httpx.TimeoutException("timeout")
        return SimpleNamespace(
            final_output={
                "action_type": "submit_jobs",
                "batch_id": "b1",
                "jobs": [{"job_name": "job", "calculation_path": "workspace/simulations/run_001_neb/attempt_1", "group_id": "g1", "time_limit": "00:10:00"}],
            },
            to_input_list=lambda: [],
        )

    async def fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    with patch("asyncio.sleep", new=fake_sleep):
        result = asyncio.run(wrapper.run(user_prompt="hi", runner=fake_runner))

    assert result.status == "SUCCESS"
    assert call_count == 3
    # Backoff is [30, 120] with up to 25% jitter.
    assert len(sleep_calls) == 2
    assert 30 <= sleep_calls[0] <= 37.5
    assert 120 <= sleep_calls[1] <= 150
    assert result.attempts_used == 3
    assert result.transient_errors == ["TimeoutException", "TimeoutException"]


def test_agent_wrapper_fails_after_exhausting_retries(tmp_path: Path) -> None:
    import httpx
    from unittest.mock import patch

    instructions = tmp_path / "instructions.md"
    instructions.write_text("instructions", encoding="utf-8")
    wrapper = AtlasAgentWrapper(
        name="atlas",
        model="test-model",
        instructions_path=instructions,
        output_type=SubmitJobsAction,
        outputs_save_path=tmp_path / "iterations",
    )

    call_count = 0

    async def fake_runner(**kwargs):
        nonlocal call_count
        call_count += 1
        raise httpx.TimeoutException("always fails")

    async def fake_sleep(delay: float) -> None:
        pass

    with patch("asyncio.sleep", new=fake_sleep):
        result = asyncio.run(wrapper.run(user_prompt="hi", runner=fake_runner))

    assert result.status == "FAILURE"
    assert isinstance(result.error, httpx.TimeoutException)
    assert call_count == 3


def test_agent_wrapper_retries_validation_error(tmp_path: Path) -> None:
    from unittest.mock import patch

    instructions = tmp_path / "instructions.md"
    instructions.write_text("instructions", encoding="utf-8")
    wrapper = AtlasAgentWrapper(
        name="atlas",
        model="test-model",
        instructions_path=instructions,
        output_type=SubmitJobsAction,
        outputs_save_path=tmp_path / "iterations",
    )

    call_count = 0

    async def fake_runner(**kwargs):
        nonlocal call_count
        call_count += 1
        return SimpleNamespace(
            final_output={"not_valid": "data"},
            to_input_list=lambda: [],
        )

    async def fake_sleep(delay: float) -> None:
        pass

    with patch("asyncio.sleep", new=fake_sleep):
        result = asyncio.run(wrapper.run(user_prompt="hi", runner=fake_runner))

    assert result.status == "FAILURE"
    assert call_count == 3
    assert result.retryable is True
    assert result.failure_category == "structured_output"
    assert result.failure_categories == ["structured_output"] * 3


def test_agent_wrapper_retries_output_limit_model_behavior_error(tmp_path: Path) -> None:
    from agents import ModelBehaviorError
    from unittest.mock import patch

    wrapper = _retry_wrapper(tmp_path)
    call_count = 0

    async def fake_runner(**kwargs):
        nonlocal call_count
        call_count += 1
        raise ModelBehaviorError(
            "response status=incomplete; incomplete_details.reason=max_output_tokens"
        )

    async def fake_sleep(delay: float) -> None:
        pass

    with patch("asyncio.sleep", new=fake_sleep):
        result = asyncio.run(wrapper.run(user_prompt="hi", runner=fake_runner))

    assert result.status == "FAILURE"
    assert call_count == 3
    assert result.retryable is True
    assert result.failure_category == "output_limit"


@pytest.mark.parametrize(
    "message",
    [
        "Model produced shell call without a shell tool.",
        "Tool was not found in agent.",
        "Unknown MCP server label.",
        "Client-executed tool_search calls are not supported.",
    ],
)
def test_agent_wrapper_retries_tool_protocol_model_behavior_error(
    tmp_path: Path, message: str
) -> None:
    from agents import ModelBehaviorError
    from unittest.mock import patch

    wrapper = _retry_wrapper(tmp_path)
    call_count = 0

    async def fake_runner(**kwargs):
        nonlocal call_count
        call_count += 1
        raise ModelBehaviorError(message)

    async def fake_sleep(delay: float) -> None:
        pass

    with patch("asyncio.sleep", new=fake_sleep):
        result = asyncio.run(wrapper.run(user_prompt="hi", runner=fake_runner))

    assert result.status == "FAILURE"
    assert call_count == 3
    assert result.retryable is True
    assert result.failure_category == "tool_protocol"


def test_agent_wrapper_retries_max_turns_exceeded(tmp_path: Path) -> None:
    from agents import MaxTurnsExceeded
    from unittest.mock import patch

    wrapper = _retry_wrapper(tmp_path)
    call_count = 0

    async def fake_runner(**kwargs):
        nonlocal call_count
        call_count += 1
        raise MaxTurnsExceeded("Maximum turns exceeded")

    async def fake_sleep(delay: float) -> None:
        pass

    with patch("asyncio.sleep", new=fake_sleep):
        result = asyncio.run(wrapper.run(user_prompt="hi", runner=fake_runner))

    assert result.status == "FAILURE"
    assert call_count == 3
    assert result.retryable is True
    assert result.failure_category == "max_turns"


def _retry_wrapper(tmp_path: Path) -> AtlasAgentWrapper:
    instructions = tmp_path / "instructions.md"
    instructions.write_text("instructions", encoding="utf-8")
    return AtlasAgentWrapper(
        name="atlas",
        model="test-model",
        instructions_path=instructions,
        output_type=SubmitJobsAction,
        outputs_save_path=tmp_path / "iterations",
    )


def test_agent_wrapper_retries_bare_api_error(tmp_path: Path) -> None:
    """The mid-stream failure mode that killed case 010: a bare openai.APIError
    with no status_code, which is not any of the connection/timeout subclasses."""
    import openai
    from unittest.mock import patch

    wrapper = _retry_wrapper(tmp_path)
    call_count = 0

    async def fake_runner(**kwargs):
        nonlocal call_count
        call_count += 1
        raise openai.APIError("server error", request=None, body=None)

    async def fake_sleep(delay: float) -> None:
        pass

    with patch("asyncio.sleep", new=fake_sleep):
        result = asyncio.run(wrapper.run(user_prompt="hi", runner=fake_runner))

    assert result.status == "FAILURE"
    assert call_count == 3
    assert result.attempts_used == 3
    assert result.transient_errors == ["APIError"] * 3


def test_agent_wrapper_does_not_retry_4xx(tmp_path: Path) -> None:
    """4xx errors are deterministic — retrying re-sends an identical request and
    burns a full agent turn for the same failure."""
    import httpx
    import openai

    wrapper = _retry_wrapper(tmp_path)
    call_count = 0

    async def fake_runner(**kwargs):
        nonlocal call_count
        call_count += 1
        raise openai.BadRequestError(
            "context length exceeded",
            response=httpx.Response(
                400, request=httpx.Request("POST", "https://api.openai.com/v1/responses")
            ),
            body=None,
        )

    result = asyncio.run(wrapper.run(user_prompt="hi", runner=fake_runner))

    assert result.status == "FAILURE"
    assert call_count == 1
    assert result.transient_errors == []


def test_agent_wrapper_retries_429(tmp_path: Path) -> None:
    """429 is the one 4xx that is transient: it describes timing, not the
    request. Concurrent campaign cases share one account, so it is the 4xx this
    workflow is most likely to hit."""
    import httpx
    import openai
    from unittest.mock import patch

    wrapper = _retry_wrapper(tmp_path)
    call_count = 0

    async def fake_runner(**kwargs):
        nonlocal call_count
        call_count += 1
        raise openai.RateLimitError(
            "rate limit exceeded",
            response=httpx.Response(
                429, request=httpx.Request("POST", "https://api.openai.com/v1/responses")
            ),
            body=None,
        )

    async def fake_sleep(delay: float) -> None:
        pass

    with patch("asyncio.sleep", new=fake_sleep):
        result = asyncio.run(wrapper.run(user_prompt="hi", runner=fake_runner))

    assert result.status == "FAILURE"
    assert call_count == 3
    assert result.transient_errors == ["RateLimitError"] * 3


def test_agent_wrapper_sums_usage_across_failed_attempts(tmp_path: Path) -> None:
    """Tokens burned by failed attempts are carried into the final result so a
    retry does not hide their cost."""
    import httpx
    from unittest.mock import patch

    from atlas.agent_wrapper import _accumulate_partial_usage

    wrapper = _retry_wrapper(tmp_path)
    call_count = 0

    def _usage(inp: int, out: int, cached: int):
        return SimpleNamespace(
            context_wrapper=SimpleNamespace(
                usage=SimpleNamespace(
                    input_tokens=inp,
                    output_tokens=out,
                    input_tokens_details=SimpleNamespace(cached_tokens=cached),
                )
            )
        )

    async def fake_runner(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise httpx.TimeoutException("timeout")
        success = _usage(100, 10, 50)
        success.final_output = {
            "action_type": "submit_jobs",
            "batch_id": "b1",
            "jobs": [{"job_name": "job", "calculation_path": "workspace/simulations/run_001_neb/attempt_1", "group_id": "g1", "time_limit": "00:10:00"}],
        }
        success.to_input_list = lambda: []
        return success

    async def fake_sleep(delay: float) -> None:
        pass

    with patch("asyncio.sleep", new=fake_sleep):
        result = asyncio.run(wrapper.run(user_prompt="hi", runner=fake_runner))

    # The runner= shim bypasses _run_with_agents_sdk, where partial usage is
    # captured, so only the successful attempt's usage is visible here.
    assert result.status == "SUCCESS"
    assert result.input_tokens == 100
    assert result.attempts_used == 2

    # The accumulator is what carries a failed attempt's cost forward.
    totals = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}
    _accumulate_partial_usage(totals, _usage(700, 20, 300))
    _accumulate_partial_usage(totals, _usage(300, 5, 100))
    assert totals == {"input_tokens": 1000, "output_tokens": 25, "cached_tokens": 400}


def test_accumulate_partial_usage_tolerates_missing_usage(tmp_path: Path) -> None:
    """Best-effort accounting must never raise, whatever shape the SDK returns."""
    from atlas.agent_wrapper import _accumulate_partial_usage

    totals = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}
    _accumulate_partial_usage(totals, None)
    _accumulate_partial_usage(totals, SimpleNamespace())
    _accumulate_partial_usage(totals, SimpleNamespace(context_wrapper=SimpleNamespace(usage=None)))
    _accumulate_partial_usage(
        totals,
        SimpleNamespace(
            context_wrapper=SimpleNamespace(
                usage=SimpleNamespace(input_tokens=None, output_tokens=None, input_tokens_details=None)
            )
        ),
    )
    assert totals == {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}




def test_build_prompt_includes_budget_awareness(tmp_path: Path) -> None:
    config = make_config(tmp_path, budget=5000)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")

    state = read_runtime_state(run_dir)
    state.used_cpu_hours = 2400.0
    write_runtime_state(run_dir, state)

    prompt = build_core_user_prompt(run_dir, config)

    assert "2400.0h used" in prompt
    assert "5000.0h target" in prompt
    assert "7500.0h" in prompt  # hard cap = 5000 * 1.5
    assert "Remaining before hard refusal" in prompt
    assert "5100.0h" in prompt  # remaining = 7500 - 2400


def test_build_core_user_prompt_includes_extra_instructions(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.extra_instructions = "Use PBE+D3 functional. K-point mesh: 4x4x1."
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")

    prompt = build_core_user_prompt(run_dir, config)
    assert "Available calculation backends: vasp" in prompt
    assert "Additional instructions from the operator:" in prompt
    assert "Use PBE+D3 functional" in prompt

    config_no_instructions = make_config(tmp_path)
    prompt_bare = build_core_user_prompt(run_dir, config_no_instructions)
    assert "Additional instructions from the operator:" not in prompt_bare


def test_wrapper_extracts_tokens_from_context_wrapper(tmp_path: Path) -> None:
    """Token counts must be read from runner_output.context_wrapper.usage, not runner_output.usage."""
    from openai.types.responses.response_usage import InputTokensDetails

    instructions = tmp_path / "instructions.md"
    instructions.write_text("Return a test action.", encoding="utf-8")
    wrapper = AtlasAgentWrapper(
        name="atlas",
        model="test-model",
        instructions_path=instructions,
        output_type=SubmitJobsAction,
        outputs_save_path=tmp_path / "iterations",
    )

    usage = SimpleNamespace(
        input_tokens=2000,
        output_tokens=500,
        input_tokens_details=InputTokensDetails(cached_tokens=400),
        output_tokens_details=SimpleNamespace(reasoning_tokens=350),
    )
    context_wrapper = SimpleNamespace(usage=usage)

    async def fake_runner(**kwargs):
        return SimpleNamespace(
            final_output={
                "action_type": "submit_jobs",
                "batch_id": "b1",
                "jobs": [{"job_name": "job", "calculation_path": "workspace/simulations/run_001_neb/attempt_1", "group_id": "g1", "time_limit": "00:10:00"}],
            },
            context_wrapper=context_wrapper,
            to_input_list=lambda: [],
        )

    result = asyncio.run(wrapper.run(user_prompt="hi", runner=fake_runner))

    assert result.status == "SUCCESS"
    assert result.input_tokens == 2000
    assert result.output_tokens == 500
    assert result.cached_tokens == 400
    assert result.reasoning_tokens == 350


def test_api_spend_accumulates_in_runtime_state(monkeypatch, tmp_path: Path) -> None:
    """Token counts from invoke_core_agent accumulate in RuntimeState after each turn."""
    import json

    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")

    success = make_final_success_action()

    async def fake_invoke(**kwargs):
        return AtlasAgentWrapperResult(
            status="SUCCESS",
            final_output=success,
            input_tokens=1000,
            output_tokens=300,
            cached_tokens=100,
            reasoning_tokens=200,
            model=config.agents.core.model,
        )

    monkeypatch.setattr("atlas.orchestrator.runner.invoke_core_agent", fake_invoke)

    # Write a known pricing snapshot so accumulation gives a deterministic result
    pricing_data = {
        config.agents.core.model: {
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 4e-6,
            "cache_read_input_token_cost": 0.25e-6,
        }
    }
    (run_dir / "artifacts" / "pricing_snapshot.json").write_text(
        json.dumps(pricing_data), encoding="utf-8"
    )

    asyncio.run(
        run_agent_until_pause(
            config=config,
            run_dir=run_dir,
            scheduler=make_mock_scheduler(),
            backend=get_calculation_backend(config),
        )
    )

    state = read_runtime_state(run_dir)
    assert state is not None

    model_usage = state.per_model_token_usage.get(config.agents.core.model)
    assert model_usage is not None
    assert model_usage.input_tokens == 1000
    assert model_usage.output_tokens == 300
    assert model_usage.cached_tokens == 100
    assert model_usage.reasoning_tokens == 200

    # 900 non-cached * 1e-6 + 100 cached * 0.25e-6 + 300 output * 4e-6
    expected_usd = 900 * 1e-6 + 100 * 0.25e-6 + 300 * 4e-6
    assert abs(state.total_api_spend_usd - expected_usd) < 1e-12

    # api_usage event should appear in run_events.jsonl
    events_text = (run_dir / "artifacts" / "run_events.jsonl").read_text(encoding="utf-8")
    assert "api_usage" in events_text


def test_api_spend_accumulates_for_a_failed_turn(monkeypatch, tmp_path: Path) -> None:
    """Count tokens from failed attempts when a turn exhausts its retries."""
    import json

    config = make_config(tmp_path)
    run_dir = tmp_path / "run"
    initialize_run_layout(run_dir, "r1")

    async def fake_invoke(**kwargs):
        exc = RuntimeError("ATLAS core agent failed: APIError")
        exc.wrapper_result = AtlasAgentWrapperResult(
            status="FAILURE",
            input_tokens=1000,
            output_tokens=300,
            cached_tokens=100,
            model=config.agents.core.model,
            attempts_used=3,
        )
        raise exc

    monkeypatch.setattr("atlas.orchestrator.runner.invoke_core_agent", fake_invoke)

    pricing_data = {
        config.agents.core.model: {
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 4e-6,
            "cache_read_input_token_cost": 0.25e-6,
        }
    }
    (run_dir / "artifacts" / "pricing_snapshot.json").write_text(
        json.dumps(pricing_data), encoding="utf-8"
    )

    with pytest.raises(RuntimeError):
        asyncio.run(
            run_agent_until_pause(
                config=config,
                run_dir=run_dir,
                scheduler=make_mock_scheduler(),
                backend=get_calculation_backend(config),
            )
        )

    state = read_runtime_state(run_dir)
    assert state is not None
    # The run still goes fatal — only the accounting changed.
    assert state.status == "fatal_error"

    model_usage = state.per_model_token_usage.get(config.agents.core.model)
    assert model_usage is not None
    assert model_usage.input_tokens == 1000
    assert state.total_api_spend_usd > 0
