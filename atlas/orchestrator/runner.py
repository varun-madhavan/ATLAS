from __future__ import annotations

import asyncio
import shutil
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

import yaml

from atlas.agent_wrapper import AtlasAgentWrapperResult
from atlas.calculation_backends import (
    CalculationBackendValidationError,
    BackendCollection,
    get_calculation_backends,
    select_calculation_backend,
    resolve_prepared_calculation,
)
from atlas.config import AtlasConfig, load_atlas_config, validate_live_config_paths
from atlas.core.invoke import invoke_core_agent
from atlas.core.schema import (
    EscalateAction,
    FatalErrorAction,
    FinalSuccessAction,
    ProgressUpdateAction,
    SubmitJobsAction,
    WaitForJobsAction,
)
from atlas.env import (
    current_orchestrator_python,
    current_sandbox_python,
    load_atlas_env,
    require_openai_api_key,
    validate_sandbox_python_dependencies,
)
from atlas.orchestrator.monitor import active_records, arm_monitor, disarm_monitor
from atlas.orchestrator.schema import (
    AgentRetryState,
    JobBatchRecord,
    JobWaitCondition,
    ModelUsage,
)
from atlas.orchestrator.state import (
    append_agent_turn,
    append_job_batch,
    append_run_event,
    append_execution_provenance,
    estimate_total_api_spend,
    initialize_run_layout,
    iter_job_records,
    read_job_batches,
    read_runtime_state,
    write_job_record,
    write_runtime_state,
    write_terminal_report,
)
from atlas.orchestrator.submission import (
    create_job_record,
    next_atlas_job_id,
    projected_cpu_hours_for_request,
    validate_resource_caps,
)
from atlas.scheduler import JobScheduler, get_scheduler
from atlas.utils.paths import sandbox_path_to_host_simulation_dir
from atlas.utils.pricing import compute_cost_usd, fetch_and_cache_pricing
from atlas.utils.time import utc_now_iso


class RecoverableActionError(Exception):
    """Raised when the agent's action violates an enforced cap or precondition.
    The orchestrator feeds the error message back to the agent for correction."""


PROGRESS_CONTINUATION_PROMPT = (
    "Please continue your analysis. Note: each invocation runs in a fresh sandbox, "
    "so the absolute path of your working directory (e.g. /tmp/sandbox-local-...) has "
    "changed since your earlier turns. Disregard any absolute sandbox paths that "
    "appear in the conversation above and always use paths relative to the workspace "
    "(e.g. workspace/simulations/...) for every command and for any workdir."
)


def capture_runtime_python_paths(config: AtlasConfig) -> None:
    config.orchestrator_python = current_orchestrator_python()
    config.sandbox_python = current_sandbox_python()


def snapshot_input_bundle(inputs_dir: Path, run_dir: Path) -> None:
    destination = run_dir / "input_bundle"
    if destination.exists():
        return
    shutil.copytree(inputs_dir, destination)
    append_run_event(run_dir, "input_bundle_snapshotted", source=str(inputs_dir))


def validate_input_bundle_snapshot(run_dir: Path) -> None:
    snapshot = run_dir / "input_bundle"
    if not snapshot.exists() or not snapshot.is_dir():
        raise FileNotFoundError(f"Input bundle snapshot is missing: {snapshot}")


def start_run(
    config_path: Path, dry_run: bool = False, runner: Any | None = None
) -> Path:
    load_atlas_env()
    config = load_atlas_config(config_path)
    capture_runtime_python_paths(config)
    run_id = config.resolved_run_id
    run_dir = config.outputs_dir / run_id
    try:
        run_dir.mkdir(parents=True)
    except FileExistsError:
        run_id = f"{run_id}_{uuid4().hex}"
        run_dir = config.outputs_dir / run_id
        run_dir.mkdir()
    config.run_id = run_id
    initialize_run_layout(run_dir, run_id, config.calculation_backend, config.calculation_backends)
    resolved_payload = config.model_dump(mode="json")
    resolved_payload["run_id"] = run_id
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(resolved_payload, sort_keys=True),
        encoding="utf-8",
    )
    append_execution_provenance(run_dir, config, "dry_run" if dry_run else "start")
    append_run_event(
        run_dir, "run_started", config_path=str(config_path), dry_run=dry_run
    )
    if not dry_run:
        require_openai_api_key()
        validate_live_config_paths(config)
        snapshot_input_bundle(config.inputs_dir, run_dir)
        validate_sandbox_python_dependencies(config.sandbox_python)
        scheduler = get_scheduler(config)
        backend = get_calculation_backends(config)
        asyncio.run(
            run_agent_until_pause(
                config=config,
                run_dir=run_dir,
                scheduler=scheduler,
                backend=backend,
                runner=runner,
            )
        )
    return run_dir


def restart_run(run_dir: Path, runner: Any | None = None) -> None:
    load_atlas_env()
    config = load_atlas_config(run_dir / "config.yaml")
    append_run_event(run_dir, "restart_requested")
    require_openai_api_key()
    validate_live_config_paths(config, require_inputs_dir=False)
    validate_input_bundle_snapshot(run_dir)
    append_execution_provenance(run_dir, config, "restart")
    sandbox_python = config.sandbox_python or current_sandbox_python()
    config.sandbox_python = sandbox_python
    if config.orchestrator_python is None:
        config.orchestrator_python = current_orchestrator_python()
    validate_sandbox_python_dependencies(sandbox_python)
    scheduler = get_scheduler(config)
    backend = get_calculation_backends(config)
    _clear_pending_wait_for_restart(run_dir)
    asyncio.run(
        run_agent_until_pause(
            config=config,
            run_dir=run_dir,
            scheduler=scheduler,
            backend=backend,
            runner=runner,
        )
    )


def _clear_pending_wait_for_restart(run_dir: Path) -> None:
    """A new agent run supersedes a pending monitor wait.

    Monitor-triggered restarts clear satisfied waits before launching the restart
    process. A condition still present here was interrupted by a different batch,
    a manual restart, or another external restart path.
    """
    state = read_runtime_state(run_dir)
    if state is None or state.wait_condition is None:
        return
    wait = state.wait_condition
    state.wait_condition = None
    write_runtime_state(run_dir, state)
    append_run_event(
        run_dir,
        "wait_condition_cleared_on_restart",
        job_ids=wait.job_ids,
        resume_mode=wait.resume_mode,
    )


def _active_export_subtrees(run_dir: Path) -> set[str]:
    """Simulation-tree subtrees (relative to ``workspace/simulations``) that
    belong to jobs still active, so the post-turn writeback never overwrites a
    live job's outputs. ``calculation_path`` is ``workspace/simulations/<rest>``;
    ``parts[2:]`` drops that prefix to match the export's sandbox_root."""
    subtrees: set[str] = set()
    for record in active_records(run_dir):
        parts = PurePosixPath(record.calculation_path).parts[2:]
        if parts:
            subtrees.add(PurePosixPath(*parts).as_posix())
    return subtrees


def _schedule_agent_restart(
    *,
    config: AtlasConfig,
    run_dir: Path,
    scheduler: JobScheduler,
    failure: RuntimeError,
    result: AtlasAgentWrapperResult,
) -> bool:
    """Persist and arm one orchestrator-level retry for a retryable model failure."""
    if not result.retryable:
        return False
    state = read_runtime_state(run_dir)
    if state is None:
        return False
    previous_attempt = state.agent_retry.attempt if state.agent_retry else 0
    next_attempt = previous_attempt + 1
    if next_attempt > config.resource_caps.max_agent_restarts:
        append_run_event(
            run_dir,
            "core_agent_restart_exhausted",
            attempts=previous_attempt,
            max_attempts=config.resource_caps.max_agent_restarts,
            failure_category=result.failure_category,
            error=str(failure),
        )
        return False

    underlying = result.error
    state.agent_retry = AgentRetryState(
        attempt=next_attempt,
        last_failure_category=result.failure_category or "unclassified",
        last_error_type=(
            underlying.__class__.__name__
            if isinstance(underlying, BaseException)
            else failure.__class__.__name__
        ),
        last_error=str(underlying or failure),
        scheduled_at=utc_now_iso(),
    )
    state.status = "agent_retry_pending"
    write_runtime_state(run_dir, state)
    append_run_event(
        run_dir,
        "core_agent_restart_scheduled",
        attempt=next_attempt,
        max_attempts=config.resource_caps.max_agent_restarts,
        failure_category=result.failure_category,
        error=str(failure),
    )
    try:
        arm_monitor(
            run_dir,
            Path(__file__).resolve().parents[2],
            config.poll_minutes,
            python_path=config.orchestrator_python,
            scheduler=scheduler,
        )
    except Exception as arm_exc:
        append_run_event(
            run_dir, "core_agent_restart_arm_failed", error=str(arm_exc)
        )
        return False
    return True


async def run_agent_until_pause(
    config: AtlasConfig,
    run_dir: Path,
    scheduler: JobScheduler,
    backend: BackendCollection,
    runner: Any | None = None,
) -> None:
    state = read_runtime_state(run_dir)
    run_id = state.run_id if state else config.run_id
    max_recovery = config.resource_caps.max_recovery_turns
    max_consecutive_progress = config.resource_caps.max_consecutive_progress_updates
    feedback: str | None = None
    recovery_count = 0
    consecutive_progress_count = 0
    pending_progress_history: list[Any] | None = None

    # Fetch pricing once per orchestrator invocation; cached on restart.
    pricing = fetch_and_cache_pricing(run_dir)

    while True:
        prior_conversation = pending_progress_history
        if prior_conversation is not None:
            user_prompt = PROGRESS_CONTINUATION_PROMPT
        else:
            user_prompt = build_core_user_prompt(run_dir, config)
            if feedback:
                user_prompt = (
                    f"RECOVERY ATTEMPT {recovery_count}/{max_recovery} — your previous action was rejected.\n"
                    f"Reason: {feedback}\n\n{user_prompt}"
                )

        try:
            invoke_result = await invoke_core_agent(
                config=config,
                run_dir=run_dir,
                user_prompt=user_prompt,
                prior_conversation=prior_conversation,
                runner=runner,
                export_exclude_subtrees=_active_export_subtrees(run_dir),
            )
        except RuntimeError as exc:
            # A failed turn can still incur token charges.
            failed_result = getattr(exc, "wrapper_result", None)
            if failed_result is not None:
                try:
                    _accumulate_api_spend(
                        run_dir=run_dir,
                        model=config.agents.core.model,
                        invoke_result=failed_result,
                        pricing=pricing,
                    )
                except Exception as acc_exc:
                    append_run_event(
                        run_dir, "api_spend_accumulation_error", error=str(acc_exc)
                    )
            if failed_result is not None and _schedule_agent_restart(
                config=config,
                run_dir=run_dir,
                scheduler=scheduler,
                failure=exc,
                result=failed_result,
            ):
                return
            write_terminal_report(run_dir, run_id, "fatal_error", {"error": str(exc)})
            disarm_monitor(run_dir, reason="sdk_failure", scheduler=scheduler)
            raise

        state = read_runtime_state(run_dir)
        if state is not None and state.agent_retry is not None:
            recovered_attempt = state.agent_retry.attempt
            state.agent_retry = None
            if state.status == "agent_retry_pending":
                state.status = "jobs_active" if active_records(run_dir) else "initialized"
            write_runtime_state(run_dir, state)
            append_run_event(
                run_dir,
                "core_agent_restart_recovered",
                attempt=recovered_attempt,
            )

        # A pending continuation is single-use after a successful invocation.
        # If invocation raised and ownership repair retried above, execution never
        # reached this line, so the same history remains pending for that retry.
        pending_progress_history = None

        # Resolve the action from the wrapper result.
        action = getattr(invoke_result.final_output, "action", invoke_result.final_output)

        # Accumulate API spend — wrapped so a bug here never kills a run.
        try:
            _accumulate_api_spend(
                run_dir=run_dir,
                model=config.agents.core.model,
                invoke_result=invoke_result,
                pricing=pricing,
            )
        except Exception as acc_exc:
            append_run_event(
                run_dir, "api_spend_accumulation_error", error=str(acc_exc)
            )

        append_agent_turn(
            run_dir,
            {
                "action_type": action.action_type,
                "action": action.model_dump(exclude_none=True),
            },
        )

        if isinstance(action, ProgressUpdateAction):
            consecutive_progress_count += 1
            if consecutive_progress_count > max_consecutive_progress:
                msg = (
                    f"Agent returned progress_update {consecutive_progress_count} times "
                    f"consecutively (cap is {max_consecutive_progress}). "
                    "Possible agent loop detected."
                )
                write_terminal_report(run_dir, run_id, "fatal_error", {"error": msg})
                disarm_monitor(run_dir, reason="progress_update_limit_exceeded", scheduler=scheduler)
                raise RuntimeError(msg)
            append_run_event(
                run_dir,
                "progress_update",
                count=consecutive_progress_count,
                message=action.message,
                context_paths=action.context_paths,
            )
            # to_input_list() already contains the complete prior input plus this
            # invocation's new items. Replace rather than append to avoid duplication.
            pending_progress_history = invoke_result.conversation_history
            continue

        consecutive_progress_count = 0

        try:
            handle_action(
                config=config,
                run_dir=run_dir,
                action=action,
                scheduler=scheduler,
                backend=backend,
            )
            return
        except RecoverableActionError as exc:
            recovery_count += 1
            if recovery_count >= max_recovery:
                msg = f"Exhausted {max_recovery} recovery turns. Last rejection: {exc}"
                write_terminal_report(run_dir, run_id, "fatal_error", {"error": msg})
                disarm_monitor(run_dir, reason="recovery_exhausted", scheduler=scheduler)
                raise RuntimeError(msg)
            feedback = str(exc)
            append_run_event(
                run_dir, "recovery_attempt", attempt=recovery_count, reason=feedback
            )
        except Exception as exc:
            write_terminal_report(run_dir, run_id, "fatal_error", {"error": str(exc)})
            disarm_monitor(run_dir, reason="orchestrator_exception", scheduler=scheduler)
            raise


def _accumulate_api_spend(
    *,
    run_dir: Path,
    model: str,
    invoke_result: AtlasAgentWrapperResult,
    pricing: dict,
) -> None:
    """Accumulate token usage from one agent invocation into RuntimeState.

    Skips silently when there are no tokens to record (e.g. custom runner= in
    tests).  Must never raise — callers wrap this in try/except.
    """
    it = invoke_result.input_tokens
    ot = invoke_result.output_tokens
    ct = invoke_result.cached_tokens
    rt = invoke_result.reasoning_tokens
    if not (it or ot or ct or rt):
        return

    state = read_runtime_state(run_dir)
    if state is None:
        return

    existing = state.per_model_token_usage.get(model, ModelUsage())
    state.per_model_token_usage[model] = existing.model_copy(
        update={
            "input_tokens": existing.input_tokens + it,
            "output_tokens": existing.output_tokens + ot,
            "cached_tokens": existing.cached_tokens + ct,
            "reasoning_tokens": existing.reasoning_tokens + rt,
        }
    )
    state.total_api_spend_usd = estimate_total_api_spend(state, pricing)
    write_runtime_state(run_dir, state)

    invocation_cost = compute_cost_usd(model, it, ot, ct, pricing)
    append_run_event(
        run_dir,
        "api_usage",
        model=model,
        input_tokens=it,
        output_tokens=ot,
        cached_tokens=ct,
        reasoning_tokens=rt,
        cost_usd=invocation_cost,
    )


def build_core_user_prompt(run_dir: Path, config: AtlasConfig) -> str:
    calculator_context = ""
    if "vasp_ase" in config.calculation_backends:
        assert config.vasp_ase is not None
        calculator_context = (
            f" vasp_ase ASE calculator mode: {config.vasp_ase.calculator_mode}."
        )
        if config.vasp_ase.calculator_mode == "mlip":
            calculator_context += (
                f" MLIP runtime: {config.vasp_ase.mlip_runtime}."
            )
    base = (
        "Start / continue the ATLAS transition-state search for this run. "
        f"Available calculation backends: {', '.join(config.calculation_backends)}. "
        "Select calculation_backend per job; mixed-backend batches are allowed. "
        f"{calculator_context} "
        f"Run directory: {run_dir}. You are in a multi-turn session: feel free to "
        "use the skills, sandbox, tools, etc. whatever you need to complete your "
        "task. Once you're ready to produce a suggested action for the orchestrator, "
        "return your recommendation as a structured JSON object. Intermediate outputs "
        "while you're still using the skills, sandbox, tools, etc. DO NOT HAVE TO "
        "FOLLOW THIS OUTPUT SCHEMA, and you can structure them however you need."
    )

    state = read_runtime_state(run_dir)
    if state and state.status == "stopped" and state.stop_reason:
        cancelled = [r for r in iter_job_records(run_dir) if r.state == "CANCELLED"]
        lines = [f"  - {r.atlas_job_id}: {r.calculation_path}" for r in cancelled]
        cancelled_str = "\n".join(lines) if lines else "  (none)"
        base = (
            f"NOTE: This run was previously stopped. Reason: {state.stop_reason}.\n"
            f"Cancelled jobs:\n{cancelled_str}\n\n" + base
        )
    if state:
        hard_cap = config.budget.total_cpu_hours * config.budget.hard_refusal_multiplier
        reserved = sum(
            record.projected_cpu_hours
            for record in iter_job_records(run_dir)
            if not record.resume_synced and not record.cache_hit
        )
        remaining = hard_cap - state.used_cpu_hours - reserved
        base += (
            f"\n\nCPU budget: {state.used_cpu_hours:.1f}h used of "
            f"{config.budget.total_cpu_hours:.1f}h target "
            f"(hard cap: {hard_cap:.1f}h). "
            f"Outstanding job reservations: {reserved:.1f}h. "
            f"Remaining before hard refusal: {remaining:.1f}h."
        )
        active = active_records(run_dir)
        current_active = len(active)
        remaining_slots = config.resource_caps.max_active_jobs_per_run - current_active
        base += (
            f"\n\nJob submission caps: max {config.resource_caps.max_jobs_per_batch} jobs "
            f"per batch. Active jobs: {current_active} of "
            f"{config.resource_caps.max_active_jobs_per_run} slots in use "
            f"({remaining_slots} remaining). Maximum job time_limit: {config.resource_caps.max_time_limit}."
        )
        if active:
            lines = [
                (
                    f"  - {record.atlas_job_id}: name={record.job_name}, "
                    f"state={record.state}, batch={record.batch_id}, "
                    f"path={record.calculation_path}"
                )
                for record in active
            ]
            base += (
                "\n\nActive ATLAS jobs (use these atlas_job_id values with "
                "wait_for_jobs):\n" + "\n".join(lines)
            )
    if config.extra_instructions:
        base += f"\n\nAdditional instructions from the operator:\n{config.extra_instructions}"
    return base


def handle_action(
    config: AtlasConfig,
    run_dir: Path,
    action: Any,
    scheduler: JobScheduler,
    backend: BackendCollection,
) -> None:
    state = read_runtime_state(run_dir)
    run_id = state.run_id if state else config.run_id
    if isinstance(action, SubmitJobsAction):
        handle_submit_jobs(
            config=config,
            run_dir=run_dir,
            action=action,
            scheduler=scheduler,
            backend=backend,
        )
    elif isinstance(action, WaitForJobsAction):
        handle_wait_for_jobs(
            config=config,
            run_dir=run_dir,
            action=action,
            scheduler=scheduler,
        )
    elif isinstance(action, FinalSuccessAction):
        write_terminal_report(
            run_dir, run_id, "succeeded", action.model_dump(exclude_none=True)
        )
        disarm_monitor(run_dir, reason="run_succeeded", scheduler=scheduler)
    elif isinstance(action, EscalateAction):
        write_terminal_report(
            run_dir, run_id, "escalated", action.model_dump(exclude_none=True)
        )
        disarm_monitor(run_dir, reason="run_escalated", scheduler=scheduler)
    elif isinstance(action, FatalErrorAction):
        write_terminal_report(
            run_dir, run_id, "fatal_error", action.model_dump(exclude_none=True)
        )
        disarm_monitor(run_dir, reason="run_fatal_error", scheduler=scheduler)
    else:
        raise TypeError(f"Unsupported ATLAS action: {type(action)!r}")

    # A durable pause/terminal action acknowledges the pending monitor wake-up.
    # This also survives loss of the parent monitor after the child has acted.
    state = read_runtime_state(run_dir)
    if state and state.resume_pending:
        state.resume_pending = False
        write_runtime_state(run_dir, state)


def handle_wait_for_jobs(
    config: AtlasConfig,
    run_dir: Path,
    action: WaitForJobsAction,
    scheduler: JobScheduler,
) -> None:
    state = read_runtime_state(run_dir)
    if state is None:
        raise RuntimeError("runtime_state.json is missing")
    if state.wait_condition is not None:
        raise RecoverableActionError("a wait_for_jobs condition is already active")

    records_by_id = {
        record.atlas_job_id: record for record in iter_job_records(run_dir)
    }
    missing = sorted(set(action.job_ids) - records_by_id.keys())
    if missing:
        raise RecoverableActionError(
            f"wait_for_jobs references unknown ATLAS job IDs: {', '.join(missing)}"
        )

    selected = [records_by_id[job_id] for job_id in action.job_ids]
    active_ids = {record.atlas_job_id for record in active_records(run_dir)}
    neither_active_nor_terminal = [
        record.atlas_job_id
        for record in selected
        if record.atlas_job_id not in active_ids and not record.finalized
    ]
    if neither_active_nor_terminal:
        raise RecoverableActionError(
            "wait_for_jobs requires active or terminal jobs; unresolved non-active IDs: "
            + ", ".join(neither_active_nor_terminal)
        )

    terminal_ids = {record.atlas_job_id for record in selected if record.finalized}
    already_satisfied = (
        action.resume_mode == "any_terminal" and bool(terminal_ids)
    ) or (
        action.resume_mode == "all_terminal"
        and len(terminal_ids) == len(action.job_ids)
    )
    if already_satisfied or not (set(action.job_ids) & active_ids):
        raise RecoverableActionError(
            "wait_for_jobs condition is already satisfied; inspect the terminal job "
            "outputs and choose the next action"
        )

    state.status = "jobs_active"
    state.wait_condition = JobWaitCondition(
        job_ids=action.job_ids,
        resume_mode=action.resume_mode,
        message=action.message,
        created_at=utc_now_iso(),
    )
    write_runtime_state(run_dir, state)
    append_run_event(
        run_dir,
        "wait_for_jobs",
        job_ids=action.job_ids,
        resume_mode=action.resume_mode,
        message=action.message,
        context_paths=action.context_paths,
    )
    arm_monitor(
        run_dir,
        Path(__file__).resolve().parents[2],
        config.poll_minutes,
        python_path=config.orchestrator_python,
        scheduler=scheduler,
    )


def handle_submit_jobs(
    config: AtlasConfig,
    run_dir: Path,
    action: SubmitJobsAction,
    scheduler: JobScheduler,
    backend: BackendCollection,
) -> None:
    # --- Preflight: all recoverable checks before any filesystem mutations ---

    if len(action.jobs) > config.resource_caps.max_jobs_per_batch:
        raise RecoverableActionError(
            f"submit_jobs exceeds max_jobs_per_batch "
            f"(requested {len(action.jobs)}, cap is {config.resource_caps.max_jobs_per_batch})"
        )

    state = read_runtime_state(run_dir)
    if state is None:
        raise RuntimeError("runtime_state.json is missing")

    nodes = config.resource_caps.nodes
    used = state.used_cpu_hours

    existing_batch_ids = {b.batch_id for b in read_job_batches(run_dir)}
    if action.batch_id in existing_batch_ids:
        raise RecoverableActionError(
            f"batch_id {action.batch_id!r} already exists in job_batches.jsonl"
        )
    existing_records = iter_job_records(run_dir)
    current_active = len(active_records(run_dir))
    if current_active + len(action.jobs) > config.resource_caps.max_active_jobs_per_run:
        raise RecoverableActionError(
            f"submit_jobs would exceed max_active_jobs_per_run "
            f"({current_active} active + {len(action.jobs)} new > "
            f"{config.resource_caps.max_active_jobs_per_run})"
        )

    prepared_by_path = {}
    selected_by_path = {}
    protected_dirs = [
        Path(record.host_job_dir).resolve()
        for record in existing_records
        if not record.resume_synced
    ]
    for job in action.jobs:
        job_dir = sandbox_path_to_host_simulation_dir(run_dir, job.calculation_path)
        resolved_dir = job_dir.resolve()
        if any(
            resolved_dir == path
            or resolved_dir in path.parents
            or path in resolved_dir.parents
            for path in protected_dirs
        ):
            raise RecoverableActionError(
                f"Job directory {job.calculation_path!r} overlaps another new or "
                "unfinished calculation; use a separate attempt directory"
            )
        protected_dirs.append(resolved_dir)
        try:
            validate_resource_caps(job, config)
        except ValueError as exc:
            raise RecoverableActionError(str(exc)) from exc
        try:
            selected = select_calculation_backend(
                config, backend, job.calculation_backend
            )
            prepared = resolve_prepared_calculation(
                selected.prepare_for_submission(job, job_dir, config), config
            )
        except (CalculationBackendValidationError, ValueError) as exc:
            raise RecoverableActionError(str(exc)) from exc
        if prepared.resources.ntasks_per_node > config.resource_caps.ntasks_per_node:
            raise RecoverableActionError(
                f"{selected.name} calculation backend requested "
                f"{prepared.resources.ntasks_per_node} tasks per node for "
                f"{job.calculation_path}, exceeding cap "
                f"{config.resource_caps.ntasks_per_node}"
            )
        if (
            prepared.resources.ntasks_per_node * prepared.resources.cpus_per_task
            > config.resource_caps.ntasks_per_node * config.cpus_per_task
        ):
            raise RecoverableActionError(
                f"Resolved CPU width for {job.calculation_path} exceeds the configured allocation cap"
            )
        selected_by_path[job.calculation_path] = selected
        prepared_by_path[job.calculation_path] = prepared

    projected_cpu_hours = sum(
        projected_cpu_hours_for_request(
            nodes,
            prepared.resources.ntasks_per_node,
            prepared.resources.cpus_per_task,
            prepared.resources.time_limit,
        )
        for prepared in prepared_by_path.values()
    )
    reserved_cpu_hours = sum(
        record.projected_cpu_hours
        for record in existing_records
        if not record.resume_synced and not record.cache_hit
    )
    if (
        used + reserved_cpu_hours + projected_cpu_hours
        > config.budget.total_cpu_hours * config.budget.hard_refusal_multiplier
    ):
        raise RecoverableActionError(
            f"submit_jobs would exceed CPU budget "
            f"(used {used:.1f} + reserved {reserved_cpu_hours:.1f} + projected {projected_cpu_hours:.1f} > "
            f"{config.budget.total_cpu_hours * config.budget.hard_refusal_multiplier:.1f} hours)"
        )

    # --- Durable submission phase ---

    existing_ids = [record.atlas_job_id for record in existing_records]

    work_items = []
    new_job_ids: list[str] = []
    for job in action.jobs:
        prepared = prepared_by_path[job.calculation_path]
        atlas_job_id = next_atlas_job_id(existing_ids + new_job_ids)
        new_job_ids.append(atlas_job_id)
        record = create_job_record(
            atlas_job_id=atlas_job_id,
            batch_id=action.batch_id,
            job=job,
            run_dir=run_dir,
            nodes=nodes,
            prepared=prepared,
            cpus_per_task=prepared.resources.cpus_per_task,
        )
        write_job_record(run_dir, record)
        work_items.append((job, prepared, record))

    append_job_batch(
        run_dir,
        JobBatchRecord(
            batch_id=action.batch_id,
            resume_mode=action.resume_mode,
            job_ids=new_job_ids,
            created_at=utc_now_iso(),
            notes=action.notes,
        ),
    )

    monitor_armed = False
    submitted_ids: list[str] = []
    for index, (job, prepared, record) in enumerate(work_items):
        selected = selected_by_path[job.calculation_path]
        job_dir = sandbox_path_to_host_simulation_dir(run_dir, job.calculation_path)
        try:
            job_dir.mkdir(parents=True, exist_ok=True)
            if selected.try_restore_cache(
                prepared=prepared,
                job_dir=job_dir,
                record=record,
                run_dir=run_dir,
                config=config,
            ):
                write_job_record(run_dir, record)
                continue
            selected.finalize_for_submission(
                prepared=prepared,
                job_dir=job_dir,
                config=config,
            )
            scheduler_job_id = scheduler.submit_job(
                job,
                job_dir,
                nodes=nodes,
                resources=prepared.resources,
                launch=prepared.launch,
                run_dir=run_dir,
                dry_run=False,
            )
            if not scheduler_job_id:
                raise RuntimeError("scheduler submission returned an empty job ID")
            record.scheduler_job_id = scheduler_job_id
            record.state = "SUBMITTED"
            write_job_record(run_dir, record)
            submitted_ids.append(record.atlas_job_id)
        except Exception as exc:
            failed_ids: list[str] = []
            for _, _, pending_record in work_items[index:]:
                if pending_record.scheduler_job_id:
                    continue
                pending_record.state = "FAILED"
                pending_record.finalized = True
                pending_record.resume_synced = True
                pending_record.actual_cpu_hours = 0.0
                pending_record.details["accounting_source"] = "not_submitted"
                pending_record.details["submission_error"] = str(exc)
                write_job_record(run_dir, pending_record)
                failed_ids.append(pending_record.atlas_job_id)
            append_run_event(
                run_dir,
                "partial_submission",
                batch_id=action.batch_id,
                submitted_job_ids=submitted_ids,
                failed_job_ids=failed_ids,
                error=str(exc),
            )
            raise RecoverableActionError(
                f"batch {action.batch_id!r} was only partially submitted; "
                f"submitted={submitted_ids}, submission_failed={failed_ids}. "
                "Use a new batch_id for any replacement submissions. "
                f"Scheduler error: {exc}"
            ) from exc

        if record.scheduler_job_id and not monitor_armed:
            state.status = "jobs_active"
            state.active_batch_ids = sorted(
                set(state.active_batch_ids + [action.batch_id])
            )
            write_runtime_state(run_dir, state)
            arm_monitor(
                run_dir,
                Path(__file__).resolve().parents[2],
                config.poll_minutes,
                python_path=config.orchestrator_python,
                scheduler=scheduler,
            )
            monitor_armed = True

    state.status = "jobs_active"
    state.active_batch_ids = sorted(set(state.active_batch_ids + [action.batch_id]))
    write_runtime_state(run_dir, state)
    if not monitor_armed:
        arm_monitor(
            run_dir,
            Path(__file__).resolve().parents[2],
            config.poll_minutes,
            python_path=config.orchestrator_python,
            scheduler=scheduler,
        )
