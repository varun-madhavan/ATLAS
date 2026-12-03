from __future__ import annotations

import fcntl
import json
import os
import subprocess
from pathlib import Path

from atlas.calculation_backends import BackendCollection, select_calculation_backend
from atlas.config import AtlasConfig, load_atlas_config
from atlas.env import current_orchestrator_python
from atlas.orchestrator.schema import JobRecord, RuntimeState
from atlas.orchestrator.state import (
    append_run_event,
    iter_job_records,
    monitor_dir,
    read_job_batches,
    read_monitor_control,
    read_runtime_state,
    update_batch_statuses,
    write_job_record,
    write_monitor_control,
    write_runtime_state,
)
from atlas.orchestrator.submission import copy_retained_outputs
from atlas.scheduler import ACTIVE_STATES, SUCCESS_STATES, TERMINAL_STATES, JobScheduler
from atlas.utils.time import local_now_iso, utc_now_iso


def arm_monitor(
    run_dir: Path,
    project_root: Path,
    poll_minutes: int,
    python_path: Path | None = None,
    *,
    scheduler: JobScheduler,
) -> None:
    write_monitor_control(run_dir, stop_requested=False, reason="monitor_armed")
    (monitor_dir(run_dir) / "monitor.log").parent.mkdir(parents=True, exist_ok=True)
    scheduler.arm_monitor(
        run_dir=run_dir,
        project_root=project_root,
        poll_minutes=poll_minutes,
        python_path=python_path,
    )


def disarm_monitor(
    run_dir: Path,
    reason: str = "monitor_disarmed",
    *,
    scheduler: JobScheduler,
) -> None:
    write_monitor_control(run_dir, stop_requested=True, reason=reason)
    try:
        scheduler.disarm_monitor(run_dir)
    except Exception as exc:
        append_run_event(run_dir, "cron_remove_failed", error=str(exc))


def refresh_job_states(
    run_dir: Path, *, scheduler: JobScheduler
) -> list[JobRecord]:
    records = iter_job_records(run_dir)
    for record in records:
        if record.finalized or record.cache_hit:
            continue
        state = scheduler.get_job_state(record.scheduler_job_id or "")
        if not state:
            print(
                f"[{local_now_iso()}] Job {record.atlas_job_id} "
                f"(scheduler ID: {record.scheduler_job_id}) query failed / state not found."
            )
            continue
        if record.state != state:
            print(
                f"[{local_now_iso()}] Job {record.atlas_job_id} "
                f"(scheduler ID: {record.scheduler_job_id}) "
                f"state transition: {record.state} -> {state}"
            )
        else:
            print(
                f"[{local_now_iso()}] Job {record.atlas_job_id} "
                f"(scheduler ID: {record.scheduler_job_id}) state check: {state}"
            )
        record.state = state
        record.finalized = state in TERMINAL_STATES
        record.updated_at = utc_now_iso()
        write_job_record(run_dir, record)
    return iter_job_records(run_dir)


def finalize_terminal_jobs(
    run_dir: Path,
    config: AtlasConfig,
    records: list[JobRecord] | None = None,
    *,
    scheduler: JobScheduler,
    backend: BackendCollection,
) -> list[JobRecord]:
    state = read_runtime_state(run_dir)
    records = records if records is not None else iter_job_records(run_dir)
    for record in records:
        if not record.finalized or record.resume_synced:
            continue
        selected = select_calculation_backend(config, backend, record.calculation_backend)
        record.calculation_backend = selected.name
        if record.cpus_per_task is None:
            record.cpus_per_task = config.cpus_per_task
        job_dir = Path(record.host_job_dir)
        copied_outputs = copy_retained_outputs(
            job_dir,
            job_dir,
            selected.should_retain_artifact,
        )
        record.resume_synced = True
        record.details["synced_outputs"] = copied_outputs
        if not record.cache_hit and state:
            actual = scheduler.get_actual_cpu_hours(
                record.scheduler_job_id or "",
                job_dir,
                nodes=record.nodes,
                ntasks_per_node=record.ntasks_per_node,
            )
            if actual is not None:
                record.details.update(
                    {
                        "accounting_source": "scheduler",
                        "accounting_is_estimate": False,
                        "accounting_allocated_width": (
                            record.nodes * record.ntasks_per_node * record.cpus_per_task
                        ),
                        "accounting_formula_version": "scheduler-reported-v1",
                    }
                )
            if actual is None:
                actual = selected.fallback_actual_cpu_hours(
                    record=record,
                    job_dir=job_dir,
                )
            if actual is None:
                actual = record.projected_cpu_hours
                record.details.update(
                    {
                        "accounting_source": "projected_upper_bound",
                        "accounting_is_estimate": True,
                        "accounting_allocated_width": (
                            record.nodes * record.ntasks_per_node * record.cpus_per_task
                        ),
                        "accounting_formula_version": "atlas-projected-v1",
                    }
                )
            record.actual_cpu_hours = actual
        if record.state in SUCCESS_STATES and not record.cache_hit:
            selected.store_successful_job(
                job_dir=job_dir,
                record=record,
                run_dir=run_dir,
                config=config,
            )
        write_job_record(run_dir, record)
    records = iter_job_records(run_dir)
    if state:
        # Records are the durable accounting source. Rebuild the aggregate even
        # when all records were synced by a tick interrupted before its state
        # write; otherwise those charges disappear permanently on retry.
        state.used_cpu_hours = sum(
            record.actual_cpu_hours or 0.0
            for record in records
            if record.resume_synced and not record.cache_hit
        )
        write_runtime_state(run_dir, state)
    return records


def active_records(run_dir: Path) -> list[JobRecord]:
    return [
        record
        for record in iter_job_records(run_dir)
        if not record.finalized and record.state in ACTIVE_STATES
    ]


def should_resume_any_batch(run_dir: Path, records: list[JobRecord]) -> bool:
    open_batches = {
        batch.batch_id: batch
        for batch in read_job_batches(run_dir)
        if batch.status != "closed"
    }
    by_batch: dict[str, list[JobRecord]] = {}
    for record in records:
        if record.batch_id in open_batches:
            by_batch.setdefault(record.batch_id, []).append(record)
    for batch_id, batch_records in by_batch.items():
        mode = open_batches[batch_id].resume_mode
        if mode == "any_terminal" and any(record.finalized for record in batch_records):
            return True
        if mode == "all_terminal" and all(record.finalized for record in batch_records):
            return True
    return False


def _resume_triggering_batch_ids(run_dir: Path, records: list[JobRecord]) -> set[str]:
    open_batches = {
        batch.batch_id: batch
        for batch in read_job_batches(run_dir)
        if batch.status != "closed"
    }
    by_batch: dict[str, list[JobRecord]] = {}
    for record in records:
        if record.batch_id in open_batches:
            by_batch.setdefault(record.batch_id, []).append(record)
    triggered: set[str] = set()
    for batch_id, batch_records in by_batch.items():
        mode = open_batches[batch_id].resume_mode
        if mode == "any_terminal" and any(record.finalized for record in batch_records):
            triggered.add(batch_id)
        elif mode == "all_terminal" and all(record.finalized for record in batch_records):
            triggered.add(batch_id)
    return triggered


def _wait_condition_status(
    state: RuntimeState | None, records: list[JobRecord]
) -> tuple[bool, str | None]:
    if state is None or state.wait_condition is None:
        return False, None
    wait = state.wait_condition
    by_id = {record.atlas_job_id: record for record in records}
    missing = sorted(set(wait.job_ids) - by_id.keys())
    if missing:
        return True, f"waited job records are missing: {', '.join(missing)}"
    finalized = [by_id[job_id].finalized for job_id in wait.job_ids]
    if wait.resume_mode == "any_terminal" and any(finalized):
        return True, "at least one waited job is terminal"
    if wait.resume_mode == "all_terminal" and all(finalized):
        return True, "all waited jobs are terminal"
    return False, None


def _rearm_delayed_monitor(
    run_dir: Path, project_root: Path, config: AtlasConfig, scheduler: JobScheduler
) -> None:
    if config.scheduler_type != "slurm" or config.slurm.monitor_execution != "sbatch":
        return
    state = read_runtime_state(run_dir)
    if read_monitor_control(run_dir).stop_requested or (
        state and state.status in {"succeeded", "fatal_error", "escalated", "stopped"}
    ):
        return
    if (
        active_records(run_dir)
        or any(batch.status != "closed" for batch in read_job_batches(run_dir))
        or (state and (state.wait_condition or state.resume_pending or state.status == "agent_retry_pending"))
    ):
        scheduler.arm_monitor(
            run_dir, project_root, config.poll_minutes, config.orchestrator_python
        )


def tick_monitor(
    run_dir: Path,
    project_root: Path,
    *,
    scheduler: JobScheduler,
    backend: BackendCollection,
) -> int:
    print(f"[{local_now_iso()}] Tick monitor started for run: {run_dir.name}")

    # Load config first so the scheduler is available for early-exit disarm.
    config = load_atlas_config(run_dir / "config.yaml")

    control = read_monitor_control(run_dir)
    if control.stop_requested:
        print(
            f"[{local_now_iso()}] Stop requested via control flag. "
            f"Reason: {control.reason or 'None'}"
        )
        try:
            scheduler.disarm_monitor(run_dir)
        except Exception as exc:
            print(f"[{local_now_iso()}] Failed to remove scheduler entry: {exc}")
        return 0

    lock_path = monitor_dir(run_dir) / "tick.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w", encoding="utf-8") as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"[{local_now_iso()}] Tick monitor already running (lock held).")
            _rearm_delayed_monitor(run_dir, project_root, config, scheduler)
            return 0

        # Queue a successor before work so a killed/failed tick does not end the chain.
        _rearm_delayed_monitor(run_dir, project_root, config, scheduler)
        try:
            state = read_runtime_state(run_dir)
            if state and state.status in {
                "succeeded",
                "fatal_error",
                "escalated",
                "stopped",
            }:
                print(
                    f"[{local_now_iso()}] Run status is terminal ({state.status}). "
                    "Disarming monitor."
                )
                disarm_monitor(
                    run_dir,
                    reason=f"run_already_terminal:{state.status}",
                    scheduler=scheduler,
                )
                return 0

            if state and state.status == "agent_retry_pending":
                attempt = state.agent_retry.attempt if state.agent_retry else "unknown"
                print(
                    f"[{local_now_iso()}] Agent retry {attempt} is pending - "
                    "triggering orchestrator restart."
                )
                rc = restart_atlas(run_dir, project_root)
                print(
                    f"[{local_now_iso()}] Orchestrator restart completed with exit code {rc}"
                )
                return rc

            print(f"[{local_now_iso()}] Refreshing job states...")
            records = finalize_terminal_jobs(
                run_dir,
                config,
                refresh_job_states(run_dir, scheduler=scheduler),
                scheduler=scheduler,
                backend=backend,
            )

            active = active_records(run_dir)
            print(
                f"[{local_now_iso()}] Refresh complete. "
                f"{len(records)} job records total. {len(active)} active jobs remaining."
            )

            state = read_runtime_state(run_dir)
            batch_ids = _resume_triggering_batch_ids(run_dir, records)
            wait_ready, wait_reason = _wait_condition_status(state, records)
            if batch_ids or wait_ready or (state and state.resume_pending):
                print(
                    f"[{local_now_iso()}] Resume condition satisfied "
                    f"(batches={batch_ids}, wait={wait_reason}) - "
                    "triggering orchestrator restart."
                )
                if (
                    state
                    and config.scheduler_type == "slurm"
                    and config.slurm.monitor_execution == "sbatch"
                ):
                    # Persist before closing triggers: the allocation may be killed
                    # while its child agent is still running.
                    state.resume_pending = True
                    write_runtime_state(run_dir, state)
                update_batch_statuses(run_dir, batch_ids, "closed")
                pending_wait = state.wait_condition if state is not None else None
                if (
                    wait_ready
                    and state is not None
                    and state.wait_condition is not None
                ):
                    wait = state.wait_condition
                    state.wait_condition = None
                    write_runtime_state(run_dir, state)
                    append_run_event(
                        run_dir,
                        "wait_condition_satisfied",
                        job_ids=wait.job_ids,
                        resume_mode=wait.resume_mode,
                        reason=wait_reason,
                    )
                rc = restart_atlas(run_dir, project_root)
                print(
                    f"[{local_now_iso()}] Orchestrator restart completed with exit code {rc}"
                )
                if rc == 0:
                    restarted_state = read_runtime_state(run_dir)
                    if restarted_state and restarted_state.resume_pending:
                        restarted_state.resume_pending = False
                        write_runtime_state(run_dir, restarted_state)
                if (
                    rc != 0
                    and config.scheduler_type == "slurm"
                    and config.slurm.monitor_execution == "sbatch"
                ):
                    restarted_state = read_runtime_state(run_dir)
                    if restarted_state and restarted_state.status not in {
                        "succeeded",
                        "fatal_error",
                        "escalated",
                        "stopped",
                    }:
                        update_batch_statuses(run_dir, batch_ids, "open")
                        if (
                            pending_wait is not None
                            and restarted_state.wait_condition is None
                        ):
                            restarted_state.wait_condition = pending_wait
                            write_runtime_state(run_dir, restarted_state)
                return rc

            if not records or not active:
                print(
                    f"[{local_now_iso()}] No active jobs remaining. Disarming monitor."
                )
                disarm_monitor(run_dir, reason="no_active_jobs", scheduler=scheduler)
        finally:
            _rearm_delayed_monitor(run_dir, project_root, config, scheduler)
    print(f"[{local_now_iso()}] Tick monitor completed successfully.")
    return 0


def restart_atlas(run_dir: Path, project_root: Path) -> int:
    config = load_atlas_config(run_dir / "config.yaml")
    orchestrator_python = config.orchestrator_python or current_orchestrator_python()
    sandbox_python = config.sandbox_python or orchestrator_python
    cmd = [
        str(orchestrator_python),
        str(project_root / "run_atlas.py"),
        str(run_dir),
        "restart",
    ]
    env = os.environ.copy()
    env["OPENAI_AGENTS_PYTHON"] = str(sandbox_python)
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, env=env)
    restart_log = monitor_dir(run_dir) / "restart.log"
    restart_log.parent.mkdir(parents=True, exist_ok=True)
    with restart_log.open("a", encoding="utf-8") as handle:
        handle.write(f"=== {local_now_iso()} ===\n")
        handle.write(f"Command: {' '.join(cmd)}\n")
        handle.write(f"OPENAI_AGENTS_PYTHON: {sandbox_python}\n")
        handle.write(f"Return code: {proc.returncode}\n")
        handle.write("STDOUT:\n")
        handle.write(proc.stdout or "")
        handle.write("\nSTDERR:\n")
        handle.write(proc.stderr or "")
        handle.write("\n")
    return proc.returncode


def stop_monitor(
    run_dir: Path, reason: str = "user_requested", *, scheduler: JobScheduler
) -> None:
    write_monitor_control(run_dir, stop_requested=True, reason=reason)
    try:
        scheduler.disarm_monitor(run_dir)
    except Exception as exc:
        append_run_event(run_dir, "cron_remove_failed", error=str(exc))
    open_batch_ids = {b.batch_id for b in read_job_batches(run_dir) if b.status != "closed"}
    if open_batch_ids:
        update_batch_statuses(run_dir, open_batch_ids, "closed")
    cancelled: list[str] = []
    for record in iter_job_records(run_dir):
        if record.scheduler_job_id and not record.finalized:
            result = scheduler.cancel_job(record.scheduler_job_id)
            if result.failed_ids:
                append_run_event(
                    run_dir,
                    "cancel_failed",
                    scheduler_job_id=record.scheduler_job_id,
                    error=result.message,
                )
            record.state = "CANCELLED"
            record.finalized = True
            write_job_record(run_dir, record)
            cancelled.append(record.atlas_job_id)
    state = read_runtime_state(run_dir)
    if state:
        state.status = "stopped"
        state.stop_reason = reason
        write_runtime_state(run_dir, state)
    append_run_event(run_dir, "stop_requested", reason=reason, cancelled_jobs=cancelled)
    (monitor_dir(run_dir) / "stop.json").write_text(
        json.dumps({"reason": reason, "updated_at": utc_now_iso()}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    from atlas.orchestrator.accounting import accounting_after_terminal
    accounting_after_terminal(run_dir)
