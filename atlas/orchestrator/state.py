from __future__ import annotations

from pathlib import Path
from typing import Any

from atlas.orchestrator.schema import (
    JobBatchRecord,
    JobRecord,
    MonitorControl,
    RuntimeState,
    TerminalReport,
)
from atlas.utils.jsonl import append_jsonl, read_json, write_json
from atlas.utils.pricing import compute_cost_usd, load_cached_pricing
from atlas.utils.time import utc_now_iso


def artifacts_dir(run_dir: Path) -> Path:
    return run_dir / "artifacts"


def monitor_dir(run_dir: Path) -> Path:
    return run_dir / ".atlas_monitor"


def runtime_state_path(run_dir: Path) -> Path:
    return artifacts_dir(run_dir) / "runtime_state.json"


def job_records_dir(run_dir: Path) -> Path:
    return artifacts_dir(run_dir) / "job_records"


def job_record_path(run_dir: Path, atlas_job_id: str) -> Path:
    return job_records_dir(run_dir) / f"{atlas_job_id}.json"


def read_runtime_state(run_dir: Path) -> RuntimeState | None:
    payload = read_json(runtime_state_path(run_dir))
    return RuntimeState.model_validate(payload) if payload else None


def write_runtime_state(run_dir: Path, state: RuntimeState) -> Path:
    state.updated_at = utc_now_iso()
    payload = state.model_dump(exclude_none=True)
    payload["total_api_spend_usd"] = state.total_api_spend_usd
    return write_json(runtime_state_path(run_dir), payload)


def initialize_run_layout(
    run_dir: Path,
    run_id: str,
    calculation_backend: str | None = None,
    calculation_backends: list[str] | None = None,
) -> RuntimeState:
    for path in [
        artifacts_dir(run_dir),
        run_dir / "simulation_directory",
        monitor_dir(run_dir),
        job_records_dir(run_dir),
        artifacts_dir(run_dir) / "agent_iterations",
    ]:
        path.mkdir(parents=True, exist_ok=True)
    now = utc_now_iso()
    state = RuntimeState(
        run_id=run_id,
        calculation_backend=calculation_backend,
        calculation_backends=calculation_backends
        or ([calculation_backend] if calculation_backend else []),
        run_dir=str(run_dir),
        created_at=now,
        updated_at=now,
    )
    write_runtime_state(run_dir, state)
    return state


def append_run_event(run_dir: Path, event_type: str, **payload: Any) -> Path:
    return append_jsonl(
        artifacts_dir(run_dir) / "run_events.jsonl",
        {"timestamp": utc_now_iso(), "event_type": event_type, **payload},
    )


def append_execution_provenance(run_dir: Path, config, event: str) -> Path:
    from atlas.orchestrator.schema import ExecutionProvenanceRecord
    from atlas.utils.provenance import file_sha256, source_fingerprint

    record = ExecutionProvenanceRecord(
        event=event,
        timestamp=utc_now_iso(),
        config_sha256=file_sha256(run_dir / "config.yaml"),
        runtime=source_fingerprint(Path(__file__).resolve().parents[1]),
        skills=source_fingerprint(config.skills_dir),
    )
    return append_jsonl(
        artifacts_dir(run_dir) / "execution_provenance.jsonl", record.model_dump()
    )


def append_agent_turn(run_dir: Path, payload: dict[str, Any]) -> Path:
    return append_jsonl(
        artifacts_dir(run_dir) / "agent_turns.jsonl",
        {"timestamp": utc_now_iso(), **payload},
    )


def append_job_batch(run_dir: Path, record: JobBatchRecord) -> Path:
    return append_jsonl(
        artifacts_dir(run_dir) / "job_batches.jsonl",
        record.model_dump(exclude_none=True),
    )


def read_job_batches(run_dir: Path) -> list[JobBatchRecord]:
    path = artifacts_dir(run_dir) / "job_batches.jsonl"
    if not path.exists():
        return []
    records: list[JobBatchRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(JobBatchRecord.model_validate_json(line))
    return records


def update_batch_statuses(run_dir: Path, batch_ids: set[str], status: str) -> None:
    path = artifacts_dir(run_dir) / "job_batches.jsonl"
    if not path.exists() or not batch_ids:
        return
    batches = read_job_batches(run_dir)
    lines = []
    for batch in batches:
        if batch.batch_id in batch_ids:
            batch = batch.model_copy(update={"status": status})
        lines.append(batch.model_dump_json(exclude_none=False))
    path.write_text("\n".join(lines) + "\n" if lines else "", encoding="utf-8")


def write_job_record(run_dir: Path, record: JobRecord) -> Path:
    record.updated_at = utc_now_iso()
    return write_json(job_record_path(run_dir, record.atlas_job_id), record.model_dump(exclude_none=True))


def read_job_record(run_dir: Path, atlas_job_id: str) -> JobRecord:
    return JobRecord.model_validate(read_json(job_record_path(run_dir, atlas_job_id)))


def iter_job_records(run_dir: Path) -> list[JobRecord]:
    directory = job_records_dir(run_dir)
    if not directory.exists():
        return []
    return [
        JobRecord.model_validate(read_json(path))
        for path in sorted(directory.glob("*.json"))
    ]


def write_monitor_control(run_dir: Path, stop_requested: bool, reason: str | None = None) -> Path:
    payload = MonitorControl(
        stop_requested=stop_requested,
        reason=reason,
        updated_at=utc_now_iso(),
    )
    return write_json(monitor_dir(run_dir) / "control.json", payload.model_dump(exclude_none=True))


def read_monitor_control(run_dir: Path) -> MonitorControl:
    path = monitor_dir(run_dir) / "control.json"
    payload = read_json(path)
    if payload is None:
        return MonitorControl(stop_requested=False, updated_at=utc_now_iso())
    try:
        return MonitorControl.model_validate(payload)
    except Exception:
        return MonitorControl(
            stop_requested=True,
            updated_at=utc_now_iso(),
            read_error="Unable to parse control.json",
        )


def estimate_total_api_spend(state: RuntimeState, pricing: dict) -> float | None:
    if not state.per_model_token_usage:
        return state.total_api_spend_usd
    total = 0.0
    for model, usage in state.per_model_token_usage.items():
        cost = compute_cost_usd(model, usage.input_tokens, usage.output_tokens, usage.cached_tokens, pricing)
        if cost is None:
            return None
        total += cost
    return total


def write_terminal_report(run_dir: Path, run_id: str, status: str, payload: dict[str, Any]) -> Path:
    state = read_runtime_state(run_dir)

    # Recompute API spend from stored token counts and the latest cached pricing.
    # No network call — load_cached_pricing reads the local snapshot written at run start.
    pricing = load_cached_pricing(run_dir)
    total_input_tokens = 0
    total_output_tokens = 0
    total_cached_tokens = 0
    total_reasoning_tokens = 0
    total_api_spend_usd = estimate_total_api_spend(state, pricing) if state else 0.0
    if state:
        for usage in state.per_model_token_usage.values():
            total_input_tokens += usage.input_tokens
            total_output_tokens += usage.output_tokens
            total_cached_tokens += usage.cached_tokens
            total_reasoning_tokens += usage.reasoning_tokens

    report = TerminalReport(
        status=status,
        run_id=run_id,
        calculation_backend=state.calculation_backend if state else None,
        calculation_backends=(state.calculation_backends or ([state.calculation_backend] if state.calculation_backend else [])) if state else [],
        created_at=utc_now_iso(),
        total_actual_cpu_hours=state.used_cpu_hours if state else 0.0,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        total_cached_tokens=total_cached_tokens,
        total_reasoning_tokens=total_reasoning_tokens,
        total_api_spend_usd=total_api_spend_usd,
        payload=payload,
    )
    path = artifacts_dir(run_dir) / "terminal_report.json"
    report_data = report.model_dump(exclude_none=True)
    report_data["total_api_spend_usd"] = total_api_spend_usd
    write_json(path, report_data)
    if state:
        state.total_api_spend_usd = total_api_spend_usd
        state.status = status  # type: ignore[assignment]
        state.terminal_report_path = str(path)
        write_runtime_state(run_dir, state)
    from atlas.orchestrator.accounting import accounting_after_terminal
    accounting_after_terminal(run_dir)
    return path
