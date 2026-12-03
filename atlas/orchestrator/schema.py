from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


RuntimeStatus = Literal[
    "initialized",
    "jobs_active",
    "agent_retry_pending",
    "stopped",
    "escalated",
    "succeeded",
    "fatal_error",
]


class ModelUsage(BaseModel):
    """Accumulated token counts for a single model within a run."""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0


class AgentRetryState(BaseModel):
    """Persisted retry state after in-process model attempts are exhausted."""

    attempt: int = Field(ge=1)
    last_failure_category: str
    last_error_type: str
    last_error: str
    scheduled_at: str


class AccountingSummary(BaseModel):
    schema_version: int = 1
    run_id: str
    created_at: str
    terminal_status: Literal["succeeded", "escalated", "fatal_error", "stopped"] | None = None
    scheduler_type: str | None = None
    dft_gradient_calls: int | None = None
    mlip_calls: int | None = None
    force_evidence_complete: bool
    hardware: dict[str, Any]
    tokens: dict[str, Any]
    jobs: list[dict[str, Any]]
    notes: list[str] = Field(default_factory=list)


class ExecutionProvenanceRecord(BaseModel):
    event: Literal["start", "restart", "dry_run"]
    timestamp: str
    config_sha256: str
    runtime: dict[str, Any]
    skills: dict[str, Any]


class JobWaitCondition(BaseModel):
    job_ids: list[str] = Field(min_length=1)
    resume_mode: Literal["all_terminal", "any_terminal"]
    message: str
    created_at: str


class RuntimeState(BaseModel):
    run_id: str
    calculation_backend: str | None = None
    calculation_backends: list[str] = Field(default_factory=list)
    status: RuntimeStatus = "initialized"
    created_at: str
    updated_at: str
    run_dir: str
    used_cpu_hours: float = 0.0
    active_batch_ids: list[str] = Field(default_factory=list)
    wait_condition: JobWaitCondition | None = None
    resume_pending: bool = False
    agent_retry: AgentRetryState | None = None
    terminal_report_path: str | None = None
    stop_reason: str | None = None
    # API spend tracking (populated by the orchestrator after each agent invocation)
    per_model_token_usage: dict[str, ModelUsage] = Field(default_factory=dict)
    total_api_spend_usd: float | None = 0.0


class JobBatchRecord(BaseModel):
    batch_id: str
    resume_mode: Literal["all_terminal", "any_terminal"]
    job_ids: list[str]
    created_at: str
    status: Literal["open", "resume_ready", "closed"] = "open"
    notes: str | None = None


class JobRecord(BaseModel):
    atlas_job_id: str
    batch_id: str
    job_name: str
    calculation_path: str
    host_job_dir: str
    group_id: str
    calculation_backend: str | None = None
    calculation_type: str | None = None
    nodes: int
    ntasks_per_node: int
    cpus_per_task: int | None = None
    time_limit: str
    projected_cpu_hours: float
    actual_cpu_hours: float | None = None
    state: str = "CREATED"
    scheduler_job_id: str | None = None
    cache_key: str | None = None
    cache_hit: bool = False
    finalized: bool = False
    resume_synced: bool = False
    created_at: str
    updated_at: str
    details: dict[str, Any] = Field(default_factory=dict)


class CacheEvent(BaseModel):
    event_type: Literal["hit", "miss", "store", "skip"]
    atlas_job_id: str
    cache_key: str
    timestamp: str
    calculation_backend: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class MonitorControl(BaseModel):
    stop_requested: bool = False
    reason: str | None = None
    updated_at: str
    read_error: str | None = None


class TerminalReport(BaseModel):
    status: Literal["succeeded", "escalated", "fatal_error"]
    run_id: str
    calculation_backend: str | None = None
    calculation_backends: list[str] = Field(default_factory=list)
    created_at: str
    total_actual_cpu_hours: float = 0.0
    # API spend summary (recomputed from per_model_token_usage at terminal-report time)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cached_tokens: int = 0
    total_reasoning_tokens: int = 0
    total_api_spend_usd: float | None = 0.0
    payload: dict[str, Any]
