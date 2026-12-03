"""Abstract job-scheduler contract.

Every concrete scheduler backend (SLURM, Azure Batch, …) implements
``JobScheduler`` and maps its native states to the canonical ``JobState``
vocabulary defined here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from atlas.calculation_backends.types import LaunchSpec, ResourceRequest
    from atlas.core.schema import AtlasJobSpec


# ---------------------------------------------------------------------------
# Canonical job-state vocabulary
# ---------------------------------------------------------------------------


class JobState(str, Enum):
    """Normalised states every scheduler backend must map to.

    The value of each member is the string stored in job records, so
    ``JobState.RUNNING == "RUNNING"`` and ``JobState.RUNNING.value == "RUNNING"``
    both hold.
    """

    # Actively queued or executing
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    CONFIGURING = "CONFIGURING"
    COMPLETING = "COMPLETING"
    SUSPENDED = "SUSPENDED"
    RESIZING = "RESIZING"
    STAGE_OUT = "STAGE_OUT"
    SIGNALING = "SIGNALING"

    # Successful terminal
    COMPLETED = "COMPLETED"

    # Unsuccessful terminal
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMEOUT = "TIMEOUT"
    PREEMPTED = "PREEMPTED"
    NODE_FAIL = "NODE_FAIL"
    BOOT_FAIL = "BOOT_FAIL"
    DEADLINE = "DEADLINE"
    OUT_OF_MEMORY = "OUT_OF_MEMORY"

    # Local-only states (never returned by a live scheduler query, but still
    # represent in-flight work from the orchestrator's perspective)
    UNKNOWN = "UNKNOWN"
    CREATED = "CREATED"
    SUBMITTED = "SUBMITTED"


# Convenience sets (plain strings so ``state in ACTIVE_STATES`` keeps working).
# CREATED and SUBMITTED are included so that ``is_active()`` is consistent with
# the orchestrator's view of in-flight jobs (records that haven't yet received
# a scheduler-assigned ID are still "active" from the run's perspective).
ACTIVE_STATES: set[str] = {
    JobState.PENDING.value,
    JobState.RUNNING.value,
    JobState.CONFIGURING.value,
    JobState.COMPLETING.value,
    JobState.SUSPENDED.value,
    JobState.RESIZING.value,
    JobState.STAGE_OUT.value,
    JobState.SIGNALING.value,
    JobState.CREATED.value,
    JobState.SUBMITTED.value,
}

SUCCESS_STATES: set[str] = {JobState.COMPLETED.value}

TERMINAL_FAILURE_STATES: set[str] = {
    JobState.FAILED.value,
    JobState.CANCELLED.value,
    JobState.TIMEOUT.value,
    JobState.PREEMPTED.value,
    JobState.NODE_FAIL.value,
    JobState.BOOT_FAIL.value,
    JobState.DEADLINE.value,
    JobState.OUT_OF_MEMORY.value,
}

# Union of all states that mark a job as done (success or failure)
TERMINAL_STATES: set[str] = SUCCESS_STATES | TERMINAL_FAILURE_STATES


# ---------------------------------------------------------------------------
# Cancel result
# ---------------------------------------------------------------------------


@dataclass
class CancelResult:
    """Structured outcome of a ``cancel_job`` call."""

    cancelled_ids: list[str] = field(default_factory=list)
    failed_ids: list[str] = field(default_factory=list)
    return_code: int = 0
    message: str = ""


# ---------------------------------------------------------------------------
# Abstract scheduler
# ---------------------------------------------------------------------------


class JobScheduler(ABC):
    """Contract every scheduler backend must implement."""

    # Subclasses can tighten these sets if their backend supports fewer states.
    ACTIVE_STATES: set[str] = ACTIVE_STATES
    SUCCESS_STATES: set[str] = SUCCESS_STATES
    TERMINAL_FAILURE_STATES: set[str] = TERMINAL_FAILURE_STATES
    TERMINAL_STATES: set[str] = TERMINAL_STATES

    # --- State query ---

    @abstractmethod
    def get_job_state(self, scheduler_job_id: str) -> str | None:
        """Return the current state of *scheduler_job_id* as a canonical string.

        Must return one of the ``JobState`` values, or ``None`` if the backend
        cannot determine the state.
        """

    # --- Submission ---

    @abstractmethod
    def submit_job(
        self,
        job: AtlasJobSpec,
        job_dir: Path,
        *,
        nodes: int,
        resources: ResourceRequest,
        launch: LaunchSpec,
        run_dir: Path | None = None,
        dry_run: bool = False,
    ) -> str | None:
        """Submit *job* and return a scheduler-assigned job ID.

        Returns ``None`` when *dry_run* is ``True``.
        """

    # --- Cancellation ---

    @abstractmethod
    def cancel_job(self, scheduler_job_id: str) -> CancelResult:
        """Cancel a single job and return a structured result."""

    # --- CPU accounting ---

    @abstractmethod
    def get_actual_cpu_hours(
        self,
        scheduler_job_id: str,
        job_dir: Path,
        *,
        nodes: int,
        ntasks_per_node: int,
    ) -> float | None:
        """Return actual CPU hours consumed by a completed job.

        Returns ``None`` when the backend cannot determine usage; callers
        should fall back to the projected estimate.
        """

    # --- Monitor lifecycle ---

    @abstractmethod
    def arm_monitor(
        self,
        run_dir: Path,
        project_root: Path,
        poll_minutes: int,
        python_path: Path | None = None,
    ) -> None:
        """Set up the scheduler-specific polling mechanism (e.g. cron for SLURM)."""

    @abstractmethod
    def disarm_monitor(self, run_dir: Path) -> None:
        """Tear down the scheduler-specific polling mechanism."""

    # --- Convenience helpers (non-abstract) ---

    def is_active(self, state: str) -> bool:
        return state in self.ACTIVE_STATES

    def is_success(self, state: str) -> bool:
        return state in self.SUCCESS_STATES

    def is_terminal_failure(self, state: str) -> bool:
        return state in self.TERMINAL_FAILURE_STATES

    def is_terminal(self, state: str) -> bool:
        return state in self.TERMINAL_STATES
