"""ATLAS client for an external GPU queue that provides the arbiter CLI.

Each MPI rank uses one GPU. The CLI reports usage in GPU-hours and returns
canonical ATLAS state names. The run monitor uses cron.
"""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from atlas.calculation_backends.types import LaunchMode, RuntimeProfile
from atlas.scheduler import _cron
from atlas.scheduler.base import (
    ACTIVE_STATES,
    SUCCESS_STATES,
    TERMINAL_FAILURE_STATES,
    TERMINAL_STATES,
    CancelResult,
    JobScheduler,
)

if TYPE_CHECKING:
    from atlas.calculation_backends.types import LaunchSpec, ResourceRequest
    from atlas.config import BrevConfig
    from atlas.core.schema import AtlasJobSpec

_UNKNOWN = "UNKNOWN"
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


class BrevScheduler(JobScheduler):
    """Brev backend: submits into the per-box GPU arbiter over its CLI."""

    ACTIVE_STATES = ACTIVE_STATES
    SUCCESS_STATES = SUCCESS_STATES
    TERMINAL_FAILURE_STATES = TERMINAL_FAILURE_STATES
    TERMINAL_STATES = TERMINAL_STATES

    def __init__(self, brev_config: BrevConfig, *, run_id: str) -> None:
        self._cfg = brev_config
        self._run_id = run_id

    # ------------------------------------------------------------------
    # Arbiter CLI plumbing
    # ------------------------------------------------------------------

    def _arbiter(self, *args: str) -> subprocess.CompletedProcess:
        cmd = shlex.split(self._cfg.arbiter_cli)
        if self._cfg.arbiter_config:
            cmd += ["--config", self._cfg.arbiter_config]
        cmd += list(args)
        return subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            cwd=_PROJECT_ROOT,
        )

    # ------------------------------------------------------------------
    # State query
    # ------------------------------------------------------------------

    def get_job_state(self, scheduler_job_id: str) -> str | None:
        if not scheduler_job_id:
            return None
        try:
            proc = self._arbiter("state", scheduler_job_id)
        except FileNotFoundError:
            return None
        state = proc.stdout.strip()
        if proc.returncode != 0 or not state or state == _UNKNOWN:
            return None
        return state

    # ------------------------------------------------------------------
    # Submission
    # ------------------------------------------------------------------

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
        if launch.runtime_profile is RuntimeProfile.DEFAULT:
            if launch.mode is not LaunchMode.MPI:
                raise ValueError("default Brev submissions require LaunchMode.MPI")
        elif launch.mode is not LaunchMode.DIRECT:
            raise ValueError("ASE Brev submissions require LaunchMode.DIRECT")
        elif run_dir is None:
            raise ValueError("ASE Brev submissions require the full run directory")
        if dry_run:
            return None
        args = [
            "submit",
            "--run", self._run_id,
            "--job-dir", str(job_dir),
            "--type", job.calculation_type,
            "--ranks", str(resources.ntasks_per_node),
            "--time-limit", str(_time_limit_seconds(resources.time_limit)),
            "--profile", launch.runtime_profile.value,
            "--launch-mode", launch.mode.value,
        ]
        if run_dir is not None:
            args.extend(["--run-dir", str(run_dir)])
        for key, value in sorted(launch.environment.items()):
            args.extend(["--env", f"{key}={value}"])
        if launch.command is not None:
            args.extend(["--", *launch.command])
        proc = self._arbiter(*args)
        if proc.returncode != 0:
            raise RuntimeError(
                f"arbiter submit failed (exit {proc.returncode}): {proc.stderr.strip()}"
            )
        job_id = proc.stdout.strip()
        if not job_id:
            raise RuntimeError("arbiter submit returned an empty job id")
        return job_id

    # ------------------------------------------------------------------
    # Cancellation
    # ------------------------------------------------------------------

    def cancel_job(self, scheduler_job_id: str) -> CancelResult:
        result = CancelResult()
        try:
            proc = self._arbiter("cancel", scheduler_job_id)
        except FileNotFoundError as exc:
            result.failed_ids.append(scheduler_job_id)
            result.return_code = 1
            result.message = str(exc)
            return result
        result.return_code = proc.returncode
        state = proc.stdout.strip()
        if proc.returncode == 0 and state in self.TERMINAL_STATES:
            result.cancelled_ids.append(scheduler_job_id)
        else:
            result.failed_ids.append(scheduler_job_id)
            result.message = proc.stderr.strip() or f"unexpected cancel result: {state!r}"
        return result

    # ------------------------------------------------------------------
    # Accounting (occupancy GPU-hours, reported as cpu-hours for ABC parity)
    # ------------------------------------------------------------------

    def get_actual_cpu_hours(
        self,
        scheduler_job_id: str,
        job_dir: Path,
        *,
        nodes: int,
        ntasks_per_node: int,
    ) -> float | None:
        if not scheduler_job_id:
            return None
        try:
            proc = self._arbiter("usage", scheduler_job_id)
        except FileNotFoundError:
            return None
        if proc.returncode != 0:
            return None
        try:
            return float(proc.stdout.strip())
        except ValueError:
            return None

    # ------------------------------------------------------------------
    # Monitor lifecycle (shared cron path)
    # ------------------------------------------------------------------

    def arm_monitor(
        self,
        run_dir: Path,
        project_root: Path,
        poll_minutes: int,
        python_path: Path | None = None,
    ) -> None:
        _cron.arm_monitor(run_dir, project_root, poll_minutes, python_path)

    def disarm_monitor(self, run_dir: Path) -> None:
        _cron.disarm_monitor(run_dir)


def _time_limit_seconds(time_limit: str) -> int:
    """HH:MM:SS or MM:SS -> seconds (the arbiter's wall-time unit)."""
    parts = [int(p) for p in time_limit.split(":")]
    if len(parts) == 2:
        h, m, s = 0, parts[0], parts[1]
    elif len(parts) == 3:
        h, m, s = parts
    else:
        raise ValueError(f"Unexpected time_limit format: {time_limit!r}")
    return h * 3600 + m * 60 + s
