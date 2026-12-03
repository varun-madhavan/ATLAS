"""SLURM implementation of the JobScheduler ABC.

Absorbs all SLURM-specific logic previously spread across:
  - atlas/utils/slurm.py  (state sets, cron management, job-ID parsing)
  - atlas/orchestrator/submission.py  (sbatch command, submit-env rendering, sacct accounting)
  - atlas/orchestrator/monitor.py  (squeue/sacct state query, scancel)
"""

from __future__ import annotations

import shlex
import subprocess
import hashlib
import fcntl
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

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
    from atlas.config import SlurmConfig
    from atlas.core.schema import AtlasJobSpec


# The compute script loads the configured modules and activates Conda on the node.
_CALCULATOR_ENV = (
    "HOME", "USER", "LOGNAME", "SHELL", "PATH", "LANG", "LC_ALL", "TMPDIR",
    "LD_LIBRARY_PATH", "MODULEPATH", "MODULESHOME", "CONDA_ENVS_PATH",
    "LM_LICENSE_FILE", "SLURM_CONF", "SLURM_CONF_SERVER", "SLURM_CLUSTERS",
)


# ---------------------------------------------------------------------------
# SlurmScheduler
# ---------------------------------------------------------------------------


class SlurmScheduler(JobScheduler):
    """SLURM backend: uses sbatch/squeue/sacct/scancel and cron for polling."""

    ACTIVE_STATES = ACTIVE_STATES
    SUCCESS_STATES = SUCCESS_STATES
    TERMINAL_FAILURE_STATES = TERMINAL_FAILURE_STATES
    TERMINAL_STATES = TERMINAL_STATES

    def __init__(self, slurm_config: SlurmConfig) -> None:
        self._cfg = slurm_config

    # ------------------------------------------------------------------
    # State query
    # ------------------------------------------------------------------

    def get_job_state(self, scheduler_job_id: str) -> str | None:
        """Query SLURM state via squeue (active jobs) then sacct (finished jobs)."""
        if not scheduler_job_id:
            return None
        try:
            squeue = subprocess.run(
                ["squeue", "-h", "-j", scheduler_job_id, "-o", "%T"],
                check=False,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError:
            return None
        state_lines = squeue.stdout.strip().splitlines()
        if state_lines:
            return state_lines[0].strip().upper()
        try:
            sacct = subprocess.run(
                ["sacct", "-n", "-j", scheduler_job_id, "-o", "State%40", "-X"],
                check=False,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError:
            return None
        states = [
            line.strip().split()[0].upper().rstrip("+")
            for line in sacct.stdout.splitlines()
            if line.strip()
        ]
        return states[0] if states else None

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
        if launch.command is None:
            raise ValueError("SLURM submissions require an explicit command")
        submit_script = Path(__file__).resolve().parents[1] / "references" / "submit.sh"
        self._render_submit_env(
            job_dir,
            job,
            nodes=nodes,
            resources=resources,
            launch=launch,
        )
        cmd = self._build_sbatch_command(
            job=job,
            job_dir=job_dir,
            submit_script=submit_script,
            nodes=nodes,
            resources=resources,
        )
        if dry_run:
            return None
        # A named --export list can make Slurm reload the user's login environment.
        # Use --export=ALL with only the settings intended for calculator jobs.
        env = {name: os.environ[name] for name in _CALCULATOR_ENV if name in os.environ}
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            raise RuntimeError(f"sbatch failed (exit {proc.returncode}): {proc.stderr.strip()}")
        return _parse_sbatch_job_id(proc.stdout)

    def _render_submit_env(
        self,
        job_dir: Path,
        job: AtlasJobSpec,
        *,
        nodes: int,
        resources: ResourceRequest,
        launch: LaunchSpec,
    ) -> Path:
        if launch.command is None:
            raise ValueError("SLURM submissions require an explicit command")
        lines = []
        for module in (launch.modules if launch.modules is not None else self._cfg.modules):
            m = module.strip()
            if m.startswith("module ") or m.startswith("export ") or " " in m:
                lines.append(m)
            else:
                lines.append(f"module load {m}")
        module_lines = "\n".join(lines)
        environment_lines = "\n".join(
            f"export {key}={shlex.quote(str(value))}"
            for key, value in sorted(launch.environment.items())
        )
        conda_env = launch.conda_env if launch.conda_env is not None else self._cfg.conda_env
        conda_sh = launch.conda_sh if launch.conda_sh is not None else self._cfg.conda_sh
        conda_lines = [f"export ATLAS_CONDA_ENV={shlex.quote(conda_env)}"]
        if conda_sh:
            conda_lines.append(
                f"export ATLAS_CONDA_SH={shlex.quote(conda_sh)}"
            )
        conda_environment_lines = "\n".join(conda_lines)
        command_array = " ".join(shlex.quote(arg) for arg in launch.command)
        payload = f"""# Generated by ATLAS. Source from atlas/references/submit.sh.
set -euo pipefail

ATLAS_JOB_NAME={job.job_name!r}
ATLAS_GROUP_ID={job.group_id!r}
ATLAS_CALCULATION_PATH={job.calculation_path!r}
ATLAS_REQUESTED_NODES={str(nodes)!r}
ATLAS_REQUESTED_NTASKS_PER_NODE={str(resources.ntasks_per_node)!r}
ATLAS_REQUESTED_TIME_LIMIT={resources.time_limit!r}
ATLAS_PROJECTED_CPU_HOURS={str(_projected_cpu_hours(nodes, resources.ntasks_per_node, resources.cpus_per_task or self._cfg.cpus_per_task, resources.time_limit))!r}
ATLAS_LAUNCH_MODE={launch.mode.value!r}
ATLAS_MPI_LAUNCHER={self._cfg.mpi_launcher!r}
ATLAS_COMMAND=({command_array})
ATLAS_MODULE_COMMANDS=$(cat <<'ATLAS_MODULES'
{module_lines}
ATLAS_MODULES
)
{conda_environment_lines}
ATLAS_JOB_ENVIRONMENT=$(cat <<'ATLAS_ENVIRONMENT'
{environment_lines}
ATLAS_ENVIRONMENT
)
"""
        env_path = job_dir / "atlas_submit_env.sh"
        env_path.write_text(payload, encoding="utf-8")
        return env_path

    def _build_sbatch_command(
        self,
        *,
        job: AtlasJobSpec,
        job_dir: Path,
        submit_script: Path,
        nodes: int,
        resources: ResourceRequest,
    ) -> list[str]:
        slurm_dir = job_dir / "slurm"
        slurm_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            "sbatch",
            "--export=ALL",
            f"--job-name={job.job_name}",
            f"--nodes={nodes}",
            f"--ntasks-per-node={resources.ntasks_per_node}",
            f"--cpus-per-task={resources.cpus_per_task or self._cfg.cpus_per_task}",
            f"--time={resources.time_limit}",
            f"--account={self._cfg.account}",
            f"--output={slurm_dir / 'stdout'}",
            f"--error={slurm_dir / 'stderr'}",
        ]
        if self._cfg.partition:
            cmd.append(f"--partition={self._cfg.partition}")
        if self._cfg.qos:
            cmd.append(f"--qos={self._cfg.qos}")
        memory = resources.memory
        mem_per_cpu = resources.mem_per_cpu
        if resources.inherit_memory and not memory and not mem_per_cpu:
            memory, mem_per_cpu = self._cfg.memory, self._cfg.mem_per_cpu
        if memory:
            cmd.append(f"--mem={memory}")
        if mem_per_cpu:
            cmd.append(f"--mem-per-cpu={mem_per_cpu}")
        cmd.extend([str(submit_script), str(job_dir)])
        return cmd

    # ------------------------------------------------------------------
    # Cancellation
    # ------------------------------------------------------------------

    def cancel_job(self, scheduler_job_id: str) -> CancelResult:
        result = CancelResult()
        try:
            proc = subprocess.run(
                ["scancel", scheduler_job_id],
                check=False,
                capture_output=True,
                text=True,
            )
            result.return_code = proc.returncode
            if proc.returncode == 0:
                result.cancelled_ids.append(scheduler_job_id)
            else:
                result.failed_ids.append(scheduler_job_id)
                result.message = proc.stderr.strip()
        except FileNotFoundError as exc:
            result.failed_ids.append(scheduler_job_id)
            result.return_code = 1
            result.message = str(exc)
        return result

    # ------------------------------------------------------------------
    # CPU accounting
    # ------------------------------------------------------------------

    def get_actual_cpu_hours(
        self,
        scheduler_job_id: str,
        job_dir: Path,
        *,
        nodes: int,
        ntasks_per_node: int,
    ) -> float | None:
        """Return SLURM accounting CPU hours when available."""
        if scheduler_job_id:
            raw = _sacct_cpu_time_raw(scheduler_job_id)
            if raw is not None:
                return raw / 3600.0
        return None

    # ------------------------------------------------------------------
    # Monitor lifecycle (cron)
    # ------------------------------------------------------------------

    def arm_monitor(
        self,
        run_dir: Path,
        project_root: Path,
        poll_minutes: int,
        python_path: Path | None = None,
    ) -> None:
        if self._cfg.monitor_execution == "sbatch":
            self.submit_monitor_job(
                run_dir, project_root, python_path, begin_minutes=poll_minutes
            )
            return
        _cron.arm_monitor(run_dir, project_root, poll_minutes, python_path)

    def disarm_monitor(self, run_dir: Path) -> None:
        if self._cfg.monitor_execution == "sbatch":
            for job_id in self._queued_monitor_ids(run_dir):
                result = self.cancel_job(job_id)
                if result.failed_ids:
                    raise RuntimeError(
                        f"Could not cancel monitor {job_id}: {result.message}"
                    )
            return
        _cron.disarm_monitor(run_dir)

    @staticmethod
    def _monitor_job_name(run_dir: Path) -> str:
        digest = hashlib.sha256(str(run_dir.resolve()).encode()).hexdigest()[:12]
        return f"atlas_monitor_{digest}"

    def _queued_monitor_ids(self, run_dir: Path) -> list[str]:
        cmd = ["squeue", "-h", "-n", self._monitor_job_name(run_dir), "-o", "%i %T"]
        if os.environ.get("USER"):
            cmd.extend(["-u", os.environ["USER"]])
        proc = subprocess.run(
            cmd, check=False, capture_output=True, text=True, timeout=10
        )
        if proc.returncode:
            raise RuntimeError(f"Monitor queue query failed: {proc.stderr.strip()}")
        return [
            parts[0]
            for line in proc.stdout.splitlines()
            if len(parts := line.split()) == 2
            and parts[1].upper() not in {"RUNNING", "COMPLETING"}
        ]

    def submit_monitor_job(
        self,
        run_dir: Path,
        project_root: Path,
        python_path: Path | None = None,
        *,
        begin_minutes: int = 0,
    ) -> str:
        schedule_dir = run_dir / ".atlas_monitor"
        schedule_dir.mkdir(parents=True, exist_ok=True)
        with (schedule_dir / "schedule.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            queued = self._queued_monitor_ids(run_dir)
            if queued:
                return queued[0]
            executable = python_path or Path(sys.executable)
            monitor_dir = run_dir / ".atlas_monitor"
            command = (
                f"cd {shlex.quote(str(project_root))} && "
                f"{shlex.quote(str(executable))} {shlex.quote(str(project_root / 'run_atlas.py'))} "
                f"{shlex.quote(str(run_dir))} monitor >> {shlex.quote(str(monitor_dir / 'monitor.log'))} 2>&1"
            )
            cmd = self.build_agent_sbatch_command(
                command,
                job_name=self._monitor_job_name(run_dir),
                output_dir=monitor_dir,
                begin_minutes=begin_minutes,
            )
            proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
            if proc.returncode:
                raise RuntimeError(f"Monitor sbatch failed: {proc.stderr.strip()}")
            return _parse_sbatch_job_id(proc.stdout)

    def build_agent_sbatch_command(
        self, command: str, *, job_name: str, output_dir: Path, begin_minutes: int = 0
    ) -> list[str]:
        """Operator-sized allocation for an initial or resumed ATLAS invocation."""
        if begin_minutes < 0:
            raise ValueError("begin_minutes must be non-negative")
        policy = self._cfg.monitor_job
        cmd = [
            "sbatch",
            "--export=ALL",
            f"--job-name={job_name}",
            "--nodes=1",
            "--ntasks-per-node=1",
            f"--cpus-per-task={policy.cpus_per_task}",
            f"--time={policy.time_limit}",
            f"--account={self._cfg.account}",
            f"--output={output_dir / 'agent-%j.out'}",
            f"--error={output_dir / 'agent-%j.err'}",
        ]
        if begin_minutes:
            cmd.append(f"--begin=now+{begin_minutes}minutes")
        for key, value in (
            ("partition", policy.partition or self._cfg.partition),
            ("qos", policy.qos or self._cfg.qos),
            ("mem", policy.memory),
            ("mem-per-cpu", policy.mem_per_cpu),
        ):
            if value:
                cmd.append(f"--{key}={value}")
        cmd.append(f"--wrap={command}")
        return cmd


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _projected_cpu_hours(
    nodes: int, ntasks_per_node: int, cpus_per_task: int, time_limit: str
) -> float:
    """HH:MM:SS or MM:SS → wall-time hours × total cores."""
    parts = time_limit.split(":")
    if len(parts) == 2:
        h, m, s = 0, int(parts[0]), int(parts[1])
    else:
        h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
    return nodes * ntasks_per_node * cpus_per_task * (h + m / 60 + s / 3600)


def _parse_sbatch_job_id(stdout: str) -> str:
    for token in stdout.split():
        if token.isdigit():
            return token
    raise ValueError(f"Could not parse sbatch job id from output: {stdout!r}")


def _sacct_cpu_time_raw(scheduler_job_id: str) -> int | None:
    try:
        result = subprocess.run(
            [
                "sacct",
                "-j",
                scheduler_job_id,
                "--format=CPUTimeRAW",
                "--noheader",
                "--parsable2",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        for line in result.stdout.splitlines():
            stripped = line.strip()
            if stripped:
                return int(stripped)
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError, OSError):
        pass
    return None
