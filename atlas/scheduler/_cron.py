"""Shared cron-based monitor arm/disarm (scheduler-agnostic).

The ATLAS monitor cron runs ``run_atlas.py <run_dir> monitor`` on a schedule to
poll job states and resume the agent.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

CRON_TAG_PREFIX = "ATLAS_MONITOR"
CRONTAB_LOCK = Path.home() / ".atlas-crontab.lock"


def monitor_id(run_dir: Path) -> str:
    return hashlib.sha1(str(run_dir.resolve()).encode("utf-8")).hexdigest()[:12]


def cron_schedule_for_minutes(poll_minutes: int) -> str:
    if poll_minutes <= 0 or poll_minutes > 60 or 60 % poll_minutes != 0:
        raise ValueError("poll_minutes must divide 60 and be within 1..60")
    return f"*/{poll_minutes} * * * *"


def read_crontab_lines() -> list[str]:
    proc = subprocess.run(
        ["crontab", "-l"], check=False, capture_output=True, text=True,
        env={**os.environ, "LC_ALL": "C"},
    )
    if (
        proc.returncode == 1
        and not proc.stdout
        and re.fullmatch(r"(?:crontab: )?no crontab for \S+", proc.stderr.strip())
    ):
        return []
    proc.check_returncode()
    return proc.stdout.splitlines()


def write_crontab_lines(lines: list[str]) -> None:
    payload = ("\n".join(lines) + "\n") if lines else ""
    subprocess.run(["crontab", "-"], input=payload, text=True, check=True)


def build_monitor_cron_line(
    *,
    run_dir: Path,
    project_root: Path,
    poll_minutes: int,
    python_path: Path | None = None,
) -> str:
    tag = f"{CRON_TAG_PREFIX}:{monitor_id(run_dir)}"
    log_path = run_dir / ".atlas_monitor" / "monitor.log"
    executable = Path(python_path or sys.executable)
    command = (
        f"cd {shlex.quote(str(project_root))} && "
        f"{shlex.quote(str(executable))} {shlex.quote(str(project_root / 'run_atlas.py'))} "
        f"{shlex.quote(str(run_dir))} monitor >> {shlex.quote(str(log_path))} 2>&1"
    )
    return f"{cron_schedule_for_minutes(poll_minutes)} {command} # {tag}"


def arm_monitor(
    run_dir: Path,
    project_root: Path,
    poll_minutes: int,
    python_path: Path | None = None,
) -> None:
    entry = build_monitor_cron_line(
        run_dir=run_dir,
        project_root=project_root,
        poll_minutes=poll_minutes,
        python_path=python_path,
    )
    _update_monitor_entry(run_dir, entry)


def disarm_monitor(run_dir: Path) -> None:
    _update_monitor_entry(run_dir, None)


def _update_monitor_entry(run_dir: Path, entry: str | None) -> None:
    marker = f" # {CRON_TAG_PREFIX}:{monitor_id(run_dir)}"
    with CRONTAB_LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = read_crontab_lines()
        updated = []
        for line in current:
            if line.lstrip().startswith("#") or not line.rstrip().endswith(marker):
                updated.append(line)
            elif entry is not None:
                updated.append(entry)
                entry = None
        if entry is not None:
            updated.append(entry)
        if updated != current:
            write_crontab_lines(updated)
