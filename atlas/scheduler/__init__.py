"""atlas.scheduler — pluggable job-scheduler abstraction.

Usage:
    from atlas.scheduler import get_scheduler, JobScheduler, ACTIVE_STATES

    scheduler = get_scheduler(config)   # returns SlurmScheduler for scheduler_type="slurm"
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from atlas.scheduler.base import (
    ACTIVE_STATES,
    SUCCESS_STATES,
    TERMINAL_FAILURE_STATES,
    TERMINAL_STATES,
    CancelResult,
    JobScheduler,
    JobState,
)
from atlas.scheduler.brev import BrevScheduler
from atlas.scheduler.slurm import SlurmScheduler

if TYPE_CHECKING:
    from atlas.config import AtlasConfig

__all__ = [
    "get_scheduler",
    "JobScheduler",
    "JobState",
    "CancelResult",
    "SlurmScheduler",
    "BrevScheduler",
    "ACTIVE_STATES",
    "SUCCESS_STATES",
    "TERMINAL_FAILURE_STATES",
    "TERMINAL_STATES",
]


def get_scheduler(config: AtlasConfig) -> JobScheduler:
    """Return the appropriate ``JobScheduler`` instance for *config.scheduler_type*."""
    if config.scheduler_type == "slurm":
        return SlurmScheduler(config.slurm)
    if config.scheduler_type == "brev":
        # run_id is the resolved (timestamped) id here: start_run freezes it on
        # the config before building the scheduler, and restarts/monitor load
        # it from the run dir's persisted config.yaml.
        return BrevScheduler(config.brev, run_id=config.run_id)
    raise ValueError(
        f"Unknown scheduler_type {config.scheduler_type!r}. "
        "Add a new JobScheduler subclass and register it here."
    )
