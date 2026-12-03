from __future__ import annotations

import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Iterable

from atlas.config import AtlasConfig
from atlas.calculation_backends.types import PreparedCalculation
from atlas.core.schema import AtlasJobSpec
from atlas.orchestrator.schema import JobRecord
from atlas.utils.paths import sandbox_path_to_host_simulation_dir
from atlas.utils.time import utc_now_iso


def projected_cpu_hours(nodes: int, ntasks_per_node: int, time_limit: str) -> float:
    return projected_cpu_hours_for_request(nodes, ntasks_per_node, 1, time_limit)


def projected_cpu_hours_for_request(
    nodes: int, ntasks_per_node: int, cpus_per_task: int, time_limit: str
) -> float:
    hours, minutes, seconds = _parse_hms_time(time_limit)
    walltime_hours = hours + minutes / 60 + seconds / 3600
    return nodes * ntasks_per_node * cpus_per_task * walltime_hours


def _parse_hms_time(value: str) -> tuple[int, int, int]:
    """Parse an HH:MM:SS or MM:SS time string into (hours, minutes, seconds)."""
    parts = value.split(":")
    if len(parts) == 2:
        return 0, int(parts[0]), int(parts[1])
    if len(parts) == 3:
        return int(parts[0]), int(parts[1]), int(parts[2])
    raise ValueError(f"Unsupported time format: {value!r}")


def _hms_to_seconds(value: str) -> int:
    h, m, s = _parse_hms_time(value)
    return h * 3600 + m * 60 + s


def create_job_record(
    *,
    atlas_job_id: str,
    batch_id: str,
    job: AtlasJobSpec,
    run_dir: Path,
    nodes: int,
    prepared: PreparedCalculation,
    cpus_per_task: int,
    state: str = "CREATED",
) -> JobRecord:
    host_job_dir = sandbox_path_to_host_simulation_dir(run_dir, job.calculation_path)
    now = utc_now_iso()
    return JobRecord(
        atlas_job_id=atlas_job_id,
        batch_id=batch_id,
        job_name=job.job_name,
        calculation_path=job.calculation_path,
        host_job_dir=str(host_job_dir),
        group_id=job.group_id,
        calculation_backend=prepared.backend_name,
        calculation_type=job.calculation_type,
        nodes=nodes,
        ntasks_per_node=prepared.resources.ntasks_per_node,
        cpus_per_task=cpus_per_task,
        time_limit=prepared.resources.time_limit,
        projected_cpu_hours=projected_cpu_hours_for_request(
            nodes,
            prepared.resources.ntasks_per_node,
            cpus_per_task,
            prepared.resources.time_limit,
        ),
        cache_key=prepared.cache_key,
        state=state,
        created_at=now,
        updated_at=now,
        details={
            "prepared": prepared.details,
            "resolved_resources": asdict(prepared.resources),
            "resolved_launch": asdict(prepared.launch),
        },
    )


def copy_retained_outputs(
    source_dir: Path,
    destination_dir: Path,
    should_retain: Callable[[Path], bool],
) -> list[str]:
    copied: list[str] = []
    same_directory = source_dir.resolve() == destination_dir.resolve()
    for source in source_dir.rglob("*"):
        if not source.is_file():
            continue
        rel = source.relative_to(source_dir)
        if not should_retain(rel):
            continue
        if same_directory:
            copied.append(rel.as_posix())
            continue
        target = destination_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append(rel.as_posix())
    return sorted(copied)


def validate_resource_caps(job: AtlasJobSpec, config: AtlasConfig) -> None:
    if _hms_to_seconds(job.time_limit) > _hms_to_seconds(config.resource_caps.max_time_limit):
        raise ValueError(
            f"Job time_limit {job.time_limit!r} exceeds cap {config.resource_caps.max_time_limit!r}"
        )


def next_atlas_job_id(existing_ids: Iterable[str]) -> str:
    max_index = 0
    for job_id in existing_ids:
        if job_id.startswith("atlas_job_"):
            try:
                max_index = max(max_index, int(job_id.rsplit("_", 1)[1]))
            except ValueError:
                continue
    return f"atlas_job_{max_index + 1:06d}"
