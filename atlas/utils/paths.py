from __future__ import annotations

from pathlib import Path, PurePosixPath


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def sandbox_path_to_host_simulation_dir(run_dir: Path, sandbox_path: str) -> Path:
    rel = PurePosixPath(sandbox_path)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Invalid sandbox path: {sandbox_path}")
    return run_dir / "simulation_directory" / Path(*rel.parts[2:])
