"""Content fingerprints for uncommitted runtime/skill versions used by a run."""

from __future__ import annotations

import hashlib
from pathlib import Path


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_fingerprint(directory: Path) -> dict:
    files = {}
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory)
        if (
            path.is_file()
            and not any(
                part.startswith(".") or part == "__pycache__" for part in relative.parts
            )
            and path.suffix in {".py", ".md", ".yaml", ".yml", ".json", ".sh", ".txt"}
        ):
            files[relative.as_posix()] = file_sha256(path)
    digest = hashlib.sha256()
    for name, value in files.items():
        digest.update(name.encode())
        digest.update(bytes.fromhex(value))
    return {"tree_sha256": digest.hexdigest(), "files": files}
