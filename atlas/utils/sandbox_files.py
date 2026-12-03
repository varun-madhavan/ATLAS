from __future__ import annotations

import shutil
from pathlib import Path, PurePosixPath
from typing import Any


def _entry_name(entry: Any) -> str:
    return getattr(entry, "name", str(entry))


def export_sandbox_tree(
    fs: Any,
    sandbox_root: str,
    host_root: Path,
    *,
    exclude_names: set[str] | None = None,
) -> list[str]:
    """Export a sandbox directory tree through the Agents SDK fs facade."""
    copied: list[str] = []
    host_root.mkdir(parents=True, exist_ok=True)

    def walk(current: str) -> None:
        for entry in fs.list(path=current):
            name = _entry_name(entry)
            if exclude_names and name in exclude_names:
                continue
            child = f"{current.rstrip('/')}/{name}"
            if fs.isdir(path=child):
                walk(child)
                continue
            rel = PurePosixPath(child).relative_to(PurePosixPath(sandbox_root))
            target = host_root / Path(*rel.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            fs.get(src=child, dst=str(target))
            copied.append(rel.as_posix())

    if hasattr(fs, "exists") and not fs.exists(path=sandbox_root):
        return []
    walk(sandbox_root)
    return sorted(copied)


async def export_sandbox_session_tree(
    session: Any,
    sandbox_root: str,
    host_root: Path,
    *,
    exclude_names: set[str] | None = None,
    exclude_subtrees: set[str] | None = None,
) -> list[str]:
    """Export a sandbox directory tree through the Agents SDK session facade.

    ``exclude_subtrees`` names directories (relative to ``sandbox_root``, POSIX)
    whose files are skipped entirely -- used to leave a still-running job's live
    outputs untouched rather than overwrite them with a stale snapshot."""
    copied: list[str] = []
    host_root.mkdir(parents=True, exist_ok=True)
    result = await session.exec(
        "find",
        sandbox_root,
        "-type",
        "f",
        "-print0",
        shell=False,
    )
    if not result.ok():
        return copied
    stdout = result.stdout.decode("utf-8", errors="surrogateescape")
    for raw_path in stdout.split("\0"):
        if not raw_path:
            continue
        path_obj = PurePosixPath(raw_path)
        if exclude_names and path_obj.name in exclude_names:
            continue
        rel = path_obj.relative_to(PurePosixPath(sandbox_root))
        rel_posix = rel.as_posix()
        if exclude_subtrees and any(
            rel_posix == sub or rel_posix.startswith(sub + "/")
            for sub in exclude_subtrees
        ):
            continue
        target = host_root / Path(*rel.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with await session.read(Path(raw_path)) as source, target.open("wb") as sink:
            shutil.copyfileobj(source, sink)
        copied.append(rel.as_posix())
    return sorted(copied)


def import_host_tree(fs: Any, host_root: Path, sandbox_root: str, *, include_names: set[str]) -> list[str]:
    """Import selected host files back into a sandbox directory tree."""
    copied: list[str] = []
    if not host_root.exists():
        return copied
    for source in host_root.rglob("*"):
        if not source.is_file() or source.name not in include_names:
            continue
        rel = source.relative_to(host_root).as_posix()
        sandbox_target = f"{sandbox_root.rstrip('/')}/{rel}"
        parent = str(PurePosixPath(sandbox_target).parent)
        if hasattr(fs, "mkdir"):
            fs.mkdir(path=parent, parents=True, exist_ok=True)
        fs.put(src=str(source), dst=sandbox_target)
        copied.append(rel)
    return sorted(copied)
