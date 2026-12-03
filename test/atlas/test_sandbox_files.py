from __future__ import annotations

import asyncio
import io
from dataclasses import dataclass
from pathlib import Path

from atlas.utils.sandbox_files import export_sandbox_session_tree, export_sandbox_tree


@dataclass
class Entry:
    name: str


class FakeSandboxFs:
    def __init__(self, files: dict[str, str]) -> None:
        self.files = files

    def exists(self, path: str) -> bool:
        prefix = path.rstrip("/") + "/"
        return any(name.startswith(prefix) for name in self.files)

    def list(self, path: str):
        prefix = path.rstrip("/") + "/"
        children = set()
        for name in self.files:
            if not name.startswith(prefix):
                continue
            remainder = name[len(prefix) :]
            children.add(remainder.split("/", 1)[0])
        return [Entry(name) for name in sorted(children)]

    def isdir(self, path: str) -> bool:
        prefix = path.rstrip("/") + "/"
        return any(name.startswith(prefix) for name in self.files)

    def get(self, src: str, dst: str) -> None:
        Path(dst).write_text(self.files[src], encoding="utf-8")


@dataclass
class FakeExecResult:
    stdout: bytes

    def ok(self) -> bool:
        return True


class FakeSandboxSession:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files

    async def exec(self, *command, shell=True):
        sandbox_root = str(command[1])
        prefix = sandbox_root.rstrip("/") + "/"
        paths = sorted(path for path in self.files if path.startswith(prefix))
        return FakeExecResult(("\0".join(paths) + "\0").encode("utf-8"))

    async def read(self, path: Path):
        return io.BytesIO(self.files[path.as_posix()])


def test_export_sandbox_tree_drops_sandbox_prefix(tmp_path: Path) -> None:
    fs = FakeSandboxFs(
        {
            "workspace/simulations/run_001_neb/attempt_1/INCAR": "incar",
            "workspace/simulations/run_001_neb/attempt_1/01/POSCAR": "poscar",
        }
    )

    copied = export_sandbox_tree(fs, "workspace/simulations", tmp_path)

    assert copied == ["run_001_neb/attempt_1/01/POSCAR", "run_001_neb/attempt_1/INCAR"]
    assert (tmp_path / "run_001_neb" / "attempt_1" / "INCAR").read_text(
        encoding="utf-8"
    ) == "incar"


def test_export_sandbox_session_tree_drops_sandbox_prefix(tmp_path: Path) -> None:
    session = FakeSandboxSession(
        {
            "workspace/simulations/run_002_go/attempt_1/INCAR": b"incar",
            "workspace/simulations/run_002_go/attempt_1/POSCAR": b"poscar",
        }
    )

    copied = asyncio.run(
        export_sandbox_session_tree(
            session,
            "workspace/simulations",
            tmp_path / "simulation_directory",
        )
    )

    assert copied == ["run_002_go/attempt_1/INCAR", "run_002_go/attempt_1/POSCAR"]
    assert (
        tmp_path / "simulation_directory" / "run_002_go" / "attempt_1" / "INCAR"
    ).read_text(encoding="utf-8") == "incar"


def test_export_sandbox_tree_with_exclusions(tmp_path: Path) -> None:
    fs = FakeSandboxFs(
        {
            "workspace/simulations/run_001_neb/attempt_1/INCAR": "incar",
            "workspace/simulations/run_001_neb/attempt_1/01/POSCAR": "poscar",
            "workspace/simulations/run_001_neb/attempt_1/WAVECAR": "wavecar",
        }
    )

    copied = export_sandbox_tree(
        fs, "workspace/simulations", tmp_path, exclude_names={"WAVECAR"}
    )

    assert copied == ["run_001_neb/attempt_1/01/POSCAR", "run_001_neb/attempt_1/INCAR"]
    assert (tmp_path / "run_001_neb" / "attempt_1" / "INCAR").read_text(
        encoding="utf-8"
    ) == "incar"
    assert not (tmp_path / "run_001_neb" / "attempt_1" / "WAVECAR").exists()


def test_export_sandbox_session_tree_with_exclusions(tmp_path: Path) -> None:
    session = FakeSandboxSession(
        {
            "workspace/simulations/run_002_go/attempt_1/INCAR": b"incar",
            "workspace/simulations/run_002_go/attempt_1/POSCAR": b"poscar",
            "workspace/simulations/run_002_go/attempt_1/WAVECAR": b"wavecar",
        }
    )

    copied = asyncio.run(
        export_sandbox_session_tree(
            session,
            "workspace/simulations",
            tmp_path / "simulation_directory",
            exclude_names={"WAVECAR", "CHGCAR"},
        )
    )

    assert copied == ["run_002_go/attempt_1/INCAR", "run_002_go/attempt_1/POSCAR"]
    assert (
        tmp_path / "simulation_directory" / "run_002_go" / "attempt_1" / "INCAR"
    ).read_text(encoding="utf-8") == "incar"
    assert not (
        tmp_path / "simulation_directory" / "run_002_go" / "attempt_1" / "WAVECAR"
    ).exists()


def test_export_sandbox_session_tree_skips_active_subtrees(tmp_path: Path) -> None:
    # A still-running job's dir must not be written back over its live outputs;
    # a terminal sibling in the same tree still exports normally.
    session = FakeSandboxSession(
        {
            "workspace/simulations/run_005_dimer/attempt_1/OUTCAR": b"live",
            "workspace/simulations/run_005_dimer/attempt_1/OSZICAR": b"live",
            "workspace/simulations/run_004_neb/attempt_1/OUTCAR": b"done",
        }
    )

    copied = asyncio.run(
        export_sandbox_session_tree(
            session,
            "workspace/simulations",
            tmp_path / "simulation_directory",
            exclude_subtrees={"run_005_dimer/attempt_1"},
        )
    )

    assert copied == ["run_004_neb/attempt_1/OUTCAR"]
    assert not (
        tmp_path / "simulation_directory" / "run_005_dimer" / "attempt_1" / "OUTCAR"
    ).exists()
    assert (
        tmp_path / "simulation_directory" / "run_004_neb" / "attempt_1" / "OUTCAR"
    ).read_text(encoding="utf-8") == "done"

