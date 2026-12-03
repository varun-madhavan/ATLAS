from __future__ import annotations

import asyncio
import subprocess
from unittest.mock import MagicMock

from agents.sandbox.capabilities.tools import ExecCommandArgs, ExecCommandTool

from atlas.core.sandbox_shell import (
    _EXEC_YIELD_FLOOR_MS,
    AtlasExecCommandTool,
    _scrub_stale_sandbox_workdir,
    make_atlas_shell_capability,
)


def _capture_run(received: list[ExecCommandArgs], monkeypatch) -> AtlasExecCommandTool:
    async def capture_run(_tool: ExecCommandTool, args: ExecCommandArgs) -> str:
        received.append(args)
        return "captured"

    monkeypatch.setattr(ExecCommandTool, "run", capture_run)
    return AtlasExecCommandTool(session=MagicMock())


def test_default_shell_does_not_mask_missing_command_in_pipeline(monkeypatch) -> None:
    received: list[ExecCommandArgs] = []

    async def capture_run(_tool: ExecCommandTool, args: ExecCommandArgs) -> str:
        received.append(args)
        return "captured"

    monkeypatch.setattr(ExecCommandTool, "run", capture_run)
    tool = AtlasExecCommandTool(session=MagicMock())

    result = asyncio.run(
        tool.run(ExecCommandArgs(cmd="atlas_command_that_does_not_exist | sed -n '1p'"))
    )

    assert result == "captured"
    assert received[0].shell == "bash"
    assert received[0].login is False
    completed = subprocess.run(
        [received[0].shell, "-c", received[0].cmd],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 127
    assert "atlas_command_that_does_not_exist: command not found" in completed.stderr


def test_scrub_bare_stale_sandbox_root_becomes_default_cwd() -> None:
    assert _scrub_stale_sandbox_workdir("/tmp/sandbox-local-qmquw69q") is None


def test_scrub_stale_sandbox_root_keeps_workspace_relative_remainder() -> None:
    assert (
        _scrub_stale_sandbox_workdir(
            "/tmp/sandbox-local-abc123/workspace/simulations/run_008/attempt_1"
        )
        == "workspace/simulations/run_008/attempt_1"
    )


def test_scrub_leaves_relative_and_foreign_absolute_paths_untouched() -> None:
    assert _scrub_stale_sandbox_workdir(None) is None
    assert (
        _scrub_stale_sandbox_workdir("workspace/simulations/run_008")
        == "workspace/simulations/run_008"
    )
    assert (
        _scrub_stale_sandbox_workdir("/srv/atlas/runs/example")
        == "/srv/atlas/runs/example"
    )


def test_run_scrubs_stale_absolute_sandbox_workdir(monkeypatch) -> None:
    received: list[ExecCommandArgs] = []

    async def capture_run(_tool: ExecCommandTool, args: ExecCommandArgs) -> str:
        received.append(args)
        return "captured"

    monkeypatch.setattr(ExecCommandTool, "run", capture_run)
    tool = AtlasExecCommandTool(session=MagicMock())

    result = asyncio.run(
        tool.run(ExecCommandArgs(cmd="ls", workdir="/tmp/sandbox-local-qmquw69q"))
    )

    assert result == "captured"
    assert received[0].workdir is None


def test_batch_command_yield_is_raised_to_the_floor(monkeypatch) -> None:
    """A slow inline script must return its output in one call rather than being
    backgrounded into a session that reports nothing back."""
    received: list[ExecCommandArgs] = []
    tool = _capture_run(received, monkeypatch)

    asyncio.run(tool.run(ExecCommandArgs(cmd="python setup_paths.py")))

    assert received[0].yield_time_ms == _EXEC_YIELD_FLOOR_MS


def test_interactive_command_keeps_its_short_yield(monkeypatch) -> None:
    """tty sessions must hand back a session ID promptly; forcing the floor here
    would stall every interactive call for two minutes."""
    received: list[ExecCommandArgs] = []
    tool = _capture_run(received, monkeypatch)

    asyncio.run(tool.run(ExecCommandArgs(cmd="python -i", tty=True)))

    assert received[0].yield_time_ms == 10_000


def test_explicit_longer_yield_is_preserved(monkeypatch) -> None:
    """The floor raises short waits; it never shortens a longer one."""
    received: list[ExecCommandArgs] = []
    tool = _capture_run(received, monkeypatch)

    longer = _EXEC_YIELD_FLOOR_MS * 2
    asyncio.run(tool.run(ExecCommandArgs(cmd="sleep 200", yield_time_ms=longer)))

    assert received[0].yield_time_ms == longer


def test_hardening_layers_compose_in_a_single_call(monkeypatch) -> None:
    """pipefail, workdir scrubbing, and the yield floor all come from one shared
    ``configure_tools`` slot; a resolution that drops one of them would otherwise
    leave the remaining tests green."""
    received: list[ExecCommandArgs] = []
    tool = _capture_run(received, monkeypatch)

    asyncio.run(
        tool.run(
            ExecCommandArgs(
                cmd="make_inputs.py | tee log",
                workdir="/tmp/sandbox-local-abc123/workspace/run_008",
            )
        )
    )

    assert received[0].cmd.startswith("set -o pipefail\n")
    assert received[0].shell == "bash"
    assert received[0].login is False
    assert received[0].workdir == "workspace/run_008"
    assert received[0].yield_time_ms == _EXEC_YIELD_FLOOR_MS


def test_shell_capability_replaces_sdk_instructions() -> None:
    """The SDK default steers the agent toward `rg` and toward polling sessions
    with write_stdin; neither suits this environment."""
    instructions = asyncio.run(make_atlas_shell_capability().instructions(MagicMock()))

    assert "`find`, `grep`" in instructions
    assert "do not poll for output in a loop" in instructions
    assert "Process running with session ID" in instructions
