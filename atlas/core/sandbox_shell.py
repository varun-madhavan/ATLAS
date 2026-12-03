from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any

# pyrefly: ignore [missing-import]
from agents.sandbox import Manifest
from agents.sandbox.capabilities import Shell
from agents.sandbox.capabilities.tools import ExecCommandArgs, ExecCommandTool

# Matches agents.sandbox.sandboxes.unix_local._DEFAULT_WORKSPACE_PREFIX: every
# invocation runs in a fresh ``/tmp/<prefix><id>`` sandbox root.
_SANDBOX_ROOT_PREFIX = "sandbox-local-"

# Allow slow inline commands to return their output before the SDK backgrounds them.
_EXEC_YIELD_FLOOR_MS = 120_000

# Some cluster images lack ripgrep. Prefer the shell tools installed on those hosts.
_ATLAS_SHELL_INSTRUCTIONS = (
    "When using the shell:\n"
    "- `exec_command` blocks until the command finishes and returns its output. Run your "
    "command and read the result directly; do not poll for output in a loop.\n"
    "- Heavy computation belongs in submitted jobs, not inline shell. If an inline script is "
    "slow, have it write results to a file and read that file back (with `cat`/`ls`) rather "
    "than waiting on stdout.\n"
    "- If a result reports `Process running with session ID`, the command exceeded the inline "
    "wait and was backgrounded. Do not poll it: let it finish and read the file it writes.\n"
    "- `write_stdin` only works with a session started with `tty=true`; you do not need it "
    "for ordinary batch commands.\n"
    "- Use `find`, `grep`, `ls`, and `sed` on hosts that lack `rg`.\n"
    "- Do not use Python just to print large file chunks; read files directly."
)


def _scrub_stale_sandbox_workdir(workdir: str | None) -> str | None:
    """Rewrite an absolute sandbox-root ``workdir`` to a workspace-relative one.

    Each ATLAS invocation runs in a fresh unix_local sandbox whose root is an
    ephemeral ``/tmp/sandbox-local-<id>`` directory. If a prior turn captured that
    absolute path (e.g. from ``pwd``) and set it as ``workdir``, replaying that
    tool call into a later turn's sandbox hits a different root, and the workspace
    path policy rejects the now-foreign absolute path — a fatal, run-ending error.
    Strip the sandbox-root prefix so the path resolves under the current root: a
    bare root becomes ``None`` (the default workspace cwd), and a root with a
    suffix keeps the workspace-relative remainder. Relative paths and non-sandbox
    absolute paths (e.g. host read-only grants) are left untouched.
    """
    if not workdir:
        return workdir
    parts = PurePosixPath(workdir).parts
    root_index = next(
        (
            i
            for i in reversed(range(len(parts)))
            if parts[i].startswith(_SANDBOX_ROOT_PREFIX)
        ),
        None,
    )
    if root_index is None:
        return workdir
    remainder = parts[root_index + 1 :]
    return PurePosixPath(*remainder).as_posix() if remainder else None


class AtlasExecCommandTool(ExecCommandTool):
    """Run default sandbox commands with pipeline failures enabled."""

    async def run(self, args: ExecCommandArgs) -> str:
        updates: dict[str, Any] = {}
        scrubbed_workdir = _scrub_stale_sandbox_workdir(args.workdir)
        if scrubbed_workdir != args.workdir:
            updates["workdir"] = scrubbed_workdir
        # Raise the yield floor so slow inline scripts return their output in one
        # call instead of being backgrounded into a session that reports nothing.
        # ``tty=true`` calls are left alone: an interactive session must hand back
        # its session ID promptly. An explicitly longer yield is honoured -- this is
        # a floor, not an override.
        if not args.tty and args.yield_time_ms < _EXEC_YIELD_FLOOR_MS:
            updates["yield_time_ms"] = _EXEC_YIELD_FLOOR_MS
        if args.shell is None:
            updates.update(
                {
                    "cmd": f"set -o pipefail\n{args.cmd}",
                    "shell": "bash",
                    "login": False,
                }
            )
        if updates:
            args = args.model_copy(update=updates)
        return await super().run(args)


class AtlasShell(Shell):
    """Shell capability carrying instructions written for this environment."""

    async def instructions(self, manifest: Manifest) -> str | None:
        _ = manifest
        return _ATLAS_SHELL_INSTRUCTIONS


def make_atlas_shell_capability() -> Shell:
    def configure_tools(toolset: Any) -> None:
        existing = toolset.exec_command
        toolset.exec_command = AtlasExecCommandTool(
            session=existing.session,
            user=existing.user,
        )

    return AtlasShell(configure_tools=configure_tools)
