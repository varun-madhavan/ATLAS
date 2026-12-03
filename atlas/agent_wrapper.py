from __future__ import annotations

import asyncio
import json
import os
import random
import socket
import ssl
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from atlas.utils.jsonl import write_json
from atlas.utils.sandbox_files import export_sandbox_session_tree
from atlas.utils.time import utc_now_iso


EXPORT_EXCLUDE_NAMES = {"WAVECAR", "CHGCAR", "CHG", "LOCPOT"}


def _is_non_retryable(exc: BaseException) -> bool:
    """True for 4xx API errors, which are deterministic — a retry re-sends an
    identical request and burns a full agent turn for the same failure.

    429 is the exception: it describes timing, not the request, and waiting is
    the response the provider is asking for. Concurrent campaign cases share one
    account, so it is the 4xx this workflow is most likely to hit."""
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and 400 <= status < 500 and status != 429


def _classify_failure(
    exc: BaseException,
    transient_types: tuple[type[BaseException], ...],
    *,
    model_output_validation: bool = False,
) -> tuple[str, bool]:
    """Return a stable failure category and whether a fresh model call may help."""
    if model_output_validation:
        return "structured_output", True

    status = getattr(exc, "status_code", None)
    if _is_non_retryable(exc):
        return "request_configuration", False
    if isinstance(status, int) and status == 429:
        return "rate_limit", True
    if isinstance(status, int) and status >= 500:
        return "provider", True
    if isinstance(exc, transient_types):
        return ("provider" if exc.__class__.__name__.endswith("APIError") else "transport"), True

    if exc.__class__.__name__ == "MaxTurnsExceeded":
        return "max_turns", True

    if exc.__class__.__name__ == "ModelBehaviorError":
        message = str(exc).lower()
        tool_protocol_markers = (
            "without a shell tool",
            "not found in agent",
            "mcp server label",
            "client-executed tool_search calls are not supported",
        )
        if any(marker in message for marker in tool_protocol_markers):
            return "tool_protocol", True
        if "max_output_tokens" in message:
            return "output_limit", True
        if "did not produce a final response" in message:
            return "no_final_response", True
        if "incomplete" in message:
            return "incomplete_response", True
        return "model_protocol", True

    return "unclassified", False


def _accumulate_partial_usage(totals: dict[str, int], result: Any) -> None:
    """Add a failed attempt's token usage into ``totals``, so a retry does not
    hide the cost the failed attempt already incurred."""
    usage = getattr(getattr(result, "context_wrapper", None), "usage", None)
    if usage is None:
        return
    details = getattr(usage, "input_tokens_details", None)
    output_details = getattr(usage, "output_tokens_details", None)
    totals["input_tokens"] = totals.get("input_tokens", 0) + (
        getattr(usage, "input_tokens", 0) or 0
    )
    totals["output_tokens"] = totals.get("output_tokens", 0) + (
        getattr(usage, "output_tokens", 0) or 0
    )
    totals["cached_tokens"] = totals.get("cached_tokens", 0) + (
        (getattr(details, "cached_tokens", 0) or 0) if details else 0
    )
    reasoning_tokens = (
        (getattr(output_details, "reasoning_tokens", 0) or 0) if output_details else 0
    )
    if reasoning_tokens or "reasoning_tokens" in totals:
        totals["reasoning_tokens"] = totals.get("reasoning_tokens", 0) + reasoning_tokens


@dataclass
class AtlasAgentArtifact:
    type: str
    path: str


@dataclass
class AtlasAgentWrapperResult:
    status: str
    final_output: Any = None
    error: Exception | None = None
    artifacts: list[AtlasAgentArtifact] = field(default_factory=list)
    iteration_dir: Path | None = None
    conversation_history: list[Any] = field(default_factory=list)
    # Token usage extracted from the SDK result (0 when unavailable or on failure)
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    model: str = ""
    # Retry telemetry: 1 when the first attempt succeeded.
    attempts_used: int = 1
    transient_errors: list[str] = field(default_factory=list)
    failure_categories: list[str] = field(default_factory=list)
    failure_category: str | None = None
    retryable: bool = False


class AtlasAgentWrapper:
    """Run the ATLAS core agent in its sandbox."""

    def __init__(
        self,
        *,
        name: str,
        model: str,
        instructions_path: Path,
        output_type: Any,
        outputs_save_path: Path,
        skills_dir: Path | None = None,
        manifest_entries: dict[str, Any] | None = None,
        read_only_path_grants: list[Path] | None = None,
        environment_values: dict[str, str] | None = None,
        tools: list[Any] | None = None,
        reasoning_effort: str = "high",
        verbosity: str = "high",
        max_output_tokens: int | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self.instructions_path = Path(instructions_path)
        self.output_type = output_type
        self.outputs_save_path = Path(outputs_save_path)
        self.skills_dir = Path(skills_dir) if skills_dir else None
        self.manifest_entries = manifest_entries or {}
        self.read_only_path_grants = [Path(path) for path in (read_only_path_grants or [])]
        self.extra_environment_values = environment_values or {}
        self.tools = list(tools) if tools else []
        self.reasoning_effort = reasoning_effort
        self.verbosity = verbosity
        self.max_output_tokens = max_output_tokens

    def next_iteration_dir(self) -> Path:
        self.outputs_save_path.mkdir(parents=True, exist_ok=True)
        n = 1
        while True:
            candidate = self.outputs_save_path / f"iteration_{n:02d}"
            if not candidate.exists():
                candidate.mkdir(parents=True)
                return candidate
            n += 1

    def load_instructions(self, extra_instructions: str | None = None) -> str:
        instructions = self.instructions_path.read_text(encoding="utf-8").strip()
        if extra_instructions:
            instructions = f"{instructions}\n\n{extra_instructions.strip()}"
        return instructions

    def save_iteration_inputs(
        self,
        *,
        iteration_dir: Path,
        system_prompt: str,
        user_prompt: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[AtlasAgentArtifact]:
        artifacts = [
            AtlasAgentArtifact(
                "agent_system_prompt",
                str(
                    write_json(
                        iteration_dir / "system_prompt.json",
                        {"system_prompt": system_prompt},
                    )
                ),
            ),
            AtlasAgentArtifact(
                "agent_user_prompt",
                str(
                    write_json(
                        iteration_dir / "user_prompt.json", {"user_query": user_prompt}
                    )
                ),
            ),
            AtlasAgentArtifact(
                "agent_metadata",
                str(
                    write_json(
                        iteration_dir / "metadata.json",
                        {
                            "agent_name": self.name,
                            "model": self.model,
                            "reasoning_effort": self.reasoning_effort,
                            "verbosity": self.verbosity,
                            "max_output_tokens": self.max_output_tokens,
                            "timestamp": utc_now_iso(),
                            **(metadata or {}),
                        },
                    )
                ),
            ),
        ]
        return artifacts

    def save_iteration_output(
        self,
        *,
        iteration_dir: Path,
        final_output: Any,
        conversation_history: Any = None,
    ) -> list[AtlasAgentArtifact]:
        if hasattr(final_output, "model_dump"):
            final_payload = final_output.model_dump(exclude_none=True, mode="json")
        else:
            final_payload = final_output
        return [
            AtlasAgentArtifact(
                "agent_final_output",
                str(write_json(iteration_dir / "final_output.json", final_payload)),
            ),
            AtlasAgentArtifact(
                "agent_conversation_history",
                str(
                    write_json(
                        iteration_dir / "conversation_history.json",
                        conversation_history or [],
                    )
                ),
            ),
        ]

    # TODO: remove extra_instructions as it should be added to the user prompt,
    # not the system prompt.
    async def run(
        self,
        *,
        user_prompt: str,
        prior_conversation: list[Any] | None = None,
        extra_instructions: str | None = None,
        max_turns: int = 40,
        metadata: dict[str, Any] | None = None,
        runner: Any | None = None,
        export_exclude_subtrees: set[str] | None = None,
    ) -> AtlasAgentWrapperResult:
        import httpx
        import openai

        # openai.APIError is the base of every SDK error, including the bare
        # APIError the streaming path raises for mid-stream server failures.
        # _is_non_retryable filters its deterministic 4xx subclasses back out.
        _TRANSIENT = (
            httpx.TimeoutException,
            httpx.NetworkError,
            openai.APIError,
            ssl.SSLError,
            socket.timeout,
            asyncio.TimeoutError,
        )
        _BACKOFF = [30, 120]

        iteration_dir = self.next_iteration_dir()
        system_prompt = self.load_instructions(extra_instructions)
        agent_input: str | list[Any] = user_prompt
        if prior_conversation is not None:
            agent_input = [
                *prior_conversation,
                {"role": "user", "content": user_prompt},
            ]
        artifacts = self.save_iteration_inputs(
            iteration_dir=iteration_dir,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            metadata=metadata,
        )
        partial_items: list = []
        # Tokens burned by attempts that failed; carried into the final result so
        # a retry never hides the cost of what preceded it.
        carried_usage: dict[str, int] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
        }
        transient_errors: list[str] = []
        failure_categories: list[str] = []
        attempts_used = 0
        failure_category: str | None = None
        retryable_failure = False
        try:
            last_error: Exception | None = None
            last_category: str | None = None
            runner_output = None
            final_output = None
            for attempt in range(3):
                attempts_used = attempt + 1
                if attempt > 0:
                    # Jitter so concurrent campaign runs do not retry in lockstep
                    # against a provider incident they all hit simultaneously.
                    delay = _BACKOFF[attempt - 1] * (1 + random.uniform(0, 0.25))
                    write_json(
                        iteration_dir / f"final_output_attempt_{attempt}.json",
                        {"error": str(last_error), "error_type": last_error.__class__.__name__},
                    )
                    if partial_items:
                        write_json(
                            iteration_dir / f"conversation_history_attempt_{attempt}.json",
                            partial_items,
                        )
                    print(
                        f"[atlas] Retryable LLM error on attempt {attempt}/3 "
                        f"({last_category}: {last_error.__class__.__name__}). "
                        f"Retrying in {delay:.0f}s...",
                        flush=True,
                    )
                    await asyncio.sleep(delay)
                partial_items.clear()
                validation_failure = False
                try:
                    if runner is None:
                        runner_output = await self._run_with_agents_sdk(
                            system_prompt=system_prompt,
                            agent_input=agent_input,
                            max_turns=max_turns,
                            metadata=metadata or {},
                            partial_items=partial_items,
                            partial_usage=carried_usage,
                            iteration_dir=iteration_dir,
                            export_exclude_subtrees=export_exclude_subtrees,
                        )
                    else:
                        runner_output = await runner(
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            agent_input=agent_input,
                        )
                    raw_output = getattr(runner_output, "final_output", runner_output)
                    try:
                        final_output = self._validate_output(raw_output)
                    except Exception:
                        validation_failure = True
                        _accumulate_partial_usage(carried_usage, runner_output)
                        raise
                    break
                except Exception as exc:
                    category, retryable = _classify_failure(
                        exc,
                        _TRANSIENT,
                        model_output_validation=validation_failure,
                    )
                    failure_category = category
                    retryable_failure = retryable
                    failure_categories.append(category)
                    if not retryable:
                        raise
                    last_error = exc
                    last_category = category
                    transient_errors.append(exc.__class__.__name__)
                    if attempt == 2:
                        print(
                            f"[atlas] All 3 LLM attempts failed. "
                            f"Last error: {exc.__class__.__name__}: {exc}",
                            flush=True,
                        )
                        raise

            # The model call and output validation succeeded. Any later local
            # persistence/conversation error must not inherit retryability from
            # an earlier failed model attempt.
            failure_category = None
            retryable_failure = False
            conversation_history = []
            to_input_list = getattr(runner_output, "to_input_list", None)
            if callable(to_input_list):
                conversation_history = to_input_list()
            artifacts.extend(
                self.save_iteration_output(
                    iteration_dir=iteration_dir,
                    final_output=final_output,
                    conversation_history=conversation_history,
                )
            )
            # Extract token usage defensively — gracefully degrades to 0 if the SDK
            # does not expose usage (e.g. custom runner= path used in tests).
            _ctx = getattr(runner_output, "context_wrapper", None)
            usage_obj = getattr(_ctx, "usage", None)
            _input_tokens: int = getattr(usage_obj, "input_tokens", 0) or 0
            _output_tokens: int = getattr(usage_obj, "output_tokens", 0) or 0
            _details = getattr(usage_obj, "input_tokens_details", None)
            _output_details = getattr(usage_obj, "output_tokens_details", None)
            _cached_tokens: int = getattr(_details, "cached_tokens", 0) if _details else 0
            _reasoning_tokens: int = (
                getattr(_output_details, "reasoning_tokens", 0) if _output_details else 0
            )
            return AtlasAgentWrapperResult(
                status="SUCCESS",
                final_output=final_output,
                artifacts=artifacts,
                iteration_dir=iteration_dir,
                conversation_history=conversation_history,
                input_tokens=_input_tokens + carried_usage.get("input_tokens", 0),
                output_tokens=_output_tokens + carried_usage.get("output_tokens", 0),
                cached_tokens=_cached_tokens + carried_usage.get("cached_tokens", 0),
                reasoning_tokens=_reasoning_tokens
                + carried_usage.get("reasoning_tokens", 0),
                model=self.model,
                attempts_used=attempts_used,
                transient_errors=transient_errors,
                failure_categories=failure_categories,
            )
        except Exception as exc:
            artifacts.extend(
                self.save_iteration_output(
                    iteration_dir=iteration_dir,
                    final_output={
                        "error": str(exc),
                        "error_type": exc.__class__.__name__,
                    },
                    conversation_history=partial_items,
                )
            )
            return AtlasAgentWrapperResult(
                status="FAILURE",
                error=exc,
                artifacts=artifacts,
                iteration_dir=iteration_dir,
                conversation_history=list(partial_items),
                # Attempts that died mid-stream still burned real tokens. Report
                # them so an exhausted retry is not recorded as zero spend.
                input_tokens=carried_usage.get("input_tokens", 0),
                output_tokens=carried_usage.get("output_tokens", 0),
                cached_tokens=carried_usage.get("cached_tokens", 0),
                reasoning_tokens=carried_usage.get("reasoning_tokens", 0),
                model=self.model,
                attempts_used=attempts_used,
                transient_errors=transient_errors,
                failure_categories=failure_categories,
                failure_category=failure_category,
                retryable=retryable_failure,
            )

    def _validate_output(self, payload: Any) -> Any:
        if hasattr(self.output_type, "validate_python"):
            return self.output_type.validate_python(payload)
        if isinstance(self.output_type, TypeAdapter):
            return self.output_type.validate_python(payload)
        if hasattr(self.output_type, "model_validate"):
            return self.output_type.model_validate(payload)
        return payload

    def sandbox_environment_values(self) -> dict[str, str]:
        python_exec = Path(
            self.extra_environment_values.get("OPENAI_AGENTS_PYTHON")
            or os.getenv("OPENAI_AGENTS_PYTHON")
            or sys.executable
        ).expanduser().absolute()
        existing_path = os.getenv("PATH", "")
        path_parts = [
            part
            for part in existing_path.split(os.pathsep)
            if part and Path(part).resolve() != Path("/opt/X11/bin").resolve()
        ]
        python_bin_dir = str(python_exec.parent)
        if python_bin_dir not in path_parts:
            path_parts.insert(0, python_bin_dir)
        values = {
            "OPENAI_AGENTS_PYTHON": str(python_exec),
            "PATH": os.pathsep.join(path_parts),
            "MPLBACKEND": os.getenv("MPLBACKEND", "Agg"),
            "MPLCONFIGDIR": os.getenv("MPLCONFIGDIR", "workspace/analysis_output/mplconfig"),
        }
        values.update(self.extra_environment_values)
        # The local SDK overlays this manifest on the controller's environment.
        values["OPENAI_API_KEY"] = ""
        values["AGENTIC_TS_ENV_FILE"] = ""
        return values

    async def _run_with_agents_sdk(
        self,
        *,
        system_prompt: str,
        agent_input: str | list[Any],
        max_turns: int,
        metadata: dict[str, Any],
        partial_items: list | None = None,
        partial_usage: dict[str, int] | None = None,
        iteration_dir: Path,
        export_exclude_subtrees: set[str] | None = None,
    ) -> Any:
        from agents import ModelSettings, Runner, RunItemStreamEvent
        from agents.agent_output import AgentOutputSchema
        from agents.run import RunConfig
        from agents.sandbox import Manifest, SandboxAgent, SandboxRunConfig
        from agents.sandbox.capabilities import (
            Capabilities,
            Filesystem,
            Shell,
            Skills,
        )
        from agents.sandbox.entries import Dir, LocalDir, LocalFile
        from agents.sandbox.manifest import Environment
        from agents.sandbox.types import Permissions
        from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient
        from agents.sandbox.workspace_paths import SandboxPathGrant
        from openai.types.shared import Reasoning

        from atlas.core.sandbox_filesystem import make_atlas_filesystem_capability
        from atlas.core.sandbox_shell import make_atlas_shell_capability
        from atlas.core.skills import RecoverableLocalDirLazySkillSource

        entries: dict[str, Any] = {}
        for target, spec in self.manifest_entries.items():
            entry_type = spec.get("type", "empty_dir")
            src = spec.get("src")
            if spec.get("read_only"):
                owner = 5 if entry_type in {"dir", "empty_dir"} else 4
                permissions = Permissions(owner=owner, directory=entry_type != "file")
            else:
                permissions = Permissions()
            if entry_type == "file":
                entries[target] = LocalFile(src=str(src), permissions=permissions)
            elif entry_type == "dir":
                entries[target] = LocalDir(src=str(src), permissions=permissions)
            else:
                entries[target] = Dir(permissions=permissions)
        environment_values = self.sandbox_environment_values()
        python_exec = Path(environment_values["OPENAI_AGENTS_PYTHON"])
        path_grants = [
            SandboxPathGrant(
                path=str(python_exec.parent.parent),
                read_only=True,
                description="Allow sandboxed Python runtime libs for Unix local runs",
            )
        ]
        for path in self.read_only_path_grants:
            path_grants.append(
                SandboxPathGrant(
                    path=str(path.resolve()),
                    read_only=True,
                    description="ATLAS read-only host path",
                )
            )
        manifest = Manifest(
            entries=entries,
            environment=Environment(value=environment_values),
            extra_path_grants=tuple(path_grants),
        )
        capabilities = Capabilities.default()
        if not any(isinstance(capability, Shell) for capability in capabilities):
            raise RuntimeError(
                "agents SDK default capabilities no longer include a Shell; "
                "ATLAS shell hardening needs review"
            )
        capabilities = [
            make_atlas_shell_capability()
            if isinstance(capability, Shell)
            else make_atlas_filesystem_capability()
            if isinstance(capability, Filesystem)
            else capability
            for capability in capabilities
        ]
        if self.skills_dir:
            capabilities += [
                Skills(
                    lazy_from=RecoverableLocalDirLazySkillSource(
                        source=LocalDir(src=str(self.skills_dir))
                    )
                )
            ]
        output_schema = AgentOutputSchema(self.output_type, strict_json_schema=False)
        agent = SandboxAgent(
            name=self.name,
            model=self.model,
            instructions=system_prompt,
            model_settings=ModelSettings(
                reasoning=Reasoning(effort=self.reasoning_effort),
                verbosity=self.verbosity,
                max_tokens=self.max_output_tokens,
                extra_args={"timeout": 600.0},
            ),
            output_type=output_schema,
            default_manifest=manifest,
            capabilities=capabilities,
            tools=self.tools,
        )
        sandbox_client = UnixLocalSandboxClient()
        sandbox_session = await sandbox_client.create(manifest=manifest)
        try:
            run_config = RunConfig(
                sandbox=SandboxRunConfig(session=sandbox_session, manifest=manifest)
            )
            result = Runner.run_streamed(
                agent, agent_input, max_turns=max_turns, run_config=run_config
            )
            try:
                async for event in result.stream_events():
                    if partial_items is not None and isinstance(event, RunItemStreamEvent):
                        try:
                            partial_items.append(event.item.to_input_item())
                        except Exception:
                            pass
                await self._export_workspace_after_run(
                    sandbox_session=sandbox_session, metadata=metadata,
                    iteration_dir=iteration_dir,
                    export_exclude_subtrees=export_exclude_subtrees,
                )
            except BaseException:
                # Best-effort accounting only. This must never mask the original
                # exception: that exception decides whether the turn is retried,
                # so replacing it with a bookkeeping error would turn a
                # recoverable blip into a fatal run.
                if partial_usage is not None:
                    try:
                        _accumulate_partial_usage(partial_usage, result)
                    except Exception:
                        pass
                raise
            return result
        finally:
            try:
                await sandbox_session.stop()
                await sandbox_session.shutdown()
            finally:
                await sandbox_client.delete(sandbox_session)

    async def _export_workspace_after_run(
        self, *, sandbox_session: Any, metadata: dict[str, Any], iteration_dir: Path,
        export_exclude_subtrees: set[str] | None = None,
    ) -> None:
        run_dir_raw = metadata.get("run_dir")
        if not run_dir_raw:
            return
        run_dir = Path(run_dir_raw)
        await export_sandbox_session_tree(
            sandbox_session,
            "workspace/simulations",
            run_dir / "simulation_directory",
            exclude_names=EXPORT_EXCLUDE_NAMES,
            exclude_subtrees=export_exclude_subtrees,
        )
        await export_sandbox_session_tree(sandbox_session, "workspace/state", run_dir / "artifacts")
        try:
            await export_sandbox_session_tree(
                sandbox_session,
                "workspace/analysis_output",
                run_dir / "atlas_analysis_output" / iteration_dir.name,
            )
        except Exception as exc:
            print(f"[atlas] Warning: failed to export analysis_output: {exc}", flush=True)


def load_json_trace(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
