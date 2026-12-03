from __future__ import annotations

from pathlib import Path
from typing import Any

from atlas.agent_wrapper import AtlasAgentWrapper, AtlasAgentWrapperResult
from atlas.calculation_backends import merged_sandbox_context
from atlas.config import AtlasConfig
from atlas.core.schema import AtlasActionOutput
from atlas.orchestrator.state import append_run_event


def build_core_agent_wrapper(config: AtlasConfig, run_dir: Path) -> AtlasAgentWrapper:
    project_root = Path(__file__).resolve().parents[2]
    simulations_entry = (
        {"type": "dir", "src": run_dir / "simulation_directory"}
        if (run_dir / "simulation_directory").exists()
        else {"type": "empty_dir"}
    )
    state_entry = (
        {"type": "dir", "src": run_dir / "artifacts"}
        if (run_dir / "artifacts").exists()
        else {"type": "empty_dir"}
    )
    inputs_entry = (
        {"type": "dir", "src": run_dir / "input_bundle", "read_only": True}
        if (run_dir / "input_bundle").exists()
        else {"type": "empty_dir", "read_only": True}
    )
    backend_context = merged_sandbox_context(config, run_dir)
    reserved_paths = {
        "workspace/inputs",
        "workspace/simulations",
        "workspace/analysis_output",
        "workspace/skills_scratch",
        "workspace/state",
    }
    if reserved_paths.intersection(backend_context.manifest_entries):
        raise ValueError(
            "Backend sandbox additions cannot replace core workspace paths"
        )
    manifest_entries = {
        "workspace/inputs": inputs_entry,
        "workspace/simulations": simulations_entry,
        "workspace/analysis_output": {"type": "empty_dir"},
        "workspace/skills_scratch": {"type": "empty_dir"},
        "workspace/state": state_entry,
        **backend_context.manifest_entries,
    }
    environment_values = {
        **backend_context.environment_values,
        **(
            {"OPENAI_AGENTS_PYTHON": str(config.sandbox_python)}
            if config.sandbox_python
            else {}
        ),
    }
    return AtlasAgentWrapper(
        name="atlas",
        model=config.agents.core.model,
        instructions_path=project_root
        / "atlas"
        / "core"
        / "prompts"
        / "instructions.md",
        output_type=AtlasActionOutput,
        outputs_save_path=run_dir / "artifacts" / "agent_iterations",
        skills_dir=config.skills_dir,
        manifest_entries=manifest_entries,
        read_only_path_grants=list(
            {
                run_dir,
                config.skills_dir,
                *backend_context.read_only_path_grants,
            }
        ),
        environment_values=environment_values,
        reasoning_effort=config.agents.core.reasoning_effort,
        verbosity=config.agents.core.verbosity,
        max_output_tokens=config.agents.core.max_output_tokens,
    )


async def invoke_core_agent(
    *,
    config: AtlasConfig,
    run_dir: Path,
    user_prompt: str,
    prior_conversation: list[Any] | None = None,
    runner: Any | None = None,
    export_exclude_subtrees: set[str] | None = None,
) -> AtlasAgentWrapperResult:
    """Run the core ATLAS agent and return the full wrapper result.

    The caller is responsible for extracting the action via
    ``getattr(result.final_output, "action", result.final_output)``
    and for accumulating token usage from the result's token fields.

    ``export_exclude_subtrees`` names simulation-tree subtrees (relative to
    ``workspace/simulations``) to skip when writing the sandbox back to the host,
    so a still-running job's live outputs are never overwritten.

    ``prior_conversation`` is a replay-ready SDK input history used only for an
    immediate ``progress_update`` continuation. ``user_prompt`` remains the new
    string user turn appended to that history.

    Raises RuntimeError on agent failure (status != "SUCCESS"). The underlying
    error is chained as ``__cause__`` so callers can react to its type (e.g. a
    ``PermissionError`` from a root-owned resume dir), and the wrapper result is
    attached as ``wrapper_result`` so the caller can account its token spend.
    """
    wrapper = build_core_agent_wrapper(config, run_dir)
    result = await wrapper.run(
        user_prompt=user_prompt,
        prior_conversation=prior_conversation,
        max_turns=config.agents.core.max_turns,
        metadata={"run_dir": str(run_dir), "agent_role": "core"},
        runner=runner,
        export_exclude_subtrees=export_exclude_subtrees,
    )
    if result.attempts_used > 1 or result.failure_category is not None:
        append_run_event(
            run_dir,
            "core_agent_retry",
            attempts_used=result.attempts_used,
            transient_errors=result.transient_errors,
            failure_categories=result.failure_categories,
            failure_category=result.failure_category,
            retryable=result.retryable,
            outcome=result.status,
        )
    if result.status != "SUCCESS":
        err = result.error
        failure = RuntimeError(f"ATLAS core agent failed: {err}")
        # Carry the result so the caller can still bill the tokens a failed turn
        # burned; pricing lives in the orchestrator, not here.
        failure.wrapper_result = result
        raise failure from (err if isinstance(err, BaseException) else None)
    return result
