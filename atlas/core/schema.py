from __future__ import annotations

from pathlib import PurePosixPath
from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, Field, TypeAdapter, field_validator, model_validator


class RuntimeActionBase(BaseModel):
    action_type: str


class AtlasJobSpec(BaseModel):
    """Specification for a single calculation to be submitted by ATLAS. One
    AtlasJobSpec corresponds to one scheduler job. All input files for the calculation
    must already exist at calculation_path inside the sandbox before this action is
    returned."""

    calculation_backend: str | None = Field(
        default=None,
        description="Backend identity from the available catalog. Required in multi-backend runs; different jobs in one batch may choose different backends. Resources are resolved by the host.",
    )
    job_name: str = Field(
        description=(
            "Short, human-readable name for the SLURM job (no spaces; underscores are "
            "fine). Used as the job display name in the queue and in log filenames. "
            "Example: 'neb_H2O_Cu111_r0'."
        )
    )
    calculation_path: str = Field(
        description=(
            "Path to the calculation directory under the sandbox workspace. "
            "Must follow the structure 'workspace/simulations/<run_label>/attempt_<N>'. "
            "Must not be an absolute path and must not escape the workspace. "
            "Example: 'workspace/simulations/run_001_go_is/attempt_1'."
        )
    )
    group_id: str = Field(
        description=(
            "Identifier grouping logically related calculations — typically the reaction "
            "or system being studied (e.g., 'H2O_dissoc_Cu111'). All jobs in the same "
            "NEB pathway or for the same reaction endpoint pair should share a group_id "
            "so the monitor can track them together."
        )
    )
    time_limit: str = Field(
        description=(
            "SLURM wall-time limit in HH:MM:SS format. Be generous for NEB and dimer "
            "jobs, which can run long. Respect the configured maximum. If a calculation "
            "takes longer, restart as required."
        )
    )
    calculation_type: Literal[
        "endpoint", "neb", "saddle", "dimer", "frequency", "irc", "other"
    ] = Field(
        default="other",
        description=(
            "Backend-neutral calculation kind for resource policy and reporting. "
            "Use 'neb' for both NEB and CI-NEB path jobs. Use 'endpoint' for "
            "single-structure endpoint optimization or relaxation, 'saddle' for "
            "generic local saddle optimization, 'dimer' for dimer saddle refinement, "
            "'frequency' for vibrational analysis, 'irc' for "
            "intrinsic reaction-coordinate connectivity calculations, and 'other' "
            "when the job does not fit these categories."
        ),
    )
    expected_outputs: list[str] = Field(
        default_factory=list,
        description=(
            "List of output file names or relative paths (within calculation_path) that "
            "the agent expects to inspect after scheduler completion. These are advisory "
            "and do not control whether the scheduler job is considered completed. "
            "Typical VASP entries: ['OUTCAR', 'CONTCAR', 'vasprun.xml']. Leave empty "
            "only if no advisory output list is useful."
        ),
    )
    notes: str | None = Field(
        default=None,
        description=(
            "Optional free-text notes visible in logs and the dashboard. Use this to "
            "record non-obvious setup decisions, known issues, or context that is not "
            "captured by the structured fields — e.g., 'restarted from failed NEB run, "
            "spring constant halved'."
        ),
    )

    @field_validator("calculation_path")
    @classmethod
    def validate_calculation_path(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(
                f"calculation_path must be relative and stay in workspace: {value}"
            )
        return value

    @field_validator("time_limit")
    @classmethod
    def validate_time_limit(cls, value: str) -> str:
        parts = value.split(":")
        if len(parts) not in {2, 3} or not all(part.isdigit() for part in parts):
            raise ValueError("time_limit must be a positive HH:MM:SS or MM:SS duration")
        values = [int(part) for part in parts]
        if (
            values[-1] >= 60
            or (len(values) == 3 and values[-2] >= 60)
            or not any(values)
        ):
            raise ValueError(
                "time_limit must be positive with minutes/seconds below 60"
            )
        return value


class SubmitJobsAction(RuntimeActionBase):
    """Use when you have new calculations ready to submit and need to wait for results
    before deciding the next step. The orchestrator will submit the jobs through the
    configured scheduler and re-invoke you once they reach a terminal state. This is the
    normal action for every iteration that is not a final outcome — submit, wait,
    analyse, repeat."""

    action_type: Literal["submit_jobs"] = "submit_jobs"
    batch_id: str = Field(
        description=(
            "Unique identifier for this submission batch, used to correlate all jobs "
            "submitted together and to namespace monitor state. Use a short, descriptive "
            "slug — e.g., 'neb_H2O_Cu111_round2'. Must be unique across all batches in "
            "the run."
        )
    )
    resume_mode: Literal["all_terminal", "any_terminal"] = Field(
        default="all_terminal",
        description=(
            "Controls when the orchestrator wakes up after submitting this batch. "
            "'all_terminal': wait until every job in the batch has reached a terminal "
            "state (completed, failed, cancelled) before resuming — use for NEB images "
            "that must all finish before analysis. "
            "'any_terminal': resume as soon as at least one job reaches a terminal state "
            "— use when early results can trigger the next decision."
        ),
    )
    jobs: list[AtlasJobSpec] = Field(
        min_length=1,
        description=(
            "Ordered list of job specifications to submit in this batch. All jobs are "
            "submitted together; the monitor tracks them as a unit. Must contain at "
            "least one job. Each job must have a unique job_name within the batch."
        ),
    )
    notes: str | None = Field(
        default=None,
        description=(
            "Optional free-text notes about this submission batch visible in logs and "
            "the dashboard — e.g., the strategic rationale for this set of calculations "
            "or what outcome is expected."
        ),
    )


class EscalationOption(BaseModel):
    """One mutually exclusive choice presented to the operator during an escalation.
    Always include at least your recommended option plus at least one alternative so the
    operator has a meaningful choice."""

    id: str = Field(
        description=(
            "Machine-readable identifier for this option. Must be unique within the "
            "options list and match the recommended_option value if this option is being "
            "recommended. Use short lowercase slugs — e.g., 'retry_neb', 'switch_dimer'."
        )
    )
    label: str = Field(
        description=(
            "Short, human-readable label shown to the operator in the UI — e.g., "
            "'Retry NEB with tighter spring constants'. Keep under ~60 characters."
        )
    )
    description: str | None = Field(
        default=None,
        description=(
            "Detailed explanation of what this option entails, including expected "
            "consequences, required follow-up steps, and any trade-offs. Helps the "
            "operator make an informed decision. Leave None only for trivially obvious "
            "options."
        ),
    )


class EscalateAction(RuntimeActionBase):
    """Use when a decision is required that you cannot make autonomously and the run could
    still continue given the right choice. Prefer this over fatal_error whenever the issue
    is scientific rather than related to the simulation environment or orchestration. Only
    escalate if you have genuinely exhausted reasonable debugging actions or are over 120%
    of the budget threshold."""

    action_type: Literal["escalate"] = "escalate"
    question: str = Field(
        description=(
            "The decision question being escalated to the human operator. Should be a "
            "complete, self-contained question that clearly states what needs to be "
            "decided and why the agent cannot resolve it autonomously. Include relevant "
            "numerical context (e.g., barrier heights, convergence values) inline."
        )
    )
    recommended_option: str = Field(
        description=(
            "The id of the option the agent recommends. Must exactly match one of the "
            "id values in the options list. The agent should always provide a "
            "recommendation — do not leave this ambiguous."
        )
    )
    options: list[EscalationOption] = Field(
        min_length=1,
        description=(
            "Ordered list of mutually exclusive options for the operator to choose from. "
            "Must contain at least one option. Present the recommended option first. "
            "Each option must have a unique id."
        ),
    )
    context_paths: list[str] = Field(
        default_factory=list,
        description=(
            "Paths to files or artifacts (relative to the sandbox simulation root) that "
            "provide context for the operator's decision — e.g., OUTCAR files, energy "
            "profile plots, or convergence logs. The dashboard will surface these as "
            "clickable links."
        ),
    )


class FinalSuccessAction(RuntimeActionBase):
    """Use only when a transition state has been fully confirmed and the workflow is
    complete. Required evidence before using this action: (1) the local saddle
    optimization is force-converged, (2) vibrational analysis confirms exactly one
    significant imaginary mode aligned with the claimed elementary step, (3) a
    converged NEB containing that same saddle or a bidirectional native IRC directly
    identifies the two adjacent minima, and (4) the verified elementary connections
    form a complete chain from the requested IS to FS. Dimer is a local method and does
    not itself provide pathway evidence. An unconverged NEB is not a failure when a
    dimer saddle is subsequently validated by VFA and IRC. Do not use this action when
    any required connection is missing or inconclusive; submit the clear next
    calculation when possible, and escalate only when a genuine operator decision is
    required."""

    action_type: Literal["final_success"] = "final_success"
    transition_state_geometry_path: str = Field(
        description=(
            "Path to the converged transition-state geometry file (relative to the "
            "sandbox simulation root). Typically the CONTCAR or a renamed POSCAR from "
            "the CI-NEB or dimer saddle-point calculation. This file is the primary "
            "deliverable of the workflow."
        )
    )
    barrier_estimate: str = Field(
        description=(
            "Energy barrier estimate as a human-readable string with units — e.g., "
            "'0.82 eV' or '1.14 eV (forward), 0.31 eV (reverse)'. Derived from the "
            "difference between the saddle-point energy and the reactant energy. State "
            "the sign convention and reference explicitly if non-standard."
        )
    )
    ts_step_description: str = Field(
        description=(
            "Concise description of the atomic motion that defines the transition state — "
            "which bonds break or form, which atoms move most, and the geometric character "
            "of the saddle point. Should be specific enough to identify the TS mode "
            "without reading the geometry file. Example: 'O–H bond breaking with H "
            "transferring from water to surface Cu atop site; imaginary mode ~350i cm⁻¹'."
        )
    )
    validation_rationale: str = Field(
        description=(
            "Explanation of why this structure is accepted as a valid transition state. "
            "Reference the local force convergence, the single aligned imaginary mode, "
            "and the direct NEB/IRC connectivity evidence appropriate to the method. "
            "All scientific success criteria must be verified; unresolved criteria "
            "are incompatible with final_success."
        )
    )
    supporting_artifact_paths: list[str] = Field(
        default_factory=list,
        description=(
            "Paths to supporting output files (relative to the sandbox simulation root) "
            "that corroborate the result — e.g., OUTCAR with frequency data, NEB energy "
            "profile plot, vasprun.xml. Include everything the operator would need to "
            "independently verify the result."
        ),
    )
    caveats: list[str] = Field(
        default_factory=list,
        description=(
            "List of known limitations, approximations, or unverified assumptions about "
            "this result — e.g., 'Imaginary frequency not confirmed; vibrational "
            "calculation did not converge', 'Barrier may shift with van der Waals "
            "correction'. Use an empty list only if there are genuinely no caveats."
        ),
    )
    details: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Flexible machine-readable results. Prefer the atlas.final_success.v1 "
            "convention from the report-final-success skill (reaction, "
            "level_of_theory, states, and transition_states). Omit unavailable or "
            "inapplicable fields and add fields needed by the chemistry."
        ),
    )


class FatalErrorAction(RuntimeActionBase):
    """Use when an unrecoverable condition makes it impossible to continue the workflow,
    regardless of operator input. Examples: endpoint geometries are incompatible and
    cannot form a valid NEB path, a required input file is missing or corrupted, VASP
    crashes repeatedly with an error that has no known fix. Do not use for recoverable
    failures (e.g. SCF convergence issues, wall-time exceeded) — those warrant a retry
    via submit_jobs or a human decision via escalate. Do not use fatal_error for a
    suspected workflow-protocol mistake or because a tool-shaped text message produced
    no result. An early or intermediate progress_update, whether intentional or
    accidental, is never evidence of an unrecoverable condition and is never grounds
    for fatal_error. Text that resembles a tool call is not a tool invocation. Continue
    with the actual registered tools and finish with the correct action unless external
    evidence establishes a genuinely unrecoverable condition."""

    action_type: Literal["fatal_error"] = "fatal_error"
    error_type: str = Field(
        description=(
            "Short category label for the error — e.g., 'vasp_scf_divergence', "
            "'missing_contcar', 'endpoint_incompatible', 'slurm_timeout', "
            "'sandbox_path_violation'. Used for programmatic filtering in the dashboard "
            "and post-run analysis. Use snake_case."
        )
    )
    message: str = Field(
        description=(
            "Full human-readable description of the fatal error. Include what was "
            "attempted, what went wrong, what was observed in the outputs (e.g., last "
            "OUTCAR lines, SLURM exit code), and why the workflow cannot continue. "
            "Should be detailed enough to diagnose the issue without re-reading raw logs."
        )
    )
    context_paths: list[str] = Field(
        default_factory=list,
        description=(
            "Paths to files relevant to diagnosing this error (relative to the sandbox "
            "simulation root) — e.g., the failing OUTCAR, stderr log, or INCAR. The "
            "dashboard will surface these for the operator. Include all files that "
            "contain direct evidence of the failure."
        ),
    )
    details: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Additional structured error metadata — e.g., {'slurm_job_id': '4829301', "
            "'exit_code': 137, 'last_ionic_step': 12}. Use consistent key names to "
            "enable automated error triage across runs."
        ),
    )


class ProgressUpdateAction(RuntimeActionBase):
    """
    Each time you return any output, if the output doesn't contain any tool calls, then the SDK will require you to include a valid output schema. In case this happens while you're still running your analysis and are not ready to return a terminal action yet, you may use `progress_update`. The `progress_update` action exists as an **optional** safe nonterminal yield when an action needs to be emitted before there is enough evidence to submit work, declare success, escalate, or report a genuinely fatal error. You can emit this as a placeholder when a particular output doesn't include any tool calls; the orchestrator starts a new SDK invocation with the prior conversation context so you can continue your analysis. You do not need to give informative progress updates otherwise.

    If you accidentally emit a `progress_update` or another action-shaped object as commentary, it is treated as plain text only unless you end your invocation after emitting this. The orchestrator has not received an action and the scheduler is unaffected. Do not return `fatal_error`, escalate, stop, or attempt to undo it. Continue working with the actual registered tools, then end the invocation with the correct structured action. Neither action-shaped commentary nor an intentional nonterminal yield is evidence of an unrecoverable error.
    """

    action_type: Literal["progress_update"] = "progress_update"
    message: str = Field(
        description=(
            "Progress note describing what has been completed in this invocation "
            "and what will be done on the next invocation."
        )
    )
    context_paths: Optional[list[str]] = Field(
        default=None,
        description="Optional paths to files relevant to this progress update.",
    )


class WaitForJobsAction(RuntimeActionBase):
    """
    If active scheduler jobs are the only blocker and no useful independent work can proceed until they finish, you can use the `wait_for_jobs` action. This pauses agent execution and lets the monitor wake you when the requested jobs become terminal. Do not use `progress_update` to poll running jobs.
    """

    action_type: Literal["wait_for_jobs"] = "wait_for_jobs"
    job_ids: list[str] = Field(
        min_length=1,
        description=(
            "Unique ATLAS job identifiers to wait for, such as "
            "'atlas_job_000013'. Use the identifiers shown in the active-job summary, "
            "not scheduler-native job IDs."
        ),
    )
    resume_mode: Literal["all_terminal", "any_terminal"] = Field(
        default="all_terminal",
        description=(
            "'all_terminal' wakes the workflow after every selected job reaches a "
            "terminal state. 'any_terminal' wakes it after the first selected job "
            "reaches a terminal state. Terminal includes completion, failure, and "
            "cancellation."
        ),
    )
    message: str = Field(
        description=(
            "Why no useful independent work can proceed until the selected jobs "
            "change state, and what outputs will be inspected after wake-up."
        )
    )
    context_paths: list[str] = Field(
        default_factory=list,
        description="Optional paths documenting the jobs or planned follow-up.",
    )

    @field_validator("job_ids")
    @classmethod
    def validate_unique_job_ids(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("job_ids must be unique")
        return value


AtlasAction = Annotated[
    SubmitJobsAction
    | EscalateAction
    | FinalSuccessAction
    | FatalErrorAction
    | ProgressUpdateAction
    | WaitForJobsAction,
    Field(discriminator="action_type"),
]

AtlasActionAdapter: TypeAdapter[AtlasAction] = TypeAdapter(AtlasAction)


class AtlasActionOutput(BaseModel):
    """Final action envelope returned after all tool work for the invocation is
    complete. Never use it to encode a tool request or intermediate commentary."""

    action: AtlasAction

    @model_validator(mode="before")
    @classmethod
    def accept_flat_action(cls, value: Any) -> Any:
        if isinstance(value, dict) and "action" not in value and "action_type" in value:
            return {"action": value}
        return value


def validate_atlas_action(payload: Any) -> AtlasAction:
    if isinstance(payload, AtlasActionOutput):
        return payload.action
    return AtlasActionAdapter.validate_python(payload)
