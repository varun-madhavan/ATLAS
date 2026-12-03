from __future__ import annotations

from pathlib import Path

import pytest

from atlas.config import (
    AtlasConfig,
    SlurmConfig,
    load_atlas_config,
    validate_live_config_paths,
)
from atlas.core.schema import (
    AtlasActionOutput,
    FinalSuccessAction,
    validate_atlas_action,
)


def write_config(path: Path) -> None:
    path.write_text(
        """
run_id: atlas_test
inputs_dir: inputs
outputs_dir: outputs
shared_cache_dir: outputs/cache
skills_dir: skills
sandbox_network: false
calculation_backend: vasp
vasp:
  pseudopotential_library: pseudos
slurm:
  account: test_account
budget:
  total_cpu_hours: 100
""",
        encoding="utf-8",
    )


def test_load_atlas_config_resolves_paths(tmp_path: Path) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_path = config_dir / "atlas.yaml"
    write_config(config_path)

    config = load_atlas_config(config_path)

    assert config.run_id == "atlas_test"
    assert config.outputs_dir == tmp_path / "outputs"
    assert config.shared_cache_dir == tmp_path / "outputs" / "cache"
    assert config.inputs_dir == tmp_path / "inputs"
    assert config.vasp.pseudopotential_library == tmp_path / "pseudos"
    assert config.slurm.poll_minutes == 30
    assert config.slurm.conda_env == "base"
    assert config.slurm.conda_sh is None
    assert config.agents.core.reasoning_effort == "high"
    assert config.agents.core.max_output_tokens == 128_000
    assert config.resource_caps.max_agent_restarts == 1


def test_model_and_restart_limits_must_be_nonnegative(tmp_path: Path) -> None:
    payload = _base_config_payload(tmp_path)
    payload["slurm"] = {"account": "acct"}
    payload["agents"] = {"core": {"max_output_tokens": 0}}
    with pytest.raises(ValueError, match="max_output_tokens"):
        AtlasConfig.model_validate(payload)

    payload["agents"] = {"core": {"max_output_tokens": 128_000}}
    payload["resource_caps"] = {"max_agent_restarts": -1}
    with pytest.raises(ValueError, match="max_agent_restarts"):
        AtlasConfig.model_validate(payload)


def test_model_output_limit_can_explicitly_use_provider_default(tmp_path: Path) -> None:
    payload = _base_config_payload(tmp_path)
    payload["slurm"] = {"account": "acct"}
    payload["agents"] = {"core": {"max_output_tokens": None}}

    config = AtlasConfig.model_validate(payload)

    assert config.agents.core.max_output_tokens is None


def test_load_atlas_config_expands_python_home_paths(
    tmp_path: Path, monkeypatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_path = config_dir / "atlas.yaml"
    write_config(config_path)
    with config_path.open("a", encoding="utf-8") as handle:
        handle.write(
            """
orchestrator_python: ~/miniconda3/bin/python
sandbox_python: ~/miniconda3/bin/python
"""
        )

    config = load_atlas_config(config_path)

    expected = home / "miniconda3" / "bin" / "python"
    assert config.orchestrator_python == expected
    assert config.sandbox_python == expected


def test_slurm_config_rejects_memory_and_mem_per_cpu_together() -> None:
    with pytest.raises(ValueError, match="memory"):
        SlurmConfig.model_validate(
            {
                "account": "acct",
                "memory": "120G",
                "mem_per_cpu": "2G",
            }
        )


def _base_config_payload(tmp_path: Path) -> dict:
    return {
        "run_id": "t",
        "inputs_dir": tmp_path / "inputs",
        "shared_cache_dir": tmp_path / "cache",
        "calculation_backend": "vasp",
        "vasp": {"pseudopotential_library": tmp_path / "pseudos"},
        "budget": {"total_cpu_hours": 100},
    }


def test_brev_scheduler_config_validates_and_resolves_properties(
    tmp_path: Path,
) -> None:
    payload = _base_config_payload(tmp_path)
    payload["scheduler_type"] = "brev"
    payload["brev"] = {"poll_minutes": 15}
    config = AtlasConfig.model_validate(payload)
    assert config.scheduler_type == "brev"
    assert config.slurm is None
    assert config.poll_minutes == 15
    assert config.cpus_per_task == 1  # GPU VASP: one rank per GPU, no multiplier


def test_slurm_properties_resolve_from_slurm_block(tmp_path: Path) -> None:
    payload = _base_config_payload(tmp_path)
    payload["scheduler_type"] = "slurm"
    payload["slurm"] = {"account": "acct", "cpus_per_task": 4, "poll_minutes": 10}
    config = AtlasConfig.model_validate(payload)
    assert config.poll_minutes == 10
    assert config.cpus_per_task == 4


def test_scheduler_requires_matching_block(tmp_path: Path) -> None:
    brev_missing = _base_config_payload(tmp_path)
    brev_missing["scheduler_type"] = "brev"
    with pytest.raises(ValueError, match="brev config is required"):
        AtlasConfig.model_validate(brev_missing)

    slurm_missing = _base_config_payload(tmp_path)
    slurm_missing["scheduler_type"] = "slurm"
    with pytest.raises(ValueError, match="slurm config is required"):
        AtlasConfig.model_validate(slurm_missing)


def test_orca_ase_example_uses_orca_module_and_per_cpu_memory() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    config = load_atlas_config(repo_root / "configs/examples/orca_ase_slurm.yaml")

    assert config.calculation_backend == "orca_ase"
    assert config.orca_ase.orca_nprocs == 1
    assert config.orca_ase.neb_cores_per_image == 2
    assert config.slurm.partition is None
    assert config.slurm.memory is None
    assert config.slurm.mem_per_cpu == "2000M"
    assert config.slurm.modules == ["orca"]


def test_validate_live_config_paths_reports_missing_paths(tmp_path: Path) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_path = config_dir / "atlas.yaml"
    write_config(config_path)
    config = load_atlas_config(config_path)

    try:
        validate_live_config_paths(config)
    except FileNotFoundError as exc:
        message = str(exc)
        assert "inputs_dir" in message
        assert "vasp.pseudopotential_library" in message
    else:
        raise AssertionError("missing live config paths should raise")


def test_submit_jobs_action_validates_paths() -> None:
    action = validate_atlas_action(
        {
            "action_type": "submit_jobs",
            "batch_id": "batch_1",
            "jobs": [
                {
                    "job_name": "neb",
                    "calculation_path": "workspace/simulations/run_001_neb/attempt_1",
                    "group_id": "g1",
                    "time_limit": "01:00:00",
                }
            ],
        }
    )
    assert action.action_type == "submit_jobs"


def test_submit_jobs_action_accepts_calculation_type() -> None:
    action = validate_atlas_action(
        {
            "action_type": "submit_jobs",
            "batch_id": "batch_1",
            "jobs": [
                {
                    "job_name": "neb",
                    "calculation_path": "workspace/simulations/run_001_neb/attempt_1",
                    "group_id": "g1",
                    "time_limit": "01:00:00",
                    "calculation_type": "neb",
                }
            ],
        }
    )

    assert action.jobs[0].calculation_type == "neb"


def test_submit_jobs_action_accepts_irc_calculation_type() -> None:
    action = validate_atlas_action(
        {
            "action_type": "submit_jobs",
            "batch_id": "batch_1",
            "jobs": [
                {
                    "job_name": "irc_plus",
                    "calculation_path": "workspace/simulations/run_001_irc/attempt_1",
                    "group_id": "g1",
                    "time_limit": "01:00:00",
                    "calculation_type": "irc",
                }
            ],
        }
    )
    assert action.jobs[0].calculation_type == "irc"


def test_submit_jobs_action_accepts_saddle_calculation_type() -> None:
    action = validate_atlas_action(
        {
            "action_type": "submit_jobs",
            "batch_id": "batch_1",
            "jobs": [
                {
                    "job_name": "sella_refinement",
                    "calculation_path": "workspace/simulations/run_001_sella/attempt_1",
                    "group_id": "g1",
                    "time_limit": "01:00:00",
                    "calculation_type": "saddle",
                }
            ],
        }
    )
    assert action.jobs[0].calculation_type == "saddle"


def test_submit_jobs_action_rejects_unknown_calculation_type() -> None:
    with pytest.raises(Exception):
        validate_atlas_action(
            {
                "action_type": "submit_jobs",
                "batch_id": "batch_1",
                "jobs": [
                    {
                        "job_name": "unknown",
                        "calculation_path": "workspace/simulations/run_001_other/attempt_1",
                        "group_id": "g1",
                        "time_limit": "01:00:00",
                        "calculation_type": "quantum_magic",
                    }
                ],
            }
        )


def test_submit_jobs_rejects_absolute_paths() -> None:
    with pytest.raises(Exception):
        validate_atlas_action(
            {
                "action_type": "submit_jobs",
                "batch_id": "bad",
                "jobs": [
                    {
                        "job_name": "bad",
                        "calculation_path": "/tmp/workspace/simulations/run_001_neb/attempt_1",
                        "group_id": "g1",
                        "time_limit": "00:10:00",
                    }
                ],
            }
        )


def test_terminal_actions_validate() -> None:
    ts_path = "workspace/simulations/neb/c1/attempt_02/05/CONTCAR"
    final = validate_atlas_action(
        {
            "action_type": "final_success",
            "transition_state_geometry_path": ts_path,
            "barrier_estimate": "0.82 eV",
            "ts_step_description": "O-H bond breaking step",
            "validation_rationale": (
                "The saddle, VFA, and direct NEB connectivity evidence are consistent."
            ),
            "details": {
                "details_format": "atlas.final_success.v1",
                "reaction": {
                    "state_sequence": ["IS", "TS1", "FS"],
                    "primary_transition_state_id": "TS1",
                },
                "transition_states": [
                    {
                        "id": "TS1",
                        "from_state_id": "IS",
                        "to_state_id": "FS",
                        "geometry_path": ts_path,
                        "connectivity": {
                            "method": "converged_neb",
                            "status": "verified",
                        },
                    }
                ],
            },
        }
    )
    assert final.action_type == "final_success"
    assert final.details["details_format"] == "atlas.final_success.v1"


def test_final_success_does_not_enforce_recommended_details() -> None:
    final = validate_atlas_action(
        {
            "action_type": "final_success",
            "transition_state_geometry_path": (
                "workspace/simulations/dimer/attempt_1/CENTCAR"
            ),
            "barrier_estimate": "0.82 eV",
            "ts_step_description": "O-H bond breaking step",
            "validation_rationale": "Dimer, VFA, and IRC converged.",
        }
    )

    assert final.details == {}


def test_final_success_details_remain_extensible() -> None:
    final = validate_atlas_action(
        {
            "action_type": "final_success",
            "transition_state_geometry_path": (
                "workspace/simulations/dimer/attempt_1/CENTCAR"
            ),
            "barrier_estimate": "0.82 eV",
            "ts_step_description": "O-H bond breaking step",
            "validation_rationale": "Dimer, VFA, and IRC converged.",
            "details": {
                "details_format": "atlas.final_success.v1",
                "transition_states": [
                    {
                        "id": "TS1",
                        "method_specific": {"custom_overlap_metric": 0.97},
                    }
                ],
                "new_chemistry_specific_section": {"surface_site": "bridge"},
            },
        }
    )

    assert (
        final.details["transition_states"][0]["method_specific"][
            "custom_overlap_metric"
        ]
        == pytest.approx(0.97)
    )
    assert final.details["new_chemistry_specific_section"]["surface_site"] == "bridge"


def test_final_success_schema_has_no_typed_connectivity_payload() -> None:
    properties = FinalSuccessAction.model_json_schema()["properties"]

    assert "connectivity_evidence" not in properties
    assert "reaction_connectivity_rationale" not in properties


def test_atlas_action_output_is_concrete_sdk_model() -> None:
    output = AtlasActionOutput.model_validate(
        {
            "action": {
                "action_type": "fatal_error",
                "error_type": "test",
                "message": "schema works",
            }
        }
    )

    assert output.action.action_type == "fatal_error"
    assert validate_atlas_action(output).message == "schema works"
    schema = AtlasActionOutput.model_json_schema()
    assert schema["type"] == "object"
    assert "action" in schema["properties"]


def test_atlas_action_schema_describes_final_output_and_nonterminal_progress() -> None:
    schema = AtlasActionOutput.model_json_schema()

    assert "Final action envelope" in schema["description"]
    assert "Never use it to encode a tool request" in schema["description"]
    progress_description = " ".join(
        schema["$defs"]["ProgressUpdateAction"]["description"].split()
    )
    assert "safe nonterminal yield" in progress_description
    assert "new SDK invocation" in progress_description
    assert "prior conversation context" in progress_description
    assert "not ready to return a terminal action" in progress_description
    assert "not received an action" in progress_description
    wait_description = " ".join(
        schema["$defs"]["WaitForJobsAction"]["description"].split()
    )
    assert "pauses agent execution" in wait_description
    assert "lets the monitor wake you" in wait_description
    assert "Do not use `progress_update` to poll running jobs" in wait_description
    fatal_description = " ".join(
        schema["$defs"]["FatalErrorAction"]["description"].split()
    )
    assert "tool-shaped text message" in fatal_description
    assert "early or intermediate progress_update" in fatal_description
    assert "never grounds for fatal_error" in fatal_description
    assert (
        "Text that resembles a tool call is not a tool invocation" in fatal_description
    )


def test_atlas_action_output_accepts_flat_action_for_local_tests() -> None:
    output = AtlasActionOutput.model_validate(
        {
            "action_type": "fatal_error",
            "error_type": "test",
            "message": "schema works",
        }
    )

    assert output.action.action_type == "fatal_error"


def test_progress_update_action_valid() -> None:
    action = validate_atlas_action(
        {
            "action_type": "progress_update",
            "message": "Completed chemistry analysis, beginning GO input prep.",
        }
    )
    assert action.action_type == "progress_update"


def test_progress_update_action_with_paths() -> None:
    action = validate_atlas_action(
        {
            "action_type": "progress_update",
            "message": "Wrote GO inputs.",
            "context_paths": ["workspace/simulations/run_001_go_is/attempt_1/INCAR"],
        }
    )
    assert action.action_type == "progress_update"
    assert len(action.context_paths) == 1


def test_wait_for_jobs_action_valid() -> None:
    action = validate_atlas_action(
        {
            "action_type": "wait_for_jobs",
            "job_ids": ["atlas_job_000013"],
            "message": "Wait for the active NEB before selecting a saddle.",
        }
    )

    assert action.action_type == "wait_for_jobs"
    assert action.job_ids == ["atlas_job_000013"]
    assert action.resume_mode == "all_terminal"


def test_wait_for_jobs_action_rejects_duplicate_ids() -> None:
    with pytest.raises(Exception, match="job_ids must be unique"):
        validate_atlas_action(
            {
                "action_type": "wait_for_jobs",
                "job_ids": ["atlas_job_000013", "atlas_job_000013"],
                "message": "Wait for the active NEB.",
            }
        )
