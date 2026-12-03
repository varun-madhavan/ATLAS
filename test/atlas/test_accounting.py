import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from atlas.agent_wrapper import AtlasAgentWrapperResult
from atlas.orchestrator.accounting import count_force_evaluations, write_accounting_summary
from atlas.orchestrator.monitor import stop_monitor
from atlas.orchestrator.runner import _accumulate_api_spend
from atlas.orchestrator.schema import JobRecord, ModelUsage
from atlas.orchestrator.state import (
    initialize_run_layout, read_runtime_state, write_job_record, write_runtime_state,
    write_terminal_report,
)
from atlas.utils.jsonl import read_json


def test_unknown_model_price_survives_restart_and_terminal_reporting(tmp_path):
    initialize_run_layout(tmp_path, "r1")
    artifacts = tmp_path / "artifacts"
    pricing = {"priced": {"input_cost_per_token": 0.01}}
    (artifacts / "pricing_snapshot.json").write_text(json.dumps(pricing))
    invocation = AtlasAgentWrapperResult(status="SUCCESS", input_tokens=10)
    for model in ("unpriced", "priced"):
        _accumulate_api_spend(run_dir=tmp_path, model=model, invoke_result=invocation, pricing=pricing)
        assert read_json(artifacts / "runtime_state.json")["total_api_spend_usd"] is None
        assert read_runtime_state(tmp_path).total_api_spend_usd is None

    events = [json.loads(line) for line in (artifacts / "run_events.jsonl").read_text().splitlines()]
    assert [e["cost_usd"] for e in events if e["event_type"] == "api_usage"] == [None, 0.1]
    report = read_json(write_terminal_report(tmp_path, "r1", "succeeded", {}))
    assert report["total_input_tokens"] == 20
    assert report["total_api_spend_usd"] is None
    tokens = read_json(artifacts / "accounting_summary.json")["tokens"]
    assert tokens["recorded_api_spend_usd"] is None
    assert tokens["per_model"]["unpriced"]["estimated_cost_usd"] is None
    assert tokens["per_model"]["priced"]["estimated_cost_usd"] == 0.1


def test_terminal_report_keeps_saved_spend_without_token_breakdown(tmp_path):
    state = initialize_run_layout(tmp_path, "r1")
    state.total_api_spend_usd = 1.25
    write_runtime_state(tmp_path, state)
    report = read_json(write_terminal_report(tmp_path, "r1", "succeeded", {}))
    assert report["total_api_spend_usd"] == 1.25
    assert read_runtime_state(tmp_path).total_api_spend_usd == 1.25


def native_log(folder, count, trailing_scf=False):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "OSZICAR").write_text(
        " DAV: 1 0\n" + "  1 F= -3 E0= -2\n" * count
        + (" DAV: 1 0\n" if trailing_scf else "")
    )


def test_native_image_counts_exclude_endpoint_copies_and_are_not_iterations(tmp_path):
    (tmp_path / "INCAR").write_text("IMAGES=2; IBRION=3\n")
    for i, count in enumerate([900, 5, 7, 900]):
        native_log(tmp_path / f"{i:02d}", count)
    result = count_force_evaluations(tmp_path, "vasp")
    assert result["calls"] == 12
    assert result["complete"]
    assert len(result["sources"]) == 2
    (tmp_path / "INCAR").write_text("ICHAIN=2; IBRION=3\n")
    native_log(tmp_path, 545)
    (tmp_path / "DIMCAR").write_text("56 translation steps\n")
    assert count_force_evaluations(tmp_path, "vasp")["calls"] == 545


@pytest.mark.parametrize("method,count", [("frequency", 121), ("irc", 587)])
def test_native_internal_evaluations_and_partial_scf(tmp_path, method, count):
    (tmp_path / "INCAR").write_text("IBRION=5\n" if method == "frequency" else "IBRION=40\n")
    native_log(tmp_path, count, trailing_scf=True)
    result = count_force_evaluations(tmp_path, "vasp")
    assert result["calls"] == count
    assert result["incomplete_requests"] == 1
    assert not result["complete"]


def test_ledger_supersedes_native_logs_and_keeps_failed_requests(tmp_path):
    native_log(tmp_path, 200)
    rows = [{"evaluation": 1, "started_at": "a", "forces_eV_A": [[0, 0, 0]]},
            {"evaluation": 2, "started_at": "b", "forces_eV_A": None, "outcome": "failure"}]
    (tmp_path / "sella_evaluations.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    result = count_force_evaluations(tmp_path, "vasp")
    assert result["calls"] == 1
    assert result["incomplete_requests"] == 1
    assert not result["complete"]
    assert len(result["sources"]) == 1


def make_run(tmp_path, backend="vasp", cache=False):
    state = initialize_run_layout(tmp_path, "test", backend)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"scheduler_type": "brev", "vasp_ase": {"calculator_mode": "mlip"}}))
    job_dir = tmp_path / "simulation_directory/run_001/attempt_1"
    job_dir.mkdir(parents=True)
    (job_dir / "INCAR").write_text("IBRION=2\n")
    native_log(job_dir, 3)
    record = JobRecord(atlas_job_id="a", batch_id="b", job_name="job", group_id="r",
                       calculation_path="workspace/simulations/run_001/attempt_1",
                       host_job_dir=str(job_dir), calculation_backend=backend,
                       nodes=1, ntasks_per_node=1, time_limit="01:00:00",
                       projected_cpu_hours=1, actual_cpu_hours=0.25,
                       state="COMPLETED", scheduler_job_id="external-a", cache_hit=cache,
                       created_at="a", updated_at="b",
                       details={"accounting_source": "scheduler", "accounting_is_estimate": False})
    write_job_record(tmp_path, record)
    state.per_model_token_usage = {"test-model": ModelUsage(input_tokens=100, output_tokens=20, cached_tokens=40)}
    write_runtime_state(tmp_path, state)
    (tmp_path / "artifacts/pricing_snapshot.json").write_text(json.dumps({"test-model": {
        "input_cost_per_token": 1, "output_cost_per_token": 2, "cache_read_input_token_cost": 0.1}}))
    return record, job_dir


def test_rerunnable_summary_hardware_units_tokens_and_distinct_executions(tmp_path):
    record, job_dir = make_run(tmp_path)
    first = read_json(write_accounting_summary(tmp_path))
    assert first["dft_gradient_calls"] == 3
    assert first["mlip_calls"] == 0
    assert first["hardware"]["hours"] == 0.25
    assert first["hardware"]["cpu_hours"] is None
    assert first["tokens"]["per_model"]["test-model"]["estimated_cost_usd"] == 104
    assert read_json(write_accounting_summary(tmp_path))["dft_gradient_calls"] == 3
    # Two durable aliases of the same execution do not add work.
    write_job_record(tmp_path, record.model_copy(update={"atlas_job_id": "alias"}))
    assert read_json(write_accounting_summary(tmp_path))["dft_gradient_calls"] == 3
    # A new execution at identical geometry counts again.
    write_job_record(tmp_path, record.model_copy(update={"atlas_job_id": "new", "scheduler_job_id": "external-b"}))
    assert read_json(write_accounting_summary(tmp_path))["dft_gradient_calls"] == 6


def test_cache_restore_and_missing_evidence_are_distinct(tmp_path):
    record, job_dir = make_run(tmp_path, cache=True)
    cached = read_json(write_accounting_summary(tmp_path))
    assert cached["dft_gradient_calls"] == 0
    assert cached["hardware"]["hours"] == 0
    assert cached["hardware"]["hours_complete"]
    assert cached["jobs"][0]["hardware_hours"] == 0
    write_job_record(tmp_path, record.model_copy(update={"cache_hit": False}))
    (job_dir / "OSZICAR").unlink()
    result = read_json(write_accounting_summary(tmp_path))
    assert result["dft_gradient_calls"] is None
    assert not result["force_evidence_complete"]


def test_mlip_calls_remain_separate_and_unfinished_work_is_partial(tmp_path):
    record, job_dir = make_run(tmp_path, backend="vasp_ase")
    (job_dir / "mlip_evaluations.jsonl").write_text(
        '{"completed": true, "configuration_count": 1}\n' * 4
    )
    write_job_record(tmp_path, record.model_copy(update={"state": "RUNNING"}))
    result = read_json(write_accounting_summary(tmp_path))
    assert result["dft_gradient_calls"] == 0
    assert result["mlip_calls"] == 4
    assert not result["force_evidence_complete"]


def test_truncated_native_log_and_scf_warnings_remain_visible(tmp_path):
    (tmp_path / "INCAR").write_text("IBRION=2\n")
    (tmp_path / "OSZICAR").write_text(" 17 F= -5 E0= -4\n")
    (tmp_path / "OUTCAR").write_text("The electronic self-consistency was not achieved\n")
    result = count_force_evaluations(tmp_path, "vasp")
    assert result["calls"] == 1
    assert not result["complete"]
    assert result["scf_warnings"]


@pytest.mark.parametrize("status", ["succeeded", "escalated", "fatal_error", "stopped"])
def test_accounting_runs_after_each_terminal_status(tmp_path, status):
    initialize_run_layout(tmp_path, "test", "vasp")
    if status == "stopped":
        stop_monitor(tmp_path, scheduler=MagicMock())
    else:
        write_terminal_report(tmp_path, "test", status, {})
    assert read_runtime_state(tmp_path).status == status
    assert read_json(tmp_path / "artifacts/accounting_summary.json")["terminal_status"] == status


def test_accounting_failure_preserves_terminal_outcome(tmp_path, monkeypatch):
    initialize_run_layout(tmp_path, "test", "vasp")
    def fail(*args):
        raise RuntimeError("missing evidence")
    monkeypatch.setattr("atlas.orchestrator.accounting.write_accounting_summary", fail)
    write_terminal_report(tmp_path, "test", "succeeded", {})
    assert read_runtime_state(tmp_path).status == "succeeded"
    assert "accounting_failed" in (tmp_path / "artifacts/run_events.jsonl").read_text()


def test_ase_job_uses_recorded_calculator_mode_for_dft_accounting(tmp_path):
    record, job_dir = make_run(tmp_path, backend="vasp_ase")
    record.details["prepared"] = {"calculator_mode": "vasp"}
    write_job_record(tmp_path, record)
    result = read_json(write_accounting_summary(tmp_path))
    assert result["dft_gradient_calls"] == 3
    assert result["mlip_calls"] == 0
    assert result["jobs"][0]["calculator_mode"] == "vasp"
