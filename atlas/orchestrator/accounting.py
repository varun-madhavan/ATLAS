"""Rerunnable, read-only resource analysis; no scheduler or model requests."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml

from atlas.orchestrator.schema import AccountingSummary
from atlas.utils.jsonl import read_json, write_json
from atlas.utils.pricing import compute_cost_usd, load_cached_pricing
from atlas.utils.time import utc_now_iso


_FORCE_SUMMARY = re.compile(r"^\s*\d+\s+F\s*=")
_TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL"}


def _ledger(path: Path, *, mlip: bool) -> dict:
    completed = failed = malformed = 0
    seen = set()
    with path.open(errors="replace") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except ValueError:
                malformed += 1
                continue
            identity = (row.get("evaluation"), row.get("started_at"))
            if all(x is not None for x in identity):
                if identity in seen:
                    continue
                seen.add(identity)
            valid = row.get("completed", False) if mlip else row.get("forces_eV_A") is not None
            if valid:
                completed += int(row.get("configuration_count", 1)) if mlip else 1
            else:
                failed += 1
    return {
        "calls": completed, "incomplete_requests": failed,
        "complete": not (malformed or failed), "sources": [str(path)],
        "notes": ["Ledger supersedes native logs for this execution."]
        + (["Incomplete or invalid ledger requests; completed-call count is a lower bound."] if failed or malformed else []),
    }


def count_force_evaluations(
    job_dir: Path, backend: str | None, *, calculator_mode: str | None = None
) -> dict:
    mlip = backend == "vasp_ase" and (
        calculator_mode == "mlip" or (job_dir / "mlip_evaluations.jsonl").is_file()
    )
    ledger = job_dir / ("mlip_evaluations.jsonl" if mlip else "sella_evaluations.jsonl")
    if ledger.is_file():
        return _ledger(ledger, mlip=mlip)
    if backend != "vasp" and not (backend == "vasp_ase" and calculator_mode == "vasp"):
        return {"calls": None, "complete": False, "incomplete_requests": None,
                "sources": [], "notes": ["No supported evaluation ledger."]}

    incar = job_dir / "INCAR"
    images = None
    if incar.is_file():
        for line in incar.read_text(errors="replace").splitlines():
            match = re.search(r"(?:^|;)\s*IMAGES\s*=\s*(\d+)", line.split("!")[0].split("#")[0], re.I)
            if match:
                images = int(match[1])
    # Endpoint logs in native NEB directories are ordinarily copied references.
    folders = [job_dir / f"{i:02d}" for i in range(1, images + 1)] if images else [job_dir]
    calls = 0
    observed = False
    complete = True
    sources = []
    notes = []
    incomplete_requests = 0
    scf_warnings = []
    seen = set()
    for folder in folders:
        oszicar, outcar = folder / "OSZICAR", folder / "OUTCAR"
        source = oszicar if oszicar.is_file() else outcar
        if not source.is_file():
            complete = False
            notes.append(f"Missing full force log: {folder}")
            continue
        identity = source.resolve()
        if identity in seen:
            continue
        seen.add(identity)
        observed = True
        count = 0
        first_step = None
        electronic_since_force = False
        with source.open(errors="replace") as handle:
            for line in handle:
                if source.name == "OSZICAR":
                    if _FORCE_SUMMARY.match(line):
                        if first_step is None:
                            first_step = int(line.split()[0])
                        count += 1
                        electronic_since_force = False
                    elif re.match(r"\s*(DAV|RMM|CG|DMP)\s*:", line):
                        electronic_since_force = True
                elif "TOTAL-FORCE (eV/Angst)" in line:
                    count += 1
        if first_step is not None and first_step > 1:
            complete = False
            notes.append(f"Force log begins at step {first_step}; possible truncated history: {source}")
        if outcar.is_file():
            with outcar.open(errors="replace") as handle:
                for line in handle:
                    if "self-consistency was not achieved" in line.lower() or "ediff was not reached" in line.lower():
                        scf_warnings.append({"source": str(outcar), "warning": line.strip()})
        if electronic_since_force:
            incomplete_requests += 1
            complete = False
            notes.append(f"Electronic work after last force summary: {source}")
        if count == 0:
            complete = False
            notes.append(f"No completed force records: {source}")
        calls += count
        sources.append(str(source))
    if not incar.is_file():
        complete = False
        notes.append("INCAR missing; active-image and force-job identity cannot be fully checked.")
    if (job_dir / "run_calculation.py").exists():
        complete = False
        notes.append("Python driver without a ledger may have overwritten force logs.")
    return {"calls": calls if observed else None, "complete": complete,
            "incomplete_requests": incomplete_requests, "sources": sources,
            "scf_warnings": scf_warnings, "notes": notes}


def write_accounting_summary(run_dir: Path) -> Path:
    state = read_json(run_dir / "artifacts/runtime_state.json", {})
    config_path = run_dir / "config.yaml"
    config = yaml.safe_load(config_path.read_text()) if config_path.is_file() else {}
    scheduler_type = (config or {}).get("scheduler_type")
    jobs = []
    seen_executions = set()
    hardware_total = 0.0
    hardware_known = hardware_estimated = 0
    noncache_jobs = 0
    totals = {"dft": 0, "mlip": 0}
    observed = {"dft": False, "mlip": False}
    families_seen = set()
    complete = True
    paths = sorted((run_dir / "artifacts/job_records").glob("*.json"))
    for path in paths:
        record = read_json(path)
        backend = record.get("calculation_backend") or state.get("calculation_backend")
        details = record.get("details", {})
        calculator_mode = None
        if backend == "vasp_ase":
            calculator_mode = details.get("prepared", {}).get("calculator_mode") or (
                (config or {}).get("vasp_ase") or {}
            ).get("calculator_mode")
        family = (
            "mlip" if backend == "vasp_ase" and calculator_mode == "mlip"
            else "dft" if backend in {"vasp", "orca_ase", "gaussian"}
            or (backend == "vasp_ase" and calculator_mode == "vasp")
            else "other" if backend == "xtb" else "unknown"
        )
        families_seen.add(family)
        job_dir = Path(record.get("host_job_dir", "__missing__"))
        calculation_parts = Path(record.get("calculation_path", "")).parts
        if calculation_parts[:2] == ("workspace", "simulations"):
            local = run_dir / "simulation_directory" / Path(*calculation_parts[2:])
            if local.is_dir():
                job_dir = local
        execution = record.get("scheduler_job_id") or str(job_dir.resolve())
        if execution in seen_executions:
            jobs.append({"atlas_job_id": record.get("atlas_job_id"), "duplicate_execution": execution})
            continue
        seen_executions.add(execution)
        if record.get("cache_hit"):
            force = {"calls": 0, "complete": True, "incomplete_requests": 0,
                     "sources": [], "notes": ["Cache restore: no new physical evaluations."]}
        else:
            force = count_force_evaluations(job_dir, backend, calculator_mode=calculator_mode)
        terminal = record.get("state") in _TERMINAL
        if not terminal:
            force["complete"] = False
            force["notes"].append("External job not recorded terminal; rerun accounting after reconciliation.")
        elif record.get("state") != "COMPLETED" and not record.get("cache_hit"):
            force["complete"] = False
            force["notes"].append("Interrupted/failed execution may have an unrecorded final request.")
        complete &= force["complete"]
        if family in totals and force["calls"] is not None:
            totals[family] += force["calls"]
            observed[family] = True
        actual = 0.0 if record.get("cache_hit") else record.get("actual_cpu_hours")
        if not record.get("cache_hit"):
            noncache_jobs += 1
        if not record.get("cache_hit") and actual is not None:
            hardware_total += actual
            hardware_known += 1
            hardware_estimated += int(details.get("accounting_is_estimate", True))
        jobs.append({
            "atlas_job_id": record.get("atlas_job_id"), "backend": backend,
            "calculator_mode": calculator_mode,
            "calculation_type": record.get("calculation_type"),
            "state": record.get("state"), "cache_hit": record.get("cache_hit", False),
            "created_at": record.get("created_at"), "updated_at": record.get("updated_at"),
            "force_evaluations": force,
            "hardware_hours": actual,
            "hardware_source": "cache_restore" if record.get("cache_hit") else details.get("accounting_source", "legacy_unspecified"),
            "hardware_is_estimate": False if record.get("cache_hit") else details.get("accounting_is_estimate"),
        })
    usages = state.get("per_model_token_usage", {})
    pricing = load_cached_pricing(run_dir)
    token_models = {}
    for model, usage in usages.items():
        cost = compute_cost_usd(model, usage.get("input_tokens", 0), usage.get("output_tokens", 0),
                                usage.get("cached_tokens", 0), pricing)
        token_models[model] = {**usage, "estimated_cost_usd": cost}
    metric = "brev_gpu_occupancy_hours" if scheduler_type == "brev" else "cpu_allocation_hours" if scheduler_type == "slurm" else "legacy_hours_unspecified"
    status = state.get("status")
    summary = AccountingSummary(
        run_id=state.get("run_id", run_dir.name), created_at=utc_now_iso(),
        terminal_status=status if status in {"succeeded", "escalated", "fatal_error", "stopped"} else None,
        scheduler_type=scheduler_type,
        dft_gradient_calls=totals["dft"] if observed["dft"] else (None if families_seen & {"dft", "unknown"} else 0),
        mlip_calls=totals["mlip"] if observed["mlip"] else (None if families_seen & {"mlip", "unknown"} else 0),
        force_evidence_complete=complete,
        hardware={"metric": metric, "hours": hardware_total if hardware_known or noncache_jobs == 0 else None,
                  "jobs_with_hours": hardware_known, "jobs_with_estimated_hours": hardware_estimated,
                  "jobs_total": len(seen_executions),
                  "hours_complete": hardware_known == noncache_jobs and hardware_estimated == 0,
                  "cpu_hours": hardware_total if scheduler_type == "slurm" and (hardware_known or noncache_jobs == 0) else None},
        tokens={"per_model": token_models, "coverage": "recorded_aggregates_only" if usages else "unavailable",
                "cached_tokens_are_subset_of_input": True,
                "pricing_snapshot_present": (run_dir / "artifacts/pricing_snapshot.json").is_file(),
                "pricing_source": "saved_snapshot" if (run_dir / "artifacts/pricing_snapshot.json").is_file() else "builtin_fallback_when_available",
                "recorded_api_spend_usd": state.get("total_api_spend_usd")},
        jobs=jobs,
        notes=["Counts describe retained physical evaluation evidence; missing records are not zero.",
               "Distinct executions at the same geometry count separately. Native NEB endpoint copies are excluded.",
               "No hardware, token, or force enforcement is performed by this report."],
    )
    return write_json(run_dir / "artifacts/accounting_summary.json", summary.model_dump())


def accounting_after_terminal(run_dir: Path) -> None:
    try:
        write_accounting_summary(run_dir)
    except Exception as exc:
        # Accounting is deliberately outside the outcome's failure boundary.
        from atlas.orchestrator.state import append_run_event
        try:
            append_run_event(run_dir, "accounting_failed", error=str(exc))
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    print(write_accounting_summary(args.run_dir))


if __name__ == "__main__":
    main()
