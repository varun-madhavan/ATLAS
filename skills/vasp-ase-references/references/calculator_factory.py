"""Editable calculator factory for an attempt-local run_calculation.py."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def calculator_mode() -> str:
    mode = os.environ.get("ATLAS_CALCULATOR_MODE")
    if mode not in {"vasp", "mlip"}:
        raise RuntimeError("ATLAS_CALCULATOR_MODE must be 'vasp' or 'mlip'")
    return mode


def mlip_runtime() -> str:
    runtime = os.environ.get("ATLAS_MLIP_RUNTIME", "fairchem_v2")
    if runtime not in {"fairchem_v1", "fairchem_v2"}:
        raise RuntimeError(
            "ATLAS_MLIP_RUNTIME must be 'fairchem_v1' or 'fairchem_v2'"
        )
    return runtime


def load_mlip_resource(
    model_name: str = "uma-s-1p2p1", *, device: str = "cuda",
    checkpoint_md5: str | None = None, **predictor_settings: Any
):
    if mlip_runtime() == "fairchem_v1":
        from fairchem.core import OCPCalculator

        checkpoint = os.environ.get("ATLAS_FAIRCHEM_V1_CHECKPOINT")
        if not checkpoint:
            raise RuntimeError("ATLAS_FAIRCHEM_V1_CHECKPOINT is not set")
        return OCPCalculator(checkpoint_path=checkpoint, cpu=device == "cpu")

    from fairchem.core import pretrained_mlip

    started = time.monotonic()
    checkpoint = Path(pretrained_mlip.pretrained_checkpoint_path_from_name(model_name))
    digest = hashlib.md5()
    with checkpoint.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    checksum = digest.hexdigest()
    if checkpoint_md5 is not None and checksum != checkpoint_md5:
        raise ValueError("Configured MLIP checkpoint checksum mismatch")
    predictor_settings.setdefault("inference_settings", "default")
    predictor_settings.setdefault("seed", 41)
    predictor = pretrained_mlip.get_predict_unit(
        model_name, device=device, **predictor_settings
    )
    Path("mlip_model.json").write_text(json.dumps({
        "model": model_name, "device": device,
        "predictor_settings": predictor_settings,
        "fairchem_core_version": importlib.metadata.version("fairchem-core"),
        "checkpoint_path": str(checkpoint), "checkpoint_md5": checksum,
        "model_load_seconds": time.monotonic() - started,
    }, indent=2, default=str) + "\n")
    return predictor


def make_calculator(
    directory: str | Path,
    *,
    vasp_settings: dict[str, Any] | None = None,
    mlip_resource=None,
    model_name: str = "uma-s-1p2p1",
    device: str = "cuda",
    task_name: str = "oc20",
):
    """Return the configured calculator family with agent-owned settings.

    Pass one shared ``mlip_resource`` to several calls for an MLIP NEB.
    FairChem v2 returns a distinct ASE wrapper around that predictor. FairChem
    v1 returns its shared ``OCPCalculator`` object, so construct NEB with
    ``allow_shared_calculator=True`` in that runtime only.
    """
    mode = calculator_mode()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if mode == "vasp":
        from ase.calculators.vasp import Vasp

        return Vasp(directory=str(directory), **(vasp_settings or {}))

    if mlip_resource is None:
        mlip_resource = load_mlip_resource(model_name, device=device)
    if mlip_runtime() == "fairchem_v1":
        return mlip_resource

    from fairchem.core import FAIRChemCalculator

    class LoggedCalculator(FAIRChemCalculator):
        def calculate(self, *args, **kwargs):
            started_at = datetime.now(timezone.utc).isoformat()
            started = time.monotonic()
            completed = False
            error_type = None
            try:
                super().calculate(*args, **kwargs)
                completed = self.results.get("forces") is not None
            except Exception as exc:
                error_type = type(exc).__name__
                raise
            finally:
                row = {
                    "started_at": started_at,
                    "ended_at": datetime.now(timezone.utc).isoformat(),
                    "duration_seconds": time.monotonic() - started,
                    "task_name": task_name, "configuration_count": 1,
                    "completed": completed, "error_type": error_type,
                }
                with Path("mlip_evaluations.jsonl").open("a") as handle:
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()

    return LoggedCalculator(mlip_resource, task_name=task_name)
