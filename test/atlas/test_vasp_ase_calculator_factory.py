from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path


FACTORY = (
    Path(__file__).resolve().parents[2]
    / "skills/vasp-ase-references/references/calculator_factory.py"
)


def load_factory():
    spec = importlib.util.spec_from_file_location("vasp_ase_calculator_factory", FACTORY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_fairchem(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    monkeypatch.setattr("importlib.metadata.version", lambda name: "test")
    predictor = object()

    class Pretrained:
        @staticmethod
        def pretrained_checkpoint_path_from_name(model_name):
            return str(checkpoint)

        @staticmethod
        def get_predict_unit(model_name, *, device, **settings):
            return predictor

    class V2Calculator:
        def __init__(self, loaded_predictor, *, task_name):
            self.predictor = loaded_predictor
            self.task_name = task_name

    class V1Calculator:
        def __init__(self, *, checkpoint_path, cpu):
            self.checkpoint_path = checkpoint_path
            self.cpu = cpu

    core = types.ModuleType("fairchem.core")
    core.pretrained_mlip = Pretrained
    core.FAIRChemCalculator = V2Calculator
    core.OCPCalculator = V1Calculator
    package = types.ModuleType("fairchem")
    package.core = core
    monkeypatch.setitem(sys.modules, "fairchem", package)
    monkeypatch.setitem(sys.modules, "fairchem.core", core)
    return predictor, V1Calculator


def test_fairchem_v2_keeps_distinct_wrappers_around_one_predictor(
    tmp_path, monkeypatch
) -> None:
    predictor, _ = fake_fairchem(monkeypatch, tmp_path)
    monkeypatch.setenv("ATLAS_CALCULATOR_MODE", "mlip")
    monkeypatch.delenv("ATLAS_MLIP_RUNTIME", raising=False)
    factory = load_factory()

    resource = factory.load_mlip_resource()
    first = factory.make_calculator(tmp_path / "first", mlip_resource=resource)
    second = factory.make_calculator(tmp_path / "second", mlip_resource=resource)

    assert resource is predictor
    assert first is not second
    assert first.predictor is second.predictor is predictor
    assert first.task_name == second.task_name == "oc20"


def test_fairchem_v1_reuses_one_ocp_calculator(tmp_path, monkeypatch) -> None:
    _, v1_type = fake_fairchem(monkeypatch, tmp_path)
    monkeypatch.setenv("ATLAS_CALCULATOR_MODE", "mlip")
    monkeypatch.setenv("ATLAS_MLIP_RUNTIME", "fairchem_v1")
    monkeypatch.setenv("ATLAS_FAIRCHEM_V1_CHECKPOINT", "/checkpoint/eqv2.pt")
    factory = load_factory()

    resource = factory.load_mlip_resource()
    first = factory.make_calculator(tmp_path / "first", mlip_resource=resource)
    second = factory.make_calculator(tmp_path / "second", mlip_resource=resource)

    assert isinstance(resource, v1_type)
    assert resource.checkpoint_path == "/checkpoint/eqv2.pt"
    assert resource.cpu is False
    assert first is second is resource
