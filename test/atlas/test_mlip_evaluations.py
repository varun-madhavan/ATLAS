import hashlib
import json
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes


def calculator_module(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    predictor = SimpleNamespace(calls=0)

    class FakeFairCalculator(Calculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self, predict_unit, task_name):
            super().__init__()
            self.predictor = predict_unit

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.predictor.calls += 1
            self.results = {"energy": 1.0, "forces": np.zeros((len(atoms), 3))}

    factory = Mock(return_value=predictor)
    fairchem = ModuleType("fairchem")
    core = ModuleType("fairchem.core")
    core.FAIRChemCalculator = FakeFairCalculator
    core.pretrained_mlip = SimpleNamespace(
        get_predict_unit=factory,
        pretrained_checkpoint_path_from_name=lambda model: str(checkpoint),
    )
    monkeypatch.setitem(sys.modules, "fairchem", fairchem)
    monkeypatch.setitem(sys.modules, "fairchem.core", core)
    monkeypatch.setenv("ATLAS_CALCULATOR_MODE", "mlip")
    monkeypatch.setenv("ATLAS_MLIP_RUNTIME", "fairchem_v2")
    monkeypatch.setattr("importlib.metadata.version", lambda name: "test")
    monkeypatch.chdir(tmp_path)
    path = Path(__file__).resolve().parents[2] / "skills/vasp-ase-references/references/calculator_factory.py"
    module = runpy.run_path(str(path))
    return module, factory, predictor


def test_shared_predictor_distinct_image_calculators_and_physical_call_ledger(tmp_path, monkeypatch):
    module, factory, predictor = calculator_module(tmp_path, monkeypatch)
    first, second = Atoms("H"), Atoms("H", positions=[[1, 0, 0]])
    resource = module["load_mlip_resource"](checkpoint_md5=hashlib.md5(b"checkpoint").hexdigest())
    first.calc = module["make_calculator"](tmp_path / "first", mlip_resource=resource)
    second.calc = module["make_calculator"](tmp_path / "second", mlip_resource=resource)
    assert first.calc is not second.calc
    assert first.calc.predictor is second.calc.predictor
    first.get_potential_energy()
    first.get_forces()  # served by ASE; does not perform a second prediction
    second.get_forces()
    assert predictor.calls == 2
    factory.assert_called_once()
    rows = [json.loads(line) for line in (tmp_path / "mlip_evaluations.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and all(row["completed"] for row in rows)


def test_wrong_checkpoint_is_rejected_before_loading_predictor(tmp_path, monkeypatch):
    module, factory, predictor = calculator_module(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="checksum mismatch"):
        module["load_mlip_resource"](checkpoint_md5="wrong-checksum")
    factory.assert_not_called()
