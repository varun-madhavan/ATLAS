from pathlib import Path
import runpy

import pytest


@pytest.mark.parametrize("script", [
    "skills/geometry-optimization/references/vasp/go_analysis.py",
    "skills/neb-output-analysis/references/vasp/neb_analysis.py",
    "skills/dimer/references/vasp/dimer_analysis.py",
])
def test_sigma_zero_format_and_completed_step_context(tmp_path, script):
    parse = runpy.run_path(str(Path(__file__).resolve().parents[2] / script))["get_final_energy"]
    outcar = tmp_path / "OUTCAR"
    outcar.write_text(
        " FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\n"
        " free energy TOTEN = -10.0\n"
        " energy without entropy= -9.8 energy ( sigma -> 0 ) = -9.7d+00\n"
        " Free energy of the ion-electron system\n"
        " energy without entropy= -20 energy(sigma->0) = -19\n"
    )
    assert parse(outcar) == -9.7
