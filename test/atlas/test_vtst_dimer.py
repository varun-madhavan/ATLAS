from __future__ import annotations

from pathlib import Path

from atlas.calculation_backends.vasp.backend import VaspBackend
from atlas.calculation_backends.vasp.cache import fingerprint_vasp_input_dir


def write_poscar(path: Path) -> None:
    path.write_text(
        """C slab
1.0
1 0 0
0 1 0
0 0 1
C
2
Selective dynamics
Direct
0 0 0 T T T
0.5 0.5 0.5 F F F
""",
        encoding="utf-8",
    )


def write_vtst_inputs(job_dir: Path, *, mode_lines: str = "1 0 0\n0 0 0\n") -> None:
    job_dir.mkdir(parents=True, exist_ok=True)
    write_poscar(job_dir / "POSCAR")
    (job_dir / "MODECAR").write_text(mode_lines, encoding="utf-8")
    (job_dir / "INCAR").write_text(
        """IBRION = 3
POTIM = 0
IOPT = 2
ICHAIN = 2
DdR = 0.005
DRotMax = 4
DFNMin = 0.01
DFNMax = 1.0
""",
        encoding="utf-8",
    )
    (job_dir / "KPOINTS").write_text("KPOINTS\n", encoding="utf-8")
    (job_dir / "POTCAR").write_text("POTCAR\n", encoding="utf-8")


def test_modecar_changes_vasp_cache_key(tmp_path: Path) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    write_vtst_inputs(left)
    write_vtst_inputs(right, mode_lines="0 1 0\n0 0 0\n")

    assert fingerprint_vasp_input_dir(left) != fingerprint_vasp_input_dir(right)


def test_vtst_dimer_artifacts_are_retained() -> None:
    backend = object.__new__(VaspBackend)
    for name in ("MODECAR", "NEWMODECAR", "DIMCAR", "CENTCAR"):
        assert backend.should_retain_artifact(Path(name))
