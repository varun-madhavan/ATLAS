"""Phase 0: VASP GPU resource sizing on the Brev backend.

On Brev the GPU VASP path is one MPI rank per GPU with NCORE=1, so ntasks equals
the NEB image count (or 1 for non-NEB jobs) with no core-divisibility logic --
unlike the CPU-SLURM path, which packs cores per node.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from atlas.calculation_backends.vasp.backend import VaspBackend
from atlas.calculation_backends.vasp.inputs import (
    compute_parallel_params,
    patch_incar_ncore,
    patch_incar_tag,
)
from atlas.config import AtlasConfig


def make_config(scheduler_type: str, tmp_path: Path, *, max_ntasks: int = 128) -> AtlasConfig:
    payload: dict = {
        "run_id": "t",
        "inputs_dir": tmp_path / "inputs",
        "shared_cache_dir": tmp_path / "cache",
        "calculation_backend": "vasp",
        "vasp": {"pseudopotential_library": tmp_path / "pseudos"},
        "budget": {"total_cpu_hours": 100},
        "resource_caps": {"ntasks_per_node": max_ntasks},
        "scheduler_type": scheduler_type,
    }
    if scheduler_type == "slurm":
        payload["slurm"] = {"account": "acct"}
    else:
        payload["brev"] = {}
    return AtlasConfig.model_validate(payload)


def write_incar(tmp_path: Path, images: int | None = None) -> Path:
    lines = ["SYSTEM = t"]
    if images is not None:
        lines.append(f"IMAGES = {images}")
    incar = tmp_path / "INCAR"
    incar.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return incar


def test_brev_neb_sizes_one_rank_per_image(tmp_path: Path) -> None:
    config = make_config("brev", tmp_path)
    incar = write_incar(tmp_path, images=6)
    assert compute_parallel_params(incar, config, ncore_target=8) == (6, 1)


def test_brev_non_neb_uses_single_rank(tmp_path: Path) -> None:
    config = make_config("brev", tmp_path)
    incar = write_incar(tmp_path, images=None)
    assert compute_parallel_params(incar, config, ncore_target=8) == (1, 1)


def test_brev_allows_more_than_eight_images(tmp_path: Path) -> None:
    """>8 images is native on Brev (arbiter depth-stacks); SLURM would reject it."""
    config = make_config("brev", tmp_path, max_ntasks=8)
    incar = write_incar(tmp_path, images=12)
    assert compute_parallel_params(incar, config, ncore_target=8) == (12, 1)


def test_slurm_rejects_images_that_dont_divide_cap(tmp_path: Path) -> None:
    config = make_config("slurm", tmp_path, max_ntasks=8)
    incar = write_incar(tmp_path, images=12)
    with pytest.raises(ValueError, match="Cannot distribute"):
        compute_parallel_params(incar, config, ncore_target=8)


def test_slurm_sizing_unchanged_for_neb(tmp_path: Path) -> None:
    config = make_config("slurm", tmp_path)
    incar = write_incar(tmp_path, images=6)
    ntasks, ncore = compute_parallel_params(incar, config, ncore_target=8)
    assert ntasks == 126  # largest <=128 divisible by 6
    assert ncore >= 1


def test_brev_rejects_nonpositive_images(tmp_path: Path) -> None:
    config = make_config("brev", tmp_path)
    incar = write_incar(tmp_path, images=0)
    with pytest.raises(ValueError, match="must be > 0"):
        compute_parallel_params(incar, config, ncore_target=8)


def _incar_tags(incar_path: Path) -> dict[str, str]:
    tags = {}
    for line in incar_path.read_text(encoding="utf-8").splitlines():
        stripped = line.split("#")[0].strip()
        if "=" in stripped:
            key, _, val = stripped.partition("=")
            tags[key.strip().upper()] = val.strip()
    return tags


def test_patch_incar_tag_appends_when_missing(tmp_path: Path) -> None:
    incar = write_incar(tmp_path)
    patch_incar_tag(incar, "LUSENCCL", ".FALSE.")
    assert _incar_tags(incar)["LUSENCCL"] == ".FALSE."
    assert incar.read_text(encoding="utf-8").splitlines()[0] == "SYSTEM = t"


def test_patch_incar_tag_overwrites_existing_preserving_other_lines(
    tmp_path: Path,
) -> None:
    incar = tmp_path / "INCAR"
    incar.write_text(
        "SYSTEM = t\n  lusenccl = .TRUE.  # keep me off\nISMEAR = 0\n",
        encoding="utf-8",
    )
    patch_incar_tag(incar, "LUSENCCL", ".FALSE.")
    text = incar.read_text(encoding="utf-8")
    assert text.count("LUSENCCL") == 1  # matched case-insensitively, replaced
    assert "lusenccl" not in text
    tags = _incar_tags(incar)
    assert tags["LUSENCCL"] == ".FALSE."
    assert tags["ISMEAR"] == "0"  # unrelated line preserved


def test_patch_incar_tag_is_idempotent(tmp_path: Path) -> None:
    incar = write_incar(tmp_path)
    patch_incar_tag(incar, "LUSENCCL", ".FALSE.")
    patch_incar_tag(incar, "LUSENCCL", ".FALSE.")
    assert incar.read_text(encoding="utf-8").count("LUSENCCL") == 1


def test_patch_incar_ncore_still_works_through_generic(tmp_path: Path) -> None:
    incar = tmp_path / "INCAR"
    incar.write_text("SYSTEM = t\nNCORE = 8\n", encoding="utf-8")
    patch_incar_ncore(incar, 1)
    assert _incar_tags(incar)["NCORE"] == "1"


def test_finalize_injects_lusenccl_on_brev(tmp_path: Path) -> None:
    config = make_config("brev", tmp_path)
    incar = write_incar(tmp_path, images=6)
    prepared = SimpleNamespace(details={"ncore": 1})
    VaspBackend(config.vasp).finalize_for_submission(
        prepared=prepared, job_dir=tmp_path, config=config
    )
    tags = _incar_tags(incar)
    assert tags["LUSENCCL"] == ".FALSE."
    assert tags["NCORE"] == "1"


def test_finalize_does_not_inject_lusenccl_on_slurm(tmp_path: Path) -> None:
    config = make_config("slurm", tmp_path)
    incar = write_incar(tmp_path, images=6)
    prepared = SimpleNamespace(details={"ncore": 1})
    VaspBackend(config.vasp).finalize_for_submission(
        prepared=prepared, job_dir=tmp_path, config=config
    )
    assert "LUSENCCL" not in _incar_tags(incar)


def test_finalize_injects_nsim_on_brev(tmp_path: Path) -> None:
    config = make_config("brev", tmp_path)
    incar = write_incar(tmp_path, images=6)
    prepared = SimpleNamespace(details={"ncore": 1})
    VaspBackend(config.vasp).finalize_for_submission(
        prepared=prepared, job_dir=tmp_path, config=config
    )
    assert _incar_tags(incar)["NSIM"] == "8"


def test_finalize_does_not_inject_nsim_on_slurm(tmp_path: Path) -> None:
    config = make_config("slurm", tmp_path)
    incar = write_incar(tmp_path, images=6)
    prepared = SimpleNamespace(details={"ncore": 1})
    VaspBackend(config.vasp).finalize_for_submission(
        prepared=prepared, job_dir=tmp_path, config=config
    )
    assert "NSIM" not in _incar_tags(incar)
