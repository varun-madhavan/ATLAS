from __future__ import annotations

from pathlib import Path

from atlas.config import AtlasConfig


REQUIRED_VASP_FILES = ("INCAR", "KPOINTS", "POTCAR")


def validate_vasp_input_presence(job_dir: Path) -> None:
    missing = []
    for name in REQUIRED_VASP_FILES:
        path = job_dir / name
        if not path.exists() or path.stat().st_size == 0:
            missing.append(name)
    poscars = [
        path
        for path in job_dir.rglob("POSCAR")
        if path.is_file() and path.stat().st_size > 0
    ]
    if not poscars:
        missing.append("POSCAR")
    if missing:
        raise ValueError(
            "Missing or empty required VASP input files: "
            + ", ".join(sorted(set(missing)))
        )


def _find_best_ncore(available_cores: int, target: int = 8) -> int:
    for i in range(target, 0, -1):
        if available_cores % i == 0:
            return i
    return 1


def parse_incar_images(incar_path: Path) -> int | None:
    for line in incar_path.read_text(encoding="utf-8").splitlines():
        stripped = line.split("#")[0].strip()
        if "=" in stripped:
            key, _, val = stripped.partition("=")
            if key.strip().upper() == "IMAGES":
                try:
                    return int(val.strip())
                except ValueError:
                    raise ValueError(
                        f"IMAGES tag in {incar_path} has non-integer value: {val.strip()!r}"
                    )
    return None


def compute_parallel_params(
    incar_path: Path, config: AtlasConfig, *, ncore_target: int
) -> tuple[int, int]:
    """Return (ntasks_per_node, ncore) derived from INCAR and hardware config."""
    num_images = parse_incar_images(incar_path)
    if num_images is not None and num_images <= 0:
        raise ValueError(f"IMAGES tag in INCAR must be > 0, got {num_images}")

    if config.scheduler_type == "brev":
        # GPU VASP on the Brev backend: one MPI rank per GPU with NCORE=1. Tasks
        # equal the NEB image count (one rank per image) or 1 for non-NEB jobs.
        # No core-divisibility logic -- the arbiter maps ranks to GPUs (>8 images
        # via depth stacking), so image counts are never capped here.
        return (num_images or 1), 1

    max_ntasks = config.resource_caps.ntasks_per_node

    if num_images is not None:
        ntasks_per_node = next(
            (n for n in range(max_ntasks, 0, -1) if n % num_images == 0),
            None,
        )
        if ntasks_per_node is None:
            raise ValueError(
                f"Cannot distribute {max_ntasks} cores evenly across {num_images} NEB images"
            )
        cores_per_image = ntasks_per_node // num_images
        ncore = _find_best_ncore(cores_per_image, target=ncore_target)
    else:
        ntasks_per_node = max_ntasks
        ncore = _find_best_ncore(ntasks_per_node, target=ncore_target)

    return ntasks_per_node, ncore


def patch_incar_tag(incar_path: Path, key: str, value: str) -> None:
    """Write or replace a single INCAR tag, preserving all other lines."""
    lines = incar_path.read_text(encoding="utf-8").splitlines()
    new_lines = []
    found = False
    for line in lines:
        line_key = line.split("#")[0].strip().partition("=")[0].strip().upper()
        if line_key == key.upper():
            new_lines.append(f"{key} = {value}")
            found = True
        else:
            new_lines.append(line)
    if not found:
        new_lines.append(f"{key} = {value}")
    incar_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def patch_incar_ncore(incar_path: Path, ncore: int) -> None:
    """Write or replace the NCORE tag in an existing INCAR file."""
    patch_incar_tag(incar_path, "NCORE", str(ncore))
