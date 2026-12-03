from __future__ import annotations

import ast
import tomllib
from pathlib import Path, PurePosixPath

from atlas.calculation_backends.base import (
    CalculationBackend,
    CalculationBackendValidationError,
)
from atlas.calculation_backends.types import (
    BackendSandboxContext,
    LaunchMode,
    LaunchSpec,
    PreparedCalculation,
    ResourceRequest,
)
from atlas.calculation_backends.vasp.cache import fingerprint_vasp_input_dir
from atlas.calculation_backends.vasp.inputs import (
    compute_parallel_params,
    parse_incar_images,
    patch_incar_ncore,
    patch_incar_tag,
    validate_vasp_input_presence,
)
from atlas.config import AtlasConfig, VaspConfig
from atlas.core.schema import AtlasJobSpec
from atlas.orchestrator.cache import restore_cache_hit, store_successful_job
from atlas.orchestrator.schema import JobRecord


SYNC_INCLUDE_NAMES = {
    "POSCAR",
    "CONTCAR",
    "INCAR",
    "KPOINTS",
    "OSZICAR",
    "OUTCAR",
    "MODECAR",
    "NEWMODECAR",
    "DIMCAR",
    "CENTCAR",
    "vasprun.xml",
    "XDATCAR",
    "stdout",
    "stderr",
}
SYNC_EXCLUDE_NAMES = {"POTCAR", "WAVECAR", "CHGCAR", "LOCPOT"}
CACHE_IGNORE_NAMES = {"POTCAR", "WAVECAR", "CHGCAR", "LOCPOT", "atlas_submit_env.sh"}


class VaspBackend(CalculationBackend):
    name = "vasp"

    def __init__(self, config: VaspConfig) -> None:
        self.config = config

    def sandbox_context(
        self, config: AtlasConfig, run_dir: Path
    ) -> BackendSandboxContext:
        return BackendSandboxContext(
            read_only_path_grants=[self.config.pseudopotential_library],
            environment_values={
                "ATLAS_PSEUDOPOTENTIAL_LIBRARY": str(
                    self.config.pseudopotential_library
                )
            },
        )

    def prepare_for_submission(
        self, job: AtlasJobSpec, job_dir: Path, config: AtlasConfig
    ) -> PreparedCalculation:
        entrypoint = job_dir / self.config.python_entrypoint
        if entrypoint.exists() or entrypoint.is_symlink():
            return self._prepare_python_entrypoint(job, job_dir, config)
        try:
            validate_vasp_input_presence(job_dir)
            ntasks_per_node, ncore = compute_parallel_params(
                job_dir / "INCAR",
                config,
                ncore_target=self.config.ncore_target,
            )
            images = parse_incar_images(job_dir / "INCAR")
        except ValueError as exc:
            raise CalculationBackendValidationError(
                f"The vasp calculation backend could not prepare "
                f"{job.calculation_path} because {exc}"
            ) from exc

        cache_key = None
        if self.config.cache_enabled:
            cache_key = f"{self.name}:{fingerprint_vasp_input_dir(job_dir)}"

        return PreparedCalculation(
            backend_name=self.name,
            resources=ResourceRequest(
                ntasks_per_node=ntasks_per_node,
                time_limit=job.time_limit,
            ),
            launch=LaunchSpec(
                command=(
                    None
                    if config.scheduler_type == "brev"
                    else [self.config.executable]
                ),
                mode=LaunchMode.MPI,
            ),
            cache_key=cache_key,
            details={
                "ncore": ncore,
                **({"images": images} if images is not None else {}),
            },
        )

    def _prepare_python_entrypoint(
        self, job: AtlasJobSpec, job_dir: Path, config: AtlasConfig
    ) -> PreparedCalculation:
        try:
            if not self.config.python_entrypoint_enabled:
                raise ValueError(
                    "VASP Python entrypoints are disabled by "
                    "vasp.python_entrypoint_enabled"
                )
            if config.scheduler_type != "brev":
                raise ValueError("VASP Python entrypoints currently require Brev")
            _validate_python_entrypoint(
                job_dir, self.config.python_entrypoint
            )
            vasp_command = _load_brev_vasp_command(config)
        except (OSError, ValueError, tomllib.TOMLDecodeError) as exc:
            raise CalculationBackendValidationError(
                f"The vasp calculation backend could not prepare "
                f"{job.calculation_path} because {exc}"
            ) from exc

        return PreparedCalculation(
            backend_name=self.name,
            resources=ResourceRequest(ntasks_per_node=1, time_limit=job.time_limit),
            launch=LaunchSpec(
                command=[
                    self.config.python_executable,
                    self.config.python_entrypoint,
                ],
                mode=LaunchMode.MPI,
                environment={"ATLAS_VASP_COMMAND": vasp_command},
            ),
            cache_key=None,
            details={
                "execution_mode": "python_entrypoint",
                "driver_filename": self.config.python_entrypoint,
            },
        )

    def try_restore_cache(
        self,
        *,
        prepared: PreparedCalculation,
        job_dir: Path,
        record: JobRecord,
        run_dir: Path,
        config: AtlasConfig,
    ) -> bool:
        if not self.config.cache_enabled or prepared.cache_key is None:
            return False
        return restore_cache_hit(
            shared_cache_dir=config.shared_cache_dir,
            job_dir=job_dir,
            record=record,
            run_dir=run_dir,
            cache_key=prepared.cache_key,
            calculation_backend=self.name,
        )

    def finalize_for_submission(
        self,
        *,
        prepared: PreparedCalculation,
        job_dir: Path,
        config: AtlasConfig,
    ) -> None:
        if prepared.details.get("execution_mode") == "python_entrypoint":
            return
        ncore = prepared.details.get("ncore")
        if isinstance(ncore, int):
            patch_incar_ncore(job_dir / "INCAR", ncore)
        if config.scheduler_type == "brev":
            # NCCL is unsupported with MIG. Brev jobs must use the MPI path even
            # when ranks span slices on several physical GPUs.
            patch_incar_tag(job_dir / "INCAR", "LUSENCCL", ".FALSE.")
            # VASP's default NSIM=4 under-feeds a 1g.10gb slice. 8 is the flat
            # value that stays memory-safe for every observed OC20 job class:
            # the heaviest measures 8306 MiB at NSIM=4 and the workspaces grow
            # by <=100 MiB per NSIM unit, leaving headroom below the 9984 MiB
            # slice wall (an OOM there kills the whole 8-image NEB).
            patch_incar_tag(job_dir / "INCAR", "NSIM", "8")

    def store_successful_job(
        self,
        *,
        job_dir: Path,
        record: JobRecord,
        run_dir: Path,
        config: AtlasConfig,
    ) -> None:
        if not self.config.cache_enabled:
            return
        store_successful_job(
            shared_cache_dir=config.shared_cache_dir,
            job_dir=job_dir,
            record=record,
            run_dir=run_dir,
            ignore_names=CACHE_IGNORE_NAMES,
            calculation_backend=self.name,
        )

    def should_retain_artifact(self, relative_path: PurePosixPath) -> bool:
        name = relative_path.name
        if name in SYNC_EXCLUDE_NAMES:
            return False
        if name in SYNC_INCLUDE_NAMES:
            return True
        if relative_path.suffix.lower() in {
            ".png",
            ".jpg",
            ".jpeg",
            ".gif",
            ".json",
            ".jsonl",
            ".csv",
            ".log",
            ".traj",
            ".txt",
            ".xyz",
            ".vasp",
        }:
            return True
        if name.startswith("slurm-") and relative_path.suffix == ".out":
            return True
        return False

    def fallback_actual_cpu_hours(
        self, *, record: JobRecord, job_dir: Path
    ) -> float | None:
        details = getattr(record, "details", {})
        prepared = details.get("prepared", {}) if isinstance(details, dict) else {}
        if prepared.get("execution_mode") == "python_entrypoint":
            return None
        outcar = _find_job_outcar(job_dir)
        if outcar is None:
            return None
        elapsed = _parse_outcar_elapsed_seconds(outcar)
        if elapsed is None:
            return None
        return (
            elapsed
            / 3600.0
            * record.nodes
            * record.ntasks_per_node
            * (getattr(record, "cpus_per_task", None) or 1)
        )


def _load_brev_vasp_command(config: AtlasConfig) -> str:
    if config.brev is None or not config.brev.arbiter_config:
        raise ValueError(
            "VASP Python entrypoints require an explicit brev.arbiter_config so "
            "the child VASP executable identity is unambiguous"
        )
    configured_path = Path(config.brev.arbiter_config).expanduser()
    if configured_path.is_symlink():
        raise ValueError(
            f"brev.arbiter_config must not be a symlink: {configured_path}"
        )
    path = configured_path.resolve()
    if not path.is_file():
        raise ValueError(f"brev.arbiter_config is not a readable regular file: {path}")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"brev.arbiter_config is not readable: {path}") from exc
    payload = tomllib.loads(raw.decode("utf-8"))
    vasp_bin = payload.get("vasp_bin")
    if not isinstance(vasp_bin, str) or not vasp_bin.strip():
        raise ValueError("brev.arbiter_config must contain a nonempty string vasp_bin")
    vasp_path = PurePosixPath(vasp_bin)
    if not vasp_path.is_absolute() or ".." in vasp_path.parts:
        raise ValueError("brev.arbiter_config vasp_bin must be an absolute container path")
    return vasp_bin


def _validate_python_entrypoint(job_dir: Path, filename: str) -> None:
    path = job_dir / filename
    if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
        raise ValueError(
            f"Python entrypoint {filename!r} must be a nonempty regular file"
        )
    try:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError) as exc:
        raise ValueError(f"Python entrypoint is not valid Python: {exc}") from exc


def _find_job_outcar(job_dir: Path) -> Path | None:
    root_outcar = job_dir / "OUTCAR"
    if root_outcar.exists():
        return root_outcar
    image_outcars = sorted(job_dir.glob("*/OUTCAR"), key=lambda p: p.parent.name)
    if len(image_outcars) >= 3:
        return image_outcars[1]
    return None


def _parse_outcar_elapsed_seconds(outcar: Path) -> float | None:
    try:
        content = outcar.read_text(encoding="utf-8", errors="ignore")
        for line in reversed(content.splitlines()):
            if "Elapsed time" in line and "(sec)" in line:
                _, _, value = line.partition(":")
                return float(value.strip())
    except (OSError, ValueError):
        pass
    return None
