from __future__ import annotations

import ast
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
from atlas.config import AtlasConfig, OrcaAseConfig
from atlas.core.schema import AtlasJobSpec


SYNC_EXCLUDE_SUFFIXES = {
    ".gbw",
    ".tmp",
    ".cube",
    ".densities",
    ".cis",
    ".unso",
    ".uno",
}
SYNC_INCLUDE_SUFFIXES = {
    ".csv",
    ".err",
    ".gif",
    ".inp",
    ".jpeg",
    ".jpg",
    ".json",
    ".jsonl",
    ".log",
    ".out",
    ".png",
    ".py",
    ".traj",
    ".txt",
    ".xyz",
    ".hess",
    ".engrad",
}
SYNC_INCLUDE_NAMES = {
    "stdout",
    "stderr",
}

OPENMPI_DISABLE_BINDING_ENV = "OMPI_MCA_hwloc_base_binding_policy"


class OrcaAseBackend(CalculationBackend):
    name = "orca_ase"

    def __init__(self, config: OrcaAseConfig) -> None:
        self.config = config

    def sandbox_context(
        self, config: AtlasConfig, run_dir: Path
    ) -> BackendSandboxContext:
        return BackendSandboxContext(
            environment_values={
                "ATLAS_ORCA_COMMAND": self.config.orca_command,
                "ATLAS_ORCA_NPROCS": str(self.config.orca_nprocs),
                OPENMPI_DISABLE_BINDING_ENV: "none",
                "OMP_NUM_THREADS": str(self.config.omp_num_threads),
            }
        )

    def prepare_for_submission(
        self, job: AtlasJobSpec, job_dir: Path, config: AtlasConfig
    ) -> PreparedCalculation:
        driver_path = job_dir / self.config.driver_filename
        if not driver_path.exists() or not driver_path.is_file():
            raise CalculationBackendValidationError(
                f"The orca_ase calculation backend could not prepare "
                f"{job.calculation_path} because the configured driver file "
                f"{self.config.driver_filename!r} was not found in the job directory. "
                "Create the driver file before submitting the job."
            )
        if driver_path.stat().st_size == 0:
            raise CalculationBackendValidationError(
                f"The orca_ase calculation backend could not prepare "
                f"{job.calculation_path} because the configured driver file "
                f"{self.config.driver_filename!r} is empty."
            )

        nprocs, resource_details = self._resolve_orca_nprocs(job, driver_path)
        return PreparedCalculation(
            backend_name=self.name,
            resources=ResourceRequest(
                ntasks_per_node=nprocs,
                time_limit=job.time_limit,
            ),
            launch=LaunchSpec(
                command=[self.config.python_executable, self.config.driver_filename],
                mode=LaunchMode.DIRECT,
                environment={
                    "ATLAS_ORCA_COMMAND": self.config.orca_command,
                    "ATLAS_ORCA_NPROCS": str(nprocs),
                    OPENMPI_DISABLE_BINDING_ENV: "none",
                    "OMP_NUM_THREADS": str(self.config.omp_num_threads),
                },
            ),
            cache_key=None,
            details={
                "driver_filename": self.config.driver_filename,
                "calculation_type": job.calculation_type,
                "orca_nprocs": nprocs,
                "omp_num_threads": self.config.omp_num_threads,
                **resource_details,
            },
        )

    def _resolve_orca_nprocs(
        self, job: AtlasJobSpec, driver_path: Path
    ) -> tuple[int, dict[str, int]]:
        if job.calculation_type != "neb":
            return self.config.orca_nprocs, {}

        active_images = _parse_int_constant(driver_path, "N_ACTIVE_IMAGES")
        if active_images is None:
            raise CalculationBackendValidationError(
                f"The orca_ase calculation backend could not prepare "
                f"{job.calculation_path} because calculation_type='neb' requires "
                f"an integer N_ACTIVE_IMAGES constant in {self.config.driver_filename!r}."
            )
        if active_images <= 0:
            raise CalculationBackendValidationError(
                f"The orca_ase calculation backend could not prepare "
                f"{job.calculation_path} because N_ACTIVE_IMAGES must be positive, "
                f"got {active_images}."
            )
        nprocs = active_images * self.config.neb_cores_per_image
        return nprocs, {
            "neb_active_images": active_images,
            "neb_cores_per_image": self.config.neb_cores_per_image,
        }

    def should_retain_artifact(self, relative_path: PurePosixPath) -> bool:
        name = relative_path.name
        suffix = relative_path.suffix.lower()
        if suffix in SYNC_EXCLUDE_SUFFIXES:
            return False
        if name in SYNC_INCLUDE_NAMES:
            return True
        return suffix in SYNC_INCLUDE_SUFFIXES


def _parse_int_constant(path: Path, name: str) -> int | None:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError as exc:
        raise CalculationBackendValidationError(
            f"The orca_ase calculation backend could not parse {path.name}: {exc}"
        ) from exc

    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Name) and target.id == name
            for target in node.targets
        ):
            continue
        try:
            value = ast.literal_eval(node.value)
        except (ValueError, TypeError) as exc:
            raise CalculationBackendValidationError(
                f"The orca_ase calculation backend expected {name} in {path.name} "
                f"to be an integer literal."
            ) from exc
        if isinstance(value, bool) or not isinstance(value, int):
            raise CalculationBackendValidationError(
                f"The orca_ase calculation backend expected {name} in {path.name} "
                f"to be an integer literal."
            )
        return value
    return None
