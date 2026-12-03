"""CPU Python-driver launch policy shared by the two molecular calculators.

Readiness checks are deliberately limited to execution inputs. Scientific
validation and the choice of methods remain the agent's responsibility.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from atlas.calculation_backends.base import (
    CalculationBackend,
    CalculationBackendValidationError,
)
from atlas.calculation_backends.types import (
    BackendSandboxContext,
    LaunchSpec,
    PreparedCalculation,
    ResourceRequest,
)
from atlas.config import AtlasConfig, GaussianConfig, MolecularDriverConfig, XtbConfig
from atlas.core.schema import AtlasJobSpec


class MolecularDriverBackend(CalculationBackend):
    def __init__(self, config: MolecularDriverConfig) -> None:
        self.config = config

    def calculator_environment(self) -> dict[str, str]:
        raise NotImplementedError

    def sandbox_context(
        self, config: AtlasConfig, run_dir: Path
    ) -> BackendSandboxContext:
        return BackendSandboxContext(environment_values=self.calculator_environment())

    def prepare_for_submission(
        self, job: AtlasJobSpec, job_dir: Path, config: AtlasConfig
    ) -> PreparedCalculation:
        driver = job_dir / self.config.driver_filename
        if not driver.is_file() or not driver.stat().st_size:
            raise CalculationBackendValidationError(
                f"The {self.name} backend requires a non-empty {self.config.driver_filename!r} in {job.calculation_path}."
            )
        return PreparedCalculation(
            backend_name=self.name,
            resources=ResourceRequest(
                ntasks_per_node=1,
                cpus_per_task=self.config.threads,
                time_limit=job.time_limit,
                inherit_memory=False,
            ),
            launch=LaunchSpec(
                command=[self.config.python_executable, self.config.driver_filename],
                environment={
                    **self.calculator_environment(),
                    "OMP_NUM_THREADS": str(self.config.threads),
                    "MKL_NUM_THREADS": str(self.config.threads),
                    "OPENBLAS_NUM_THREADS": "1",
                },
                modules=self.config.modules,
                conda_env=self.config.conda_env,
                conda_sh=self.config.conda_sh,
            ),
            details={
                "driver_filename": self.config.driver_filename,
                "threads": self.config.threads,
            },
        )

    def should_retain_artifact(self, relative_path: PurePosixPath) -> bool:
        # Checkpoints/Hessians are required for continuation. Only disposable
        # scratch is excluded; logs, modes, trajectories and .chk/.fchk survive.
        return not (
            relative_path.suffix.lower() in {".rwf", ".int", ".d2e", ".tmp"}
            or "__pycache__" in relative_path.parts
            or "scratch" in relative_path.parts
        )


class GaussianBackend(MolecularDriverBackend):
    name = "gaussian"

    def __init__(self, config: GaussianConfig) -> None:
        super().__init__(config)

    def calculator_environment(self) -> dict[str, str]:
        return {
            "ATLAS_GAUSSIAN_COMMAND": self.config.command,
            "ATLAS_GAUSSIAN_NPROCS": str(self.config.threads),
            "ATLAS_GAUSSIAN_MEMORY": self.config.memory,
        }


class XtbBackend(MolecularDriverBackend):
    name = "xtb"

    def __init__(self, config: XtbConfig) -> None:
        super().__init__(config)

    def calculator_environment(self) -> dict[str, str]:
        return {
            "ATLAS_XTB_METHOD": self.config.method,
            "ATLAS_XTB_THREADS": str(self.config.threads),
        }
