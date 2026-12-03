from __future__ import annotations

from pathlib import Path, PurePosixPath

from atlas.calculation_backends.base import (
    CalculationBackend,
    CalculationBackendValidationError,
)
from atlas.calculation_backends.types import (
    LaunchMode,
    LaunchSpec,
    PreparedCalculation,
    ResourceRequest,
    RuntimeProfile,
)
from atlas.config import AtlasConfig, VaspAseConfig
from atlas.core.schema import AtlasJobSpec


ENTRYPOINT = "run_calculation.py"


class VaspAseBackend(CalculationBackend):
    name = "vasp_ase"

    def __init__(self, config: VaspAseConfig) -> None:
        self.config = config

    def prepare_for_submission(
        self, job: AtlasJobSpec, job_dir: Path, config: AtlasConfig
    ) -> PreparedCalculation:
        entrypoint = job_dir / ENTRYPOINT
        if not entrypoint.is_file():
            raise CalculationBackendValidationError(
                f"The vasp_ase calculation backend could not prepare "
                f"{job.calculation_path} because {ENTRYPOINT!r} was not found in "
                "the job directory. Create the entrypoint before submitting the job."
            )

        if self.config.calculator_mode == "vasp":
            profile = RuntimeProfile.ASE_VASP
        elif self.config.mlip_runtime == "fairchem_v1":
            profile = RuntimeProfile.ASE_MLIP_FAIRCHEM_V1
        else:
            profile = RuntimeProfile.ASE_MLIP
        environment = {}
        if self.config.calculator_mode == "mlip":
            environment = {
                "TMPDIR": ".runtime_cache",
                "TORCHINDUCTOR_CACHE_DIR": ".runtime_cache/torchinductor",
                "TRITON_CACHE_DIR": ".runtime_cache/triton",
            }
        return PreparedCalculation(
            backend_name=self.name,
            resources=ResourceRequest(ntasks_per_node=1, time_limit=job.time_limit),
            launch=LaunchSpec(
                command=["python", ENTRYPOINT],
                mode=LaunchMode.DIRECT,
                runtime_profile=profile,
                environment=environment,
            ),
            cache_key=None,
            details={
                "entrypoint": ENTRYPOINT,
                "calculator_mode": self.config.calculator_mode,
                "mlip_runtime": self.config.mlip_runtime,
                "runtime_profile": profile.value,
            },
        )

    def finalize_for_submission(self, *, prepared, job_dir: Path, config: AtlasConfig) -> None:
        if self.config.calculator_mode == "mlip":
            (job_dir / ".runtime_cache").mkdir(exist_ok=True)

    def should_retain_artifact(self, relative_path: PurePosixPath) -> bool:
        return not ({"__pycache__", ".runtime_cache"} & set(relative_path.parts)) and relative_path.suffix != ".pyc"
