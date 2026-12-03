from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from atlas.utils.time import DEFAULT_TIMEZONE, local_timestamp_for_run_id


class ModelConfig(BaseModel):
    model: str = "gpt-5.4"
    reasoning_effort: str = "high"
    verbosity: str = "high"
    max_output_tokens: int | None = Field(default=128_000, gt=0)
    max_turns: int = 40


class AgentConfigs(BaseModel):
    core: ModelConfig = Field(default_factory=ModelConfig)


class SlurmMonitorJobConfig(BaseModel):
    partition: str | None = None
    qos: str | None = None
    cpus_per_task: int = Field(default=2, gt=0)
    time_limit: str = "02:00:00"
    memory: str | None = None
    mem_per_cpu: str | None = None

    @model_validator(mode="after")
    def validate_memory_mode(self) -> "SlurmMonitorJobConfig":
        if self.memory and self.mem_per_cpu:
            raise ValueError("Set only one monitor_job memory mode")
        return self


class SlurmConfig(BaseModel):
    account: str
    partition: str | None = None
    qos: str | None = None
    modules: list[str] = Field(default_factory=list)
    mpi_launcher: str = "mpirun"
    cpus_per_task: int = 1
    memory: str | None = None
    mem_per_cpu: str | None = None
    conda_env: str = "base"
    conda_sh: str | None = None
    default_time_limit: str = "16:00:00"
    poll_minutes: int = 30
    monitor_execution: Literal["cron_direct", "sbatch"] = "cron_direct"
    monitor_job: SlurmMonitorJobConfig = Field(default_factory=SlurmMonitorJobConfig)

    @field_validator("poll_minutes")
    @classmethod
    def validate_poll_minutes(cls, value: int) -> int:
        if value <= 0 or value > 60 or 60 % value != 0:
            raise ValueError("poll_minutes must divide 60 and be within 1..60")
        return value

    @model_validator(mode="after")
    def validate_memory_mode(self) -> "SlurmConfig":
        if self.memory and self.mem_per_cpu:
            raise ValueError("Set only one of slurm.memory or slurm.mem_per_cpu")
        return self


class BrevConfig(BaseModel):
    """Settings for a separately installed GPU scheduler CLI.

    The external service owns GPU allocation. ATLAS counts occupied GPU-hours
    against the run budget when this scheduler is selected.
    """

    arbiter_cli: str = "arbiter"
    arbiter_config: str | None = None  # path passed to the arbiter CLI as --config
    poll_minutes: int = 30

    @field_validator("poll_minutes")
    @classmethod
    def validate_poll_minutes(cls, value: int) -> int:
        if value <= 0 or value > 60 or 60 % value != 0:
            raise ValueError("poll_minutes must divide 60 and be within 1..60")
        return value


class ResourceCaps(BaseModel):
    max_jobs_per_batch: int = 8
    max_active_jobs_per_run: int = 16
    max_recovery_turns: int = 3
    max_consecutive_progress_updates: int = 5
    max_agent_restarts: int = Field(default=1, ge=0)
    nodes: int = 1
    ntasks_per_node: int = 128
    max_time_limit: str = "24:00:00"


class BudgetConfig(BaseModel):
    total_cpu_hours: float
    hard_refusal_multiplier: float = 1.5


class VaspConfig(BaseModel):
    pseudopotential_library: Path
    executable: str = "vasp_std"
    ncore_target: int = 8
    cache_enabled: bool = True
    python_entrypoint: str = "run_calculation.py"
    python_executable: str = "python"
    python_entrypoint_enabled: bool = False

    @field_validator("ncore_target")
    @classmethod
    def validate_ncore_target(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("ncore_target must be positive")
        return value

    @field_validator("python_entrypoint")
    @classmethod
    def validate_python_entrypoint(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or len(path.parts) != 1:
            raise ValueError(
                "python_entrypoint must name a file in the attempt directory"
            )
        if path.suffix != ".py":
            raise ValueError("python_entrypoint must have a .py suffix")
        return value

    @field_validator("python_executable")
    @classmethod
    def validate_python_executable(cls, value: str) -> str:
        path = PurePosixPath(value)
        if (
            ".." in path.parts
            or not path.name
            or (not path.is_absolute() and len(path.parts) != 1)
        ):
            raise ValueError(
                "python_executable must be an executable name or absolute path"
            )
        return value


class OrcaAseConfig(BaseModel):
    driver_filename: str = "run_calculation.py"
    python_executable: str = "python"
    orca_command: str = "orca"
    orca_nprocs: int = 1
    neb_cores_per_image: int = 2
    omp_num_threads: int = 1

    @field_validator("driver_filename")
    @classmethod
    def validate_driver_filename(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or not path.name:
            raise ValueError("driver_filename must be a relative file path")
        return value

    @field_validator("orca_nprocs", "neb_cores_per_image", "omp_num_threads")
    @classmethod
    def validate_positive_int(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("ORCA/ASE parallel settings must be positive")
        return value


class VaspAseConfig(BaseModel):
    calculator_mode: Literal["vasp", "mlip"]
    mlip_runtime: Literal["fairchem_v1", "fairchem_v2"] = "fairchem_v2"


class MolecularDriverConfig(BaseModel):
    driver_filename: str = "run_calculation.py"
    python_executable: str = "python"
    threads: int = Field(default=4, gt=0)
    modules: list[str] = Field(default_factory=list)
    conda_env: str | None = None
    conda_sh: str | None = None

    @field_validator("driver_filename")
    @classmethod
    def validate_driver_filename(cls, value: str) -> str:
        path = PurePosixPath(value)
        if (
            path.is_absolute()
            or ".." in path.parts
            or len(path.parts) != 1
            or path.suffix != ".py"
        ):
            raise ValueError(
                "driver_filename must name a Python file in the attempt directory"
            )
        return value


class GaussianConfig(MolecularDriverConfig):
    threads: int = Field(default=8, gt=0)
    command: str = "g16"
    memory: str = "12GB"


class XtbConfig(MolecularDriverConfig):
    method: str = "GFN2-xTB"


BackendName = Literal["vasp", "orca_ase", "gaussian", "xtb", "vasp_ase"]


class AtlasConfig(BaseModel):
    run_id: str
    run_metadata: dict[str, Any] = Field(default_factory=dict)
    timezone: str = DEFAULT_TIMEZONE
    inputs_dir: Path
    outputs_dir: Path = Path("outputs")
    shared_cache_dir: Path
    skills_dir: Path = Path("skills")
    sandbox_network: Literal[False] = False
    agents: AgentConfigs = Field(default_factory=AgentConfigs)
    extra_instructions: str | None = None
    calculation_backend: BackendName | None = None
    calculation_backends: list[BackendName] = Field(default_factory=list)
    vasp: VaspConfig | None = None
    orca_ase: OrcaAseConfig | None = None
    gaussian: GaussianConfig | None = None
    xtb: XtbConfig | None = None
    vasp_ase: VaspAseConfig | None = None
    scheduler_type: Literal["slurm", "brev"] = "slurm"
    slurm: SlurmConfig | None = None
    brev: BrevConfig | None = None
    resource_caps: ResourceCaps = Field(default_factory=ResourceCaps)
    budget: BudgetConfig
    orchestrator_python: Path | None = None
    sandbox_python: Path | None = None

    @property
    def resolved_run_id(self) -> str:
        return f"{self.run_id}_{local_timestamp_for_run_id(self.timezone)}"

    @property
    def poll_minutes(self) -> int:
        """Monitor-cron cadence, resolved from the active scheduler block."""
        if self.scheduler_type == "brev":
            assert self.brev is not None
            return self.brev.poll_minutes
        assert self.slurm is not None
        return self.slurm.poll_minutes

    @property
    def cpus_per_task(self) -> int:
        """CPU cores per rank for budget projection.

        On Brev this is 1 (GPU VASP is one rank per GPU, no core multiplier), so
        projected CPU-hours == ranks x wall == occupancy GPU-hours.
        """
        if self.scheduler_type == "brev":
            return 1
        assert self.slurm is not None
        return self.slurm.cpus_per_task

    @model_validator(mode="after")
    def validate_backend_config(self) -> "AtlasConfig":
        if not self.calculation_backends:
            self.calculation_backends = [self.calculation_backend or "vasp"]
        if len(set(self.calculation_backends)) != len(self.calculation_backends):
            raise ValueError("calculation_backends must be unique")
        if self.calculation_backend is not None and self.calculation_backends != [
            self.calculation_backend
        ]:
            raise ValueError(
                "Singular calculation_backend conflicts with calculation_backends"
            )
        self.calculation_backend = (
            self.calculation_backends[0]
            if len(self.calculation_backends) == 1
            else None
        )
        for name in self.calculation_backends:
            if getattr(self, name) is None:
                raise ValueError(
                    f"{name} config is required when calculation_backend is {name!r}"
                )
            if name not in {"vasp", "vasp_ase"} and self.scheduler_type == "brev":
                raise ValueError(
                    f"calculation_backend {name!r} is not supported with scheduler_type 'brev'"
                )
            if name == "vasp_ase" and self.scheduler_type != "brev":
                raise ValueError("The VASP/ASE runtime currently requires scheduler_type 'brev'")
        if "vasp_ase" in self.calculation_backends and self.resource_caps.nodes != 1:
            raise ValueError("VASP/ASE Python drivers require resource_caps.nodes=1")
        if {"gaussian", "xtb"} & set(
            self.calculation_backends
        ) and self.resource_caps.nodes != 1:
            raise ValueError("Molecular Python drivers require resource_caps.nodes=1")
        return self

    def resolve_calculation_backend(self, selected: str | None) -> str:
        if selected is None:
            if len(self.calculation_backends) != 1:
                raise ValueError(
                    "Select calculation_backend explicitly for each job in a multi-backend run"
                )
            return self.calculation_backends[0]
        if selected not in self.calculation_backends:
            raise ValueError(
                f"Backend {selected!r} is unavailable; choose from {self.calculation_backends}"
            )
        return selected

    @model_validator(mode="after")
    def validate_scheduler_config(self) -> "AtlasConfig":
        if self.scheduler_type == "slurm" and self.slurm is None:
            raise ValueError("slurm config is required when scheduler_type is 'slurm'")
        if self.scheduler_type == "brev" and self.brev is None:
            raise ValueError("brev config is required when scheduler_type is 'brev'")
        return self


def load_atlas_config(path: str | Path) -> AtlasConfig:
    config_path = Path(path)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    config = AtlasConfig.model_validate(payload)
    base = config_path.parent.parent.resolve()
    for field_name in (
        "inputs_dir",
        "outputs_dir",
        "shared_cache_dir",
        "skills_dir",
    ):
        setattr(config, field_name, _resolve_config_path(getattr(config, field_name), base))
    # A virtual environment can select its interpreter through a symlink.
    for field_name in ("orchestrator_python", "sandbox_python"):
        value = getattr(config, field_name)
        if value is not None:
            setattr(config, field_name, base / value.expanduser())
    if config.vasp is not None:
        config.vasp.pseudopotential_library = _resolve_config_path(
            config.vasp.pseudopotential_library, base
        )
    if config.brev is not None and config.brev.arbiter_config:
        config.brev.arbiter_config = str(
            _resolve_config_path(Path(config.brev.arbiter_config), base)
        )
    return config


def _resolve_config_path(value: Path, base: Path) -> Path:
    value = value.expanduser()
    if not value.is_absolute():
        value = base / value
    return value.resolve()


def validate_live_config_paths(
    config: AtlasConfig, *, require_inputs_dir: bool = True
) -> None:
    required_files: dict[str, Path] = {}
    required_dirs = {
        "skills_dir": config.skills_dir,
    }
    if "vasp" in config.calculation_backends:
        if config.vasp is None:
            raise ValueError("vasp config is required when calculation_backend is 'vasp'")
        required_dirs["vasp.pseudopotential_library"] = (
            config.vasp.pseudopotential_library
        )
    if require_inputs_dir:
        required_dirs["inputs_dir"] = config.inputs_dir
    missing: list[str] = []
    for name, path in required_files.items():
        if not path.exists() or not path.is_file():
            missing.append(f"{name} file does not exist: {path}")
    for name, path in required_dirs.items():
        if not path.exists() or not path.is_dir():
            missing.append(f"{name} directory does not exist: {path}")
    if missing:
        raise FileNotFoundError(
            "Invalid ATLAS live config paths:\n- " + "\n- ".join(missing)
        )
