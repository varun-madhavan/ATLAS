from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class LaunchMode(str, Enum):
    DIRECT = "direct"
    MPI = "mpi"


class RuntimeProfile(str, Enum):
    DEFAULT = "default"
    ASE_VASP = "ase_vasp"
    ASE_MLIP = "ase_mlip"
    ASE_MLIP_FAIRCHEM_V1 = "ase_mlip_fairchem_v1"


@dataclass(frozen=True)
class LaunchSpec:
    command: list[str] | None
    mode: LaunchMode = LaunchMode.DIRECT
    runtime_profile: RuntimeProfile = RuntimeProfile.DEFAULT
    environment: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    modules: list[str] | None = None
    conda_env: str | None = None
    conda_sh: str | None = None

    def __post_init__(self) -> None:
        if self.command == []:
            raise ValueError("LaunchSpec.command cannot be an empty list")


@dataclass(frozen=True)
class ResourceRequest:
    ntasks_per_node: int
    time_limit: str
    cpus_per_task: int | None = None
    memory: str | None = None
    mem_per_cpu: str | None = None
    inherit_memory: bool = True

    def __post_init__(self) -> None:
        if self.ntasks_per_node <= 0 or (
            self.cpus_per_task is not None and self.cpus_per_task <= 0
        ):
            raise ValueError("Resolved CPU counts must be positive")
        if self.memory and self.mem_per_cpu:
            raise ValueError("Set only one resource memory mode")


@dataclass(frozen=True)
class PreparedCalculation:
    backend_name: str
    resources: ResourceRequest
    launch: LaunchSpec
    cache_key: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BackendSandboxContext:
    manifest_entries: dict[str, Any] = field(default_factory=dict)
    read_only_path_grants: list[Path] = field(default_factory=list)
    environment_values: dict[str, str] = field(default_factory=dict)
