from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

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
    RuntimeProfile,
)
from atlas.calculation_backends.orca_ase import OrcaAseBackend
from atlas.calculation_backends.vasp import VaspBackend
from atlas.calculation_backends.molecular import GaussianBackend, XtbBackend
from atlas.calculation_backends.vasp_ase import VaspAseBackend

if TYPE_CHECKING:
    from atlas.config import AtlasConfig

__all__ = [
    "get_calculation_backend",
    "get_calculation_backends",
    "select_calculation_backend",
    "merged_sandbox_context",
    "resolve_prepared_calculation",
    "BackendCollection",
    "CalculationBackend",
    "CalculationBackendValidationError",
    "BackendSandboxContext",
    "LaunchMode",
    "LaunchSpec",
    "PreparedCalculation",
    "ResourceRequest",
    "RuntimeProfile",
    "OrcaAseBackend",
    "VaspAseBackend",
    "VaspBackend",
    "GaussianBackend",
    "XtbBackend",
]


def get_calculation_backend(
    config: AtlasConfig, name: str | None = None
) -> CalculationBackend:
    name = config.resolve_calculation_backend(name)
    if name == "vasp":
        if config.vasp is None:
            raise ValueError(
                "vasp config is required when calculation_backend is 'vasp'"
            )
        return VaspBackend(config.vasp)
    if name == "orca_ase":
        if config.orca_ase is None:
            raise ValueError(
                "orca_ase config is required when calculation_backend is 'orca_ase'"
            )
        return OrcaAseBackend(config.orca_ase)
    if name == "gaussian":
        return GaussianBackend(config.gaussian)
    if name == "xtb":
        return XtbBackend(config.xtb)
    if name == "vasp_ase":
        if config.vasp_ase is None:
            raise ValueError(
                "vasp_ase config is required when calculation_backend is 'vasp_ase'"
            )
        return VaspAseBackend(config.vasp_ase)
    raise ValueError(
        f"Unknown calculation_backend {name!r}. "
        "Add a new CalculationBackend subclass and register it here."
    )


BackendCollection = CalculationBackend | Mapping[str, CalculationBackend]


def get_calculation_backends(config: AtlasConfig) -> dict[str, CalculationBackend]:
    return {
        name: get_calculation_backend(config, name)
        for name in config.calculation_backends
    }


def select_calculation_backend(
    config: AtlasConfig, backends: BackendCollection, name: str | None
) -> CalculationBackend:
    selected = config.resolve_calculation_backend(name)
    if isinstance(backends, Mapping):
        return backends[selected]
    if backends.name != selected:
        raise ValueError(f"Backend collection lacks {selected!r}")
    return backends


def resolve_prepared_calculation(
    prepared: PreparedCalculation, config: AtlasConfig
) -> PreparedCalculation:
    """Freeze host defaults so projection, submission and durable records agree."""
    resources = prepared.resources
    launch = prepared.launch
    slurm = config.slurm if config.scheduler_type == "slurm" else None
    memory, mem_per_cpu = resources.memory, resources.mem_per_cpu
    if slurm and resources.inherit_memory and not memory and not mem_per_cpu:
        memory, mem_per_cpu = slurm.memory, slurm.mem_per_cpu
    return replace(
        prepared,
        resources=replace(
            resources,
            cpus_per_task=resources.cpus_per_task or config.cpus_per_task,
            memory=memory,
            mem_per_cpu=mem_per_cpu,
            inherit_memory=False,
        ),
        launch=replace(
            launch,
            modules=launch.modules
            if launch.modules is not None
            else (slurm.modules if slurm else []),
            conda_env=launch.conda_env
            if launch.conda_env is not None
            else (slurm.conda_env if slurm else None),
            conda_sh=launch.conda_sh
            if launch.conda_sh is not None
            else (slurm.conda_sh if slurm else None),
        ),
    )


def merged_sandbox_context(config: AtlasConfig, run_dir: Path) -> BackendSandboxContext:
    entries = {}
    environment = {}
    grants = []
    for backend in get_calculation_backends(config).values():
        context = backend.sandbox_context(config, run_dir)
        for destination, value in context.manifest_entries.items():
            if destination in entries and entries[destination] != value:
                raise ValueError(f"Backend sandbox manifest collision: {destination}")
            entries[destination] = value
        for key, value in context.environment_values.items():
            # Generic threading/binding variables describe a job, not a catalog.
            if len(config.calculation_backends) > 1 and key in {
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "OMPI_MCA_hwloc_base_binding_policy",
            }:
                continue
            if key in environment and environment[key] != value:
                raise ValueError(f"Backend sandbox environment collision: {key}")
            environment[key] = value
        grants.extend(context.read_only_path_grants)
    return BackendSandboxContext(
        manifest_entries=entries,
        read_only_path_grants=list(dict.fromkeys(grants)),
        environment_values=environment,
    )
