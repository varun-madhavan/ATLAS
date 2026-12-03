from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from atlas.calculation_backends.types import (
    BackendSandboxContext,
    PreparedCalculation,
)

if TYPE_CHECKING:
    from atlas.config import AtlasConfig
    from atlas.core.schema import AtlasJobSpec
    from atlas.orchestrator.schema import JobRecord


class CalculationBackendValidationError(Exception):
    """Recoverable backend pre-submit failure reported back to the agent."""


class CalculationBackend(ABC):
    """Contract for backend-specific calculation preparation and policies."""

    name: str

    def sandbox_context(
        self, config: AtlasConfig, run_dir: Path
    ) -> BackendSandboxContext:
        return BackendSandboxContext()

    @abstractmethod
    def prepare_for_submission(
        self, job: AtlasJobSpec, job_dir: Path, config: AtlasConfig
    ) -> PreparedCalculation:
        """Validate launch readiness and resolve backend-specific run metadata."""

    def try_restore_cache(
        self,
        *,
        prepared: PreparedCalculation,
        job_dir: Path,
        record: JobRecord,
        run_dir: Path,
        config: AtlasConfig,
    ) -> bool:
        return False

    def finalize_for_submission(
        self,
        *,
        prepared: PreparedCalculation,
        job_dir: Path,
        config: AtlasConfig,
    ) -> None:
        return None

    def store_successful_job(
        self,
        *,
        job_dir: Path,
        record: JobRecord,
        run_dir: Path,
        config: AtlasConfig,
    ) -> None:
        return None

    def should_retain_artifact(self, relative_path: PurePosixPath) -> bool:
        return True

    def fallback_actual_cpu_hours(
        self, *, record: JobRecord, job_dir: Path
    ) -> float | None:
        return None
