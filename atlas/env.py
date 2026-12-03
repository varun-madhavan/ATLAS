from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv


REQUIRED_SANDBOX_IMPORTS = ("numpy", "ase", "scipy", "matplotlib", "pandas")


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def load_atlas_env() -> Path | None:
    """Load ATLAS environment variables from .env once per process."""
    env_file = os.getenv("AGENTIC_TS_ENV_FILE", "").strip()
    if env_file:
        candidate = Path(env_file).expanduser()
        if not candidate.is_absolute():
            candidate = (project_root() / candidate).resolve()
    else:
        candidate = project_root() / ".env"

    if candidate.exists() and candidate.is_file():
        load_dotenv(dotenv_path=str(candidate), override=False)
        return candidate

    load_dotenv(override=False)
    return None


def require_openai_api_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        loaded = load_atlas_env()
        source = str(loaded) if loaded else "environment or default dotenv search"
        raise RuntimeError(
            "OPENAI_API_KEY is not set after loading ATLAS environment from "
            f"{source}. Set OPENAI_API_KEY in the shell, repo .env, or "
            "AGENTIC_TS_ENV_FILE."
        )


def current_orchestrator_python() -> Path:
    return Path(sys.executable).expanduser().absolute()


def current_sandbox_python() -> Path:
    return Path(os.getenv("OPENAI_AGENTS_PYTHON") or sys.executable).expanduser().absolute()


def validate_sandbox_python_dependencies(
    python_path: Path, required_imports: Iterable[str] = REQUIRED_SANDBOX_IMPORTS
) -> None:
    """Fail early when the Python interpreter given to sandbox agents lacks skill deps."""
    imports = tuple(required_imports)
    script = "\n".join(
        [
            "missing = []",
            f"imports = {imports!r}",
            "for name in imports:",
            "    try:",
            "        __import__(name)",
            "    except Exception as exc:",
            "        missing.append(f'{name}: {exc.__class__.__name__}: {exc}')",
            "if missing:",
            "    raise SystemExit('\\n'.join(missing))",
        ]
    )
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "atlas-mplconfig"))
    try:
        proc = subprocess.run(
            [str(python_path), "-c", script],
            check=False,
            capture_output=True,
            text=True,
            env=env,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "ATLAS sandbox Python does not exist: "
            f"{python_path}. Set OPENAI_AGENTS_PYTHON to a prepared Python env."
        ) from exc
    if proc.returncode != 0:
        details = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            "ATLAS sandbox Python is missing required scientific dependencies. "
            f"Interpreter: {python_path}. Missing/import failures:\n{details}\n"
            "Start ATLAS from the intended environment or set "
            "OPENAI_AGENTS_PYTHON=/path/to/env/bin/python."
        )
