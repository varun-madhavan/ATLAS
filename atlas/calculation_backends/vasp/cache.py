from __future__ import annotations

import hashlib
import re
from pathlib import Path


DEFAULT_CACHE_INCLUDE_NAMES = {"INCAR", "KPOINTS", "POSCAR", "MODECAR"}
DEFAULT_CACHE_EXCLUDE_NAMES = {"POTCAR", "WAVECAR", "CHGCAR", "LOCPOT"}

INCAR_IGNORED_KEYS = {"SYSTEM"}
INCAR_NUMERIC_QUANTIZATION_BY_KEY = {
    # DIPOL is often computed from geometry and can jitter slightly while being
    # physically equivalent for caching purposes.
    "DIPOL": 1e-3,
}
_NUMERIC_TOKEN_RE = re.compile(r"^[-+]?\d*\.?\d+(?:[EeDd][-+]?\d+)?$")


def _quantize_numeric_token(key: str, number: float) -> float:
    step = INCAR_NUMERIC_QUANTIZATION_BY_KEY.get(key)
    if not step or step <= 0:
        return number
    return round(number / step) * step


def _normalize_incar_value(key: str, value: str) -> str:
    tokens = value.split()
    normalized: list[str] = []
    for token in tokens:
        upper = token.upper()
        if upper in {".TRUE.", "TRUE", "T"}:
            normalized.append(".TRUE.")
            continue
        if upper in {".FALSE.", "FALSE", "F"}:
            normalized.append(".FALSE.")
            continue
        if _NUMERIC_TOKEN_RE.match(token):
            try:
                parsed = float(token.replace("D", "E").replace("d", "e"))
                quantized = _quantize_numeric_token(key=key, number=parsed)
                normalized.append(format(quantized, ".16g"))
                continue
            except ValueError:
                pass
        normalized.append(upper)
    return " ".join(normalized)


def canonicalize_incar_content(incar_path: Path) -> bytes:
    key_values: dict[str, str] = {}
    raw_text = incar_path.read_text(encoding="utf-8", errors="replace")
    for raw_line in raw_text.splitlines():
        line = raw_line.split("!", 1)[0].split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key_raw, value_raw = line.split("=", 1)
        key = key_raw.strip().upper()
        if not key or key in INCAR_IGNORED_KEYS:
            continue
        key_values[key] = _normalize_incar_value(key=key, value=value_raw.strip())

    canonical = "\n".join(
        f"{key}={key_values[key]}" for key in sorted(key_values.keys())
    )
    return canonical.encode("utf-8")


def _normalize_generic_token(token: str) -> str:
    if _NUMERIC_TOKEN_RE.match(token):
        try:
            return format(float(token.replace("D", "E").replace("d", "e")), ".16g")
        except ValueError:
            pass
    return token.upper()


def canonicalize_kpoints_content(kpoints_path: Path) -> bytes:
    raw_lines = kpoints_path.read_text(encoding="utf-8", errors="replace").splitlines()
    # The first KPOINTS line is a free-text title/comment in VASP.
    body_lines = raw_lines[1:] if raw_lines else []
    canonical_lines: list[str] = []
    for raw_line in body_lines:
        line = raw_line.split("!", 1)[0].split("#", 1)[0].strip()
        if not line:
            continue
        canonical_lines.append(
            " ".join(_normalize_generic_token(token) for token in line.split())
        )
    return "\n".join(canonical_lines).encode("utf-8")


def fingerprint_vasp_input_dir(job_dir: Path) -> str:
    """Fingerprint method-agnostic VASP inputs, intentionally excluding POTCAR."""
    hasher = hashlib.sha256()
    files: list[Path] = []
    for path in job_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.name in DEFAULT_CACHE_EXCLUDE_NAMES:
            continue
        if path.name in DEFAULT_CACHE_INCLUDE_NAMES:
            files.append(path)
    for path in sorted(files, key=lambda p: p.relative_to(job_dir).as_posix()):
        rel = path.relative_to(job_dir).as_posix()
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\0")
        if path.name == "INCAR":
            hasher.update(canonicalize_incar_content(path))
        elif path.name == "KPOINTS":
            hasher.update(canonicalize_kpoints_content(path))
        else:
            hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()
