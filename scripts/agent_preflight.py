#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


REQUIRED_PATHS = [
    "README.md",
    "docs/extensions.md",
    "examples/README.md",
    "docs/repo_map.yaml",
    "docs/atlas_architecture.md",
    "docs/atlas_contracts.md",
    "docs/runtime_code_flow.md",
    "run_atlas.py",
    "atlas/core/schema.py",
    "atlas/orchestrator/runner.py",
    "atlas/orchestrator/monitor.py",
]

RECOMMENDED_FIRST_READS = [
    "docs/extensions.md",
    "examples/README.md",
    "docs/repo_map.yaml",
    "docs/atlas_architecture.md",
    "docs/atlas_contracts.md",
    "docs/runtime_code_flow.md",
    "run_atlas.py",
    "atlas/orchestrator/runner.py",
    "atlas/orchestrator/monitor.py",
]


def _repo_map_paths(payload: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    for group in payload.get("canonical_docs", {}).values():
        paths.extend(group or [])
    for group in payload.get("entrypoints", {}).values():
        paths.extend(group or [])
    for component in payload.get("components", []):
        paths.extend(component.get("key_paths", []) or [])
    for group in payload.get("tests_by_subsystem", {}).values():
        paths.extend(group or [])
    return sorted(set(paths))


def main() -> int:
    root = ROOT
    found = []
    missing = []
    broken_repo_map_paths = []

    for rel in REQUIRED_PATHS:
        if (root / rel).exists():
            found.append(rel)
        else:
            missing.append(rel)

    repo_map_path = root / "docs" / "repo_map.yaml"
    if repo_map_path.exists():
        payload = yaml.safe_load(repo_map_path.read_text(encoding="utf-8")) or {}
        for rel in _repo_map_paths(payload):
            if not (root / rel).exists():
                broken_repo_map_paths.append(rel)

    result = {
        "repo_root": str(root),
        "found": found,
        "missing": missing,
        "broken_repo_map_paths": broken_repo_map_paths,
        "recommended_first_reads": RECOMMENDED_FIRST_READS,
        "primary_test_commands": [
            "pytest -q test/atlas",
        ],
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 1 if missing or broken_repo_map_paths else 0


if __name__ == "__main__":
    raise SystemExit(main())
