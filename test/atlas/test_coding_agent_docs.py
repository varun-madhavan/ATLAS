from __future__ import annotations

import json
from pathlib import Path

import yaml

from scripts import agent_preflight


ROOT = Path(__file__).resolve().parents[2]


def test_canonical_agent_docs_exist() -> None:
    missing = [rel for rel in agent_preflight.REQUIRED_PATHS if not (ROOT / rel).exists()]

    assert missing == []


def test_repo_map_paths_exist() -> None:
    payload = yaml.safe_load((ROOT / "docs" / "repo_map.yaml").read_text(encoding="utf-8"))
    broken = [
        rel
        for rel in agent_preflight._repo_map_paths(payload)
        if not (ROOT / rel).exists()
    ]

    assert broken == []


def test_agent_preflight_reports_success(capsys) -> None:
    assert agent_preflight.main() == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert payload["missing"] == []
    assert payload["broken_repo_map_paths"] == []
