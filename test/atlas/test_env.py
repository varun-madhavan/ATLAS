from __future__ import annotations

import os
from pathlib import Path

import atlas.env as atlas_env


def test_load_atlas_env_uses_explicit_env_file(monkeypatch, tmp_path: Path) -> None:
    env_file = tmp_path / "atlas.env"
    env_file.write_text("OPENAI_API_KEY=test-key\n", encoding="utf-8")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("AGENTIC_TS_ENV_FILE", str(env_file))
    atlas_env.load_atlas_env.cache_clear()

    loaded = atlas_env.load_atlas_env()

    assert loaded == env_file
    assert os.environ["OPENAI_API_KEY"] == "test-key"


def test_load_atlas_env_does_not_override_existing_values(monkeypatch, tmp_path: Path) -> None:
    env_file = tmp_path / "atlas.env"
    env_file.write_text("OPENAI_API_KEY=file-key\n", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "shell-key")
    monkeypatch.setenv("AGENTIC_TS_ENV_FILE", str(env_file))
    atlas_env.load_atlas_env.cache_clear()

    atlas_env.load_atlas_env()

    assert os.environ["OPENAI_API_KEY"] == "shell-key"


def test_require_openai_api_key_fails_clearly(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AGENTIC_TS_ENV_FILE", raising=False)
    atlas_env.load_atlas_env.cache_clear()

    try:
        atlas_env.require_openai_api_key()
    except RuntimeError as exc:
        assert "OPENAI_API_KEY is not set" in str(exc)
    else:
        raise AssertionError("missing OPENAI_API_KEY should raise")
