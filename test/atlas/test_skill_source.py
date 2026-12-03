from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from agents.sandbox.capabilities import LocalDirLazySkillSource
from agents.sandbox.entries import LocalDir
from agents.sandbox.errors import SkillsConfigError
from agents.sandbox.workspace_paths import SandboxPathGrant

from atlas.core.skills import RecoverableLocalDirLazySkillSource


def _fake_session(source_root: Path) -> SimpleNamespace:
    manifest = SimpleNamespace(
        extra_path_grants=(
            SandboxPathGrant(path=str(source_root.resolve()), read_only=True),
        )
    )
    return SimpleNamespace(state=SimpleNamespace(manifest=manifest))


def test_missing_lazy_skill_returns_recoverable_feedback(tmp_path: Path) -> None:
    skills_dir = tmp_path / "skills"
    known_skill = skills_dir / "known-skill"
    known_skill.mkdir(parents=True)
    (known_skill / "SKILL.md").write_text(
        "---\nname: known-skill\ndescription: Known test skill.\n---\n",
        encoding="utf-8",
    )
    source = RecoverableLocalDirLazySkillSource(
        source=LocalDir(src=str(skills_dir))
    )

    result = asyncio.run(
        source.load_skill(
            skill_name="irc",
            session=_fake_session(tmp_path),
            skills_path=".agents",
        )
    )

    assert result == {
        "status": "not_found",
        "skill_name": "irc",
        "message": (
            "No skill named 'irc' is available. Choose a skill from the available "
            "skill list and continue without retrying this name."
        ),
    }


def test_existing_lazy_skill_still_uses_sdk_loader(monkeypatch, tmp_path: Path) -> None:
    expected = {
        "status": "loaded",
        "skill_name": "known-skill",
        "path": ".agents/known-skill",
    }

    async def fake_load_skill(*args, **kwargs):
        return expected

    monkeypatch.setattr(LocalDirLazySkillSource, "load_skill", fake_load_skill)
    source = RecoverableLocalDirLazySkillSource(source=LocalDir(src=str(tmp_path)))

    result = asyncio.run(
        source.load_skill(
            skill_name="known-skill",
            session=SimpleNamespace(),
            skills_path=".agents",
        )
    )

    assert result == expected


def test_other_skill_configuration_errors_still_raise(monkeypatch, tmp_path: Path) -> None:
    async def fake_load_skill(*args, **kwargs):
        raise SkillsConfigError(
            message="lazy skill name is ambiguous",
            context={"skill_name": "duplicate"},
        )

    monkeypatch.setattr(LocalDirLazySkillSource, "load_skill", fake_load_skill)
    source = RecoverableLocalDirLazySkillSource(source=LocalDir(src=str(tmp_path)))

    with pytest.raises(SkillsConfigError, match="ambiguous"):
        asyncio.run(
            source.load_skill(
                skill_name="duplicate",
                session=SimpleNamespace(),
                skills_path=".agents",
            )
        )
