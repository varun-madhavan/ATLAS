from __future__ import annotations

from agents.sandbox.capabilities import LocalDirLazySkillSource
from agents.sandbox.errors import SkillsConfigError
from agents.sandbox.session.base_sandbox_session import BaseSandboxSession
from agents.sandbox.types import User


class RecoverableLocalDirLazySkillSource(LocalDirLazySkillSource):
    """Return missing skill names to the agent as recoverable tool feedback."""

    async def load_skill(
        self,
        *,
        skill_name: str,
        session: BaseSandboxSession,
        skills_path: str,
        user: str | User | None = None,
    ) -> dict[str, str]:
        try:
            return await super().load_skill(
                skill_name=skill_name,
                session=session,
                skills_path=skills_path,
                user=user,
            )
        except SkillsConfigError as exc:
            if exc.message != "lazy skill not found":
                raise
            return {
                "status": "not_found",
                "skill_name": skill_name,
                "message": (
                    f"No skill named {skill_name!r} is available. Choose a skill from "
                    "the available skill list and continue without retrying this name."
                ),
            }
