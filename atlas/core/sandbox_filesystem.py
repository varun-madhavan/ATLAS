from __future__ import annotations

from typing import Any

from agents import ToolOutputImage
from agents.sandbox.capabilities import Filesystem
from agents.sandbox.capabilities.tools import ViewImageTool
from agents.sandbox.capabilities.tools.view_image import ViewImageArgs
from agents.sandbox.errors import InvalidManifestPathError


class AtlasViewImageTool(ViewImageTool):
    """Let the agent correct rejected image paths within the same turn."""

    async def run(self, args: ViewImageArgs) -> ToolOutputImage | str:
        try:
            return await super().run(args)
        except InvalidManifestPathError:
            return (
                "Image path rejected by the sandbox. Use a workspace-root-relative "
                "path, such as workspace/analysis_output/image.png; do not use "
                "a stale sandbox root or a path outside the workspace."
            )


def make_atlas_filesystem_capability() -> Filesystem:
    def configure_tools(toolset: Any) -> None:
        existing = toolset.view_image
        toolset.view_image = AtlasViewImageTool(
            session=existing.session,
            user=existing.user,
        )

    return Filesystem(configure_tools=configure_tools)
