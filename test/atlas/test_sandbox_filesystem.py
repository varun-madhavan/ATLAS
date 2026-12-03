from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from agents import ToolOutputImage
from agents.sandbox.workspace_paths import WorkspacePathPolicy

from atlas.core.sandbox_filesystem import make_atlas_filesystem_capability


@pytest.mark.parametrize(
    "invalid_path",
    [
        "/data/example/tmp/sandbox-local-stale/workspace/image.png",
        "../outside.png",
    ],
)
@pytest.mark.parametrize(
    "corrected_path",
    ["workspace/image.png", "/tmp/sandbox-local-current/workspace/image.png"],
)
def test_invalid_image_path_is_feedback_and_agent_can_correct_it(
    invalid_path, corrected_path
) -> None:
    session = MagicMock()
    session._workspace_path_policy.return_value = WorkspacePathPolicy(
        root="/tmp/sandbox-local-current"
    )
    payload = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII="
    )
    session.read = AsyncMock(return_value=io.BytesIO(payload))
    capability = make_atlas_filesystem_capability()
    capability.bind(session)
    tool = next(tool for tool in capability.tools() if tool.name == "view_image")

    async def invoke():
        feedback = await tool.on_invoke_tool(None, json.dumps({"path": invalid_path}))
        assert isinstance(feedback, str)
        assert "workspace-root-relative" in feedback
        session.read.assert_not_awaited()
        return await tool.on_invoke_tool(
            None, json.dumps({"path": corrected_path})
        )

    result = asyncio.run(invoke())

    assert isinstance(result, ToolOutputImage)
    assert result.image_url == "data:image/png;base64," + base64.b64encode(payload).decode()
    session.read.assert_awaited_once_with(
        Path("/tmp/sandbox-local-current/workspace/image.png"), user=None
    )
