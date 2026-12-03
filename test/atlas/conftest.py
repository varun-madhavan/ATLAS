from __future__ import annotations

from unittest.mock import patch
import pytest


@pytest.fixture(autouse=True)
def mock_crontab(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("atlas.scheduler._cron.CRONTAB_LOCK", tmp_path / "crontab.lock")
    mocked_lines: list[str] = []

    def fake_read() -> list[str]:
        return list(mocked_lines)

    def fake_write(lines: list[str]) -> None:
        nonlocal mocked_lines
        mocked_lines = list(lines)

    with patch("atlas.scheduler._cron.read_crontab_lines", side_effect=fake_read), \
         patch("atlas.scheduler._cron.write_crontab_lines", side_effect=fake_write):
        yield
