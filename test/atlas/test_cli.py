from __future__ import annotations

from pathlib import Path

from atlas.orchestrator import cli


def test_start_command_shape(monkeypatch, tmp_path: Path, capsys) -> None:
    config = tmp_path / "atlas.yaml"
    seen = {}

    def fake_start(path: Path, dry_run: bool = False):
        seen["path"] = path
        seen["dry_run"] = dry_run
        return tmp_path / "run"

    monkeypatch.setattr(cli, "start_run", fake_start)
    assert cli.main(["start", "--config", str(config), "--dry-run"]) == 0
    assert seen == {"path": config, "dry_run": True}
    assert str(tmp_path / "run") in capsys.readouterr().out


def test_run_dir_first_monitor_shape(monkeypatch, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    seen = {}

    def fake_tick(path: Path, project_root: Path, *, scheduler, backend) -> int:
        seen["path"] = path
        seen["backend"] = backend
        return 7

    monkeypatch.setattr(cli, "load_atlas_config", lambda p: object())
    monkeypatch.setattr(cli, "get_scheduler", lambda c: None)
    monkeypatch.setattr(cli, "get_calculation_backends", lambda c: "backend")
    monkeypatch.setattr(cli, "tick_monitor", fake_tick)
    assert cli.main([str(run_dir), "monitor"]) == 7
    assert seen["path"] == run_dir
    assert seen["backend"] == "backend"


def test_run_dir_first_stop_shape(monkeypatch, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    seen = {}

    def fake_stop(path: Path, reason: str, *, scheduler) -> None:
        seen["path"] = path
        seen["reason"] = reason

    monkeypatch.setattr(cli, "load_atlas_config", lambda p: object())
    monkeypatch.setattr(cli, "get_scheduler", lambda c: None)
    monkeypatch.setattr(cli, "stop_monitor", fake_stop)
    assert cli.main([str(run_dir), "stop-monitor", "--reason", "done"]) == 0
    assert seen == {"path": run_dir, "reason": "done"}
