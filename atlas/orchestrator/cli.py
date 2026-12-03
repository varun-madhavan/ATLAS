from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path
from typing import Sequence

from atlas.calculation_backends import get_calculation_backends
from atlas.config import load_atlas_config
from atlas.orchestrator.monitor import stop_monitor, tick_monitor
from atlas.orchestrator.runner import restart_run, start_run
from atlas.scheduler import get_scheduler


def build_start_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ATLAS transition-state search runner")
    parser.add_argument("command", choices=["start"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def build_run_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ATLAS run command")
    parser.add_argument("run_dir")
    parser.add_argument("command", choices=["restart", "monitor", "stop-monitor"])
    parser.add_argument("--reason", default="user_requested")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit(build_start_parser().format_help())
    if argv[0] == "start":
        args = build_start_parser().parse_args(argv)
        try:
            run_dir = start_run(Path(args.config), dry_run=args.dry_run)
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return 1
        print(run_dir)
        return 0
    args = build_run_parser().parse_args(argv)
    run_dir = Path(args.run_dir)
    if args.command == "restart":
        try:
            restart_run(run_dir)
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return 1
        return 0
    config = load_atlas_config(run_dir / "config.yaml")
    scheduler = get_scheduler(config)
    if args.command == "monitor":
        backend = get_calculation_backends(config)
        return tick_monitor(
            run_dir,
            Path(__file__).resolve().parents[2],
            scheduler=scheduler,
            backend=backend,
        )
    if args.command == "stop-monitor":
        stop_monitor(run_dir, reason=args.reason, scheduler=scheduler)
        return 0
    raise AssertionError(f"Unhandled command {args.command}")
