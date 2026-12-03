#!/usr/bin/env python
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Stop an ATLAS run monitor and active tracked jobs.")
    parser.add_argument("run_dir")
    parser.add_argument("--reason", default="user_requested")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    return subprocess.run(
        [
            sys.executable,
            str(root / "run_atlas.py"),
            args.run_dir,
            "stop-monitor",
            "--reason",
            args.reason,
        ],
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
