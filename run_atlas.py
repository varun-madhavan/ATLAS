#!/usr/bin/env python
from __future__ import annotations

from atlas.env import load_atlas_env
from atlas.orchestrator.cli import main


if __name__ == "__main__":
    load_atlas_env()
    raise SystemExit(main())
