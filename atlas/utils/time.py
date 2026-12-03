from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo


DEFAULT_TIMEZONE = "America/Detroit"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def local_timestamp_for_run_id(timezone_name: str = DEFAULT_TIMEZONE) -> str:
    return datetime.now(ZoneInfo(timezone_name)).strftime("%Y%m%d_%H%M%S")


def local_now_iso(timezone_name: str = DEFAULT_TIMEZONE) -> str:
    return datetime.now(ZoneInfo(timezone_name)).isoformat()

