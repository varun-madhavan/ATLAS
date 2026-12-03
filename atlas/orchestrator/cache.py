from __future__ import annotations

import sqlite3
import zlib
from pathlib import Path

from atlas.orchestrator.schema import CacheEvent, JobRecord
from atlas.utils.jsonl import append_jsonl
from atlas.utils.time import utc_now_iso


def append_cache_event(run_dir: Path, event: CacheEvent) -> None:
    append_jsonl(run_dir / "artifacts" / "cache_events.jsonl", event.model_dump(exclude_none=True))


def _connect_cache_db(shared_cache_dir: Path) -> sqlite3.Connection:
    shared_cache_dir.mkdir(parents=True, exist_ok=True)
    db_path = shared_cache_dir / "cache.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.row_factory = sqlite3.Row

    # Initialize schema
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cache_entries (
            cache_key TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            hit_count INTEGER NOT NULL DEFAULT 0,
            last_hit_at TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cache_files (
            cache_key TEXT NOT NULL,
            relative_path TEXT NOT NULL,
            compressed_content BLOB NOT NULL,
            size_bytes INTEGER NOT NULL,
            PRIMARY KEY (cache_key, relative_path),
            FOREIGN KEY (cache_key) REFERENCES cache_entries(cache_key) ON DELETE CASCADE
        )
        """
    )
    conn.commit()
    return conn


def restore_cache_hit(
    *,
    shared_cache_dir: Path,
    job_dir: Path,
    record: JobRecord,
    run_dir: Path,
    cache_key: str,
    calculation_backend: str,
) -> bool:
    record.cache_key = cache_key

    db_path = shared_cache_dir / "cache.sqlite"
    if not db_path.exists():
        append_cache_event(
            run_dir,
            CacheEvent(
                event_type="miss",
                atlas_job_id=record.atlas_job_id,
                cache_key=cache_key,
                timestamp=utc_now_iso(),
                calculation_backend=calculation_backend,
            ),
        )
        return False

    try:
        conn = _connect_cache_db(shared_cache_dir)
    except Exception as exc:
        append_cache_event(
            run_dir,
            CacheEvent(
                event_type="miss",
                atlas_job_id=record.atlas_job_id,
                cache_key=cache_key,
                timestamp=utc_now_iso(),
                calculation_backend=calculation_backend,
                details={"error": f"connect_failed: {exc}"},
            ),
        )
        return False

    try:
        row = conn.execute(
            "SELECT 1 FROM cache_entries WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()

        if row is None:
            append_cache_event(
                run_dir,
                CacheEvent(
                    event_type="miss",
                    atlas_job_id=record.atlas_job_id,
                    cache_key=cache_key,
                    timestamp=utc_now_iso(),
                    calculation_backend=calculation_backend,
                ),
            )
            return False

        # Get files
        files_rows = conn.execute(
            "SELECT relative_path, compressed_content FROM cache_files WHERE cache_key = ?",
            (cache_key,),
        ).fetchall()

        # Restore files to job_dir
        job_dir_resolved = job_dir.resolve()
        for f_row in files_rows:
            rel_path = f_row["relative_path"]
            compressed = f_row["compressed_content"]
            decompressed = zlib.decompress(compressed)

            target_path = (job_dir / rel_path).resolve()
            # Path traversal check
            if not target_path.is_relative_to(job_dir_resolved):
                raise ValueError(f"Path traversal detected in cache relative path: {rel_path}")

            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_bytes(decompressed)

        # Update entry stats
        now = utc_now_iso()
        conn.execute(
            """
            UPDATE cache_entries
            SET hit_count = hit_count + 1, last_hit_at = ?, updated_at = ?
            WHERE cache_key = ?
            """,
            (now, now, cache_key),
        )
        conn.commit()

        record.cache_hit = True
        record.state = "COMPLETED"
        record.finalized = True

        append_cache_event(
            run_dir,
            CacheEvent(
                event_type="hit",
                atlas_job_id=record.atlas_job_id,
                cache_key=cache_key,
                timestamp=utc_now_iso(),
                calculation_backend=calculation_backend,
            ),
        )
        return True
    except Exception as exc:
        append_cache_event(
            run_dir,
            CacheEvent(
                event_type="miss",
                atlas_job_id=record.atlas_job_id,
                cache_key=cache_key,
                timestamp=utc_now_iso(),
                calculation_backend=calculation_backend,
                details={"error": f"restore_failed: {exc}"},
            ),
        )
        return False
    finally:
        conn.close()


def store_successful_job(
    *,
    shared_cache_dir: Path,
    job_dir: Path,
    record: JobRecord,
    run_dir: Path,
    ignore_names: set[str],
    calculation_backend: str,
) -> Path | None:
    if record.state != "COMPLETED":
        return None

    cache_key = record.cache_key
    if not cache_key:
        return None
    db_path = shared_cache_dir / "cache.sqlite"

    # Gather files
    files_to_store: list[tuple[str, bytes, int]] = []
    for path in job_dir.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(job_dir)
        if any(part in ignore_names for part in rel.parts):
            continue
        try:
            content = path.read_bytes()
        except IOError:
            continue
        compressed = zlib.compress(content, level=9)
        files_to_store.append((rel.as_posix(), compressed, len(content)))

    if not files_to_store:
        return None

    try:
        conn = _connect_cache_db(shared_cache_dir)
    except Exception as exc:
        append_cache_event(
            run_dir,
            CacheEvent(
                event_type="skip",
                atlas_job_id=record.atlas_job_id,
                cache_key=cache_key,
                timestamp=utc_now_iso(),
                calculation_backend=calculation_backend,
                details={"error": f"connect_failed: {exc}"},
            ),
        )
        return None

    try:
        now = utc_now_iso()
        # Upsert the cache entry
        conn.execute(
            """
            INSERT INTO cache_entries (cache_key, created_at, updated_at, hit_count, last_hit_at)
            VALUES (?, ?, ?, 0, NULL)
            ON CONFLICT(cache_key) DO UPDATE SET updated_at = excluded.updated_at
            """,
            (cache_key, now, now),
        )
        # Delete old files if they exist (in case of override)
        conn.execute(
            "DELETE FROM cache_files WHERE cache_key = ?",
            (cache_key,),
        )
        # Insert files
        conn.executemany(
            """
            INSERT INTO cache_files (cache_key, relative_path, compressed_content, size_bytes)
            VALUES (?, ?, ?, ?)
            """,
            [
                (cache_key, rel_path, compressed, size_bytes)
                for rel_path, compressed, size_bytes in files_to_store
            ],
        )
        conn.commit()

        append_cache_event(
            run_dir,
            CacheEvent(
                event_type="store",
                atlas_job_id=record.atlas_job_id,
                cache_key=cache_key,
                timestamp=utc_now_iso(),
                calculation_backend=calculation_backend,
            ),
        )
        return db_path
    except Exception as exc:
        append_cache_event(
            run_dir,
            CacheEvent(
                event_type="skip",
                atlas_job_id=record.atlas_job_id,
                cache_key=cache_key,
                timestamp=utc_now_iso(),
                calculation_backend=calculation_backend,
                details={"error": f"store_failed: {exc}"},
            ),
        )
        return None
    finally:
        conn.close()
