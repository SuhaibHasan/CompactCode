"""SQLite-backed telemetry for compression calls: logs tokens before/after
per block, and offers a summary reader over the logged data."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Optional

DEFAULT_DB_PATH = "optimizer_telemetry.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS compressions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    block_type TEXT NOT NULL,
    tokens_before INTEGER NOT NULL,
    tokens_after INTEGER NOT NULL,
    compression_ratio REAL NOT NULL
);
"""


def _connect(db_path: Optional[str]) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path or DEFAULT_DB_PATH)
    conn.execute(_SCHEMA)
    return conn


def log_compression(
    block_type: str,
    tokens_before: int,
    tokens_after: int,
    db_path: Optional[str] = None,
) -> None:
    ratio = (tokens_after / tokens_before) if tokens_before else 1.0
    conn = _connect(db_path)
    try:
        conn.execute(
            "INSERT INTO compressions "
            "(timestamp, block_type, tokens_before, tokens_after, compression_ratio) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                datetime.now(timezone.utc).isoformat(),
                block_type,
                tokens_before,
                tokens_after,
                ratio,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def read_telemetry_summary(db_path: Optional[str] = None) -> dict:
    conn = _connect(db_path)
    try:
        cur = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(tokens_before), 0), COALESCE(SUM(tokens_after), 0), "
            "COALESCE(AVG(compression_ratio), 0) FROM compressions"
        )
        count, total_before, total_after, avg_ratio = cur.fetchone()
    finally:
        conn.close()

    summary = {
        "num_compressions": count,
        "total_tokens_before": total_before,
        "total_tokens_after": total_after,
        "total_tokens_saved": total_before - total_after,
        "avg_reduction_pct": (1 - avg_ratio) * 100 if count else 0.0,
    }

    print(f"Compressions logged:   {summary['num_compressions']}")
    print(f"Total tokens before:   {summary['total_tokens_before']}")
    print(f"Total tokens after:    {summary['total_tokens_after']}")
    print(f"Total tokens saved:    {summary['total_tokens_saved']}")
    print(f"Average reduction:     {summary['avg_reduction_pct']:.1f}%")

    return summary
