from __future__ import annotations

import os
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


DEFAULT_DB_PATH = Path(os.getenv("GATEWAY_DB_PATH", "gateway_logs.db"))
_lock = threading.Lock()


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS request_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                prompt TEXT NOT NULL,
                generated_text TEXT NOT NULL,
                priority INTEGER NOT NULL,
                policy TEXT NOT NULL,
                batch_size INTEGER NOT NULL,
                max_tokens INTEGER NOT NULL,
                ttft_ms REAL NOT NULL,
                itl_ms REAL NOT NULL,
                total_latency_ms REAL NOT NULL,
                tokens_per_sec REAL NOT NULL,
                queue_wait_ms REAL NOT NULL,
                kv_cache_mb REAL NOT NULL,
                memory_pressure TEXT NOT NULL
            )
            """
        )


@contextmanager
def connect(db_path: Path | str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(Path(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def log_request(record: dict, db_path: Path | str = DEFAULT_DB_PATH) -> None:
    init_db(db_path)
    with _lock:
        with connect(db_path) as conn:
            conn.execute(
                """
                INSERT INTO request_logs (
                    prompt, generated_text, priority, policy, batch_size, max_tokens,
                    ttft_ms, itl_ms, total_latency_ms, tokens_per_sec, queue_wait_ms,
                    kv_cache_mb, memory_pressure
                ) VALUES (
                    :prompt, :generated_text, :priority, :policy, :batch_size, :max_tokens,
                    :ttft_ms, :itl_ms, :total_latency_ms, :tokens_per_sec, :queue_wait_ms,
                    :kv_cache_mb, :memory_pressure
                )
                """,
                record,
            )


def recent_logs(limit: int = 50, db_path: Path | str = DEFAULT_DB_PATH) -> list[dict]:
    init_db(db_path)
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM request_logs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]
