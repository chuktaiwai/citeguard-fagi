"""Durable SQLite job state store for interrupt-and-resume Track 01 execution."""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


class DurableJobStore:
    """Persists every citation verification step so a killed run resumes without repeating completed items."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    total_items INTEGER NOT NULL,
                    completed_items INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS job_items (
                    job_id TEXT NOT NULL,
                    item_index INTEGER NOT NULL,
                    raw_input TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    result_json TEXT,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (job_id, item_index)
                );
                """
            )

    def create_or_resume_job(self, job_id: str, citations: List[str], metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        now = time.time()
        with self._connect() as conn:
            existing = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if existing:
                conn.execute("UPDATE jobs SET status = 'RUNNING', updated_at = ? WHERE job_id = ?", (now, job_id))
                return {"job_id": job_id, "resumed": True, "completed_items": existing["completed_items"], "total_items": existing["total_items"]}

            conn.execute(
                "INSERT INTO jobs (job_id, status, total_items, completed_items, created_at, updated_at, metadata_json) VALUES (?, 'RUNNING', ?, 0, ?, ?, ?)",
                (job_id, len(citations), now, now, json.dumps(metadata or {})),
            )
            for idx, raw in enumerate(citations):
                conn.execute(
                    "INSERT INTO job_items (job_id, item_index, raw_input, status, updated_at) VALUES (?, ?, ?, 'PENDING', ?)",
                    (job_id, idx, raw, now),
                )
            return {"job_id": job_id, "resumed": False, "completed_items": 0, "total_items": len(citations)}

    def get_pending_items(self, job_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT item_index, raw_input FROM job_items WHERE job_id = ? AND status != 'DONE' ORDER BY item_index ASC",
                (job_id,),
            ).fetchall()
            return [{"item_index": r["item_index"], "raw_input": r["raw_input"]} for r in rows]

    def save_item_result(self, job_id: str, item_index: int, result: Dict[str, Any]) -> None:
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "UPDATE job_items SET status = 'DONE', result_json = ?, updated_at = ? WHERE job_id = ? AND item_index = ?",
                (json.dumps(result, ensure_ascii=False), now, job_id, item_index),
            )
            done_cnt = conn.execute(
                "SELECT COUNT(*) AS c FROM job_items WHERE job_id = ? AND status = 'DONE'",
                (job_id,),
            ).fetchone()["c"]
            conn.execute(
                "UPDATE jobs SET completed_items = ?, updated_at = ? WHERE job_id = ?",
                (done_cnt, now, job_id),
            )

    def mark_job_status(self, job_id: str, status: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE jobs SET status = ?, updated_at = ? WHERE job_id = ?", (status, time.time(), job_id))

    def load_all_results(self, job_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT item_index, raw_input, status, result_json FROM job_items WHERE job_id = ? ORDER BY item_index ASC",
                (job_id,),
            ).fetchall()
            out = []
            for r in rows:
                if r["result_json"]:
                    out.append(json.loads(r["result_json"]))
                else:
                    out.append({"item_index": r["item_index"], "input": r["raw_input"], "status": r["status"]})
            return out

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return dict(row) if row else None
