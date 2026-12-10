"""
SQLite database layer for storing document scan history, risk scores,
image paths, and full JSON forensic reports.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "database", "forensics.db")


def _get_connection() -> sqlite3.Connection:
    """Return a SQLite connection with Row factory enabled."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the scans table if it does not already exist."""
    with _get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                requested_doc_type TEXT NOT NULL,
                detected_doc_type TEXT NOT NULL,
                risk_score REAL NOT NULL,
                verdict TEXT NOT NULL,
                original_image_path TEXT NOT NULL,
                annotated_image_path TEXT NOT NULL,
                ela_image_path TEXT NOT NULL,
                report_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_scan(
    filename: str,
    requested_doc_type: str,
    detected_doc_type: str,
    risk_score: float,
    verdict: str,
    original_image_path: str,
    annotated_image_path: str,
    ela_image_path: str,
    report: Dict[str, Any],
) -> int:
    """Persist a completed forensic scan and return its new row ID."""
    init_db()
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    report_json = json.dumps(report, ensure_ascii=False)

    with _get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO scans (
                filename,
                requested_doc_type,
                detected_doc_type,
                risk_score,
                verdict,
                original_image_path,
                annotated_image_path,
                ela_image_path,
                report_json,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                filename,
                requested_doc_type,
                detected_doc_type,
                float(risk_score),
                verdict,
                original_image_path,
                annotated_image_path,
                ela_image_path,
                report_json,
                created_at,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_scan(scan_id: int) -> Optional[Dict[str, Any]]:
    """Fetch a single scan record by ID, including parsed report JSON."""
    init_db()
    with _get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM scans WHERE id = ?", (scan_id,)
        ).fetchone()

    if row is None:
        return None

    record = dict(row)
    try:
        record["report"] = json.loads(record["report_json"])
    except json.JSONDecodeError:
        record["report"] = {}
    return record


def get_history(limit: int = 50) -> List[Dict[str, Any]]:
    """Return recent scan summaries ordered newest-first."""
    init_db()
    with _get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, filename, requested_doc_type, detected_doc_type,
                   risk_score, verdict, original_image_path,
                   annotated_image_path, ela_image_path, created_at
            FROM scans
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]
