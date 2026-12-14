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

from werkzeug.security import generate_password_hash

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "database", "forensics.db")

DEMO_USER_EMAIL = "demo@intellidoc.ai"
DEMO_USER_PASS = "Demo@123"
DEMO_USER_NAME = "Demo Evaluator"


def _get_connection() -> sqlite3.Connection:
    """Return a SQLite connection with Row factory enabled."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create tables, migrate existing schema safely, and seed the demo account."""
    with _get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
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

        # Safely migrate legacy scans table that lacks user_id
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(scans)").fetchall()
        }
        if "user_id" not in cols:
            conn.execute("ALTER TABLE scans ADD COLUMN user_id INTEGER")

        # Seed default demo account if not present
        existing_demo = conn.execute(
            "SELECT id FROM users WHERE LOWER(email) = LOWER(?)",
            (DEMO_USER_EMAIL,),
        ).fetchone()
        if existing_demo is None:
            conn.execute(
                """
                INSERT INTO users (full_name, email, password_hash)
                VALUES (?, ?, ?)
                """,
                (
                    DEMO_USER_NAME,
                    DEMO_USER_EMAIL,
                    generate_password_hash(DEMO_USER_PASS),
                ),
            )

        conn.commit()


def create_user(full_name: str, email: str, password_hash: str) -> int:
    """Insert a new user and return the created user ID."""
    init_db()
    normalized_email = email.strip().lower()
    with _get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO users (full_name, email, password_hash)
            VALUES (?, ?, ?)
            """,
            (full_name.strip(), normalized_email, password_hash),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    """Fetch a user record by email (case-insensitive)."""
    init_db()
    with _get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE LOWER(email) = LOWER(?)",
            (email.strip(),),
        ).fetchone()
    return dict(row) if row is not None else None


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    """Fetch a user record by ID."""
    init_db()
    with _get_connection() as conn:
        row = conn.execute(
            "SELECT id, full_name, email, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return dict(row) if row is not None else None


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
    user_id: Optional[int] = None,
) -> int:
    """Persist a completed forensic scan and return its new row ID."""
    init_db()
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    report_json = json.dumps(report, ensure_ascii=False)

    with _get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO scans (
                user_id,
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
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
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


def get_scan(
    scan_id: int, user_id: Optional[int] = None
) -> Optional[Dict[str, Any]]:
    """Fetch a single scan record by ID (optionally scoped to user_id)."""
    init_db()
    with _get_connection() as conn:
        if user_id is not None:
            row = conn.execute(
                "SELECT * FROM scans WHERE id = ? AND user_id = ?",
                (scan_id, user_id),
            ).fetchone()
        else:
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


def get_history(
    limit: int = 50, user_id: Optional[int] = None
) -> List[Dict[str, Any]]:
    """Return recent scan summaries ordered newest-first, scoped by user_id if given."""
    init_db()
    with _get_connection() as conn:
        if user_id is not None:
            rows = conn.execute(
                """
                SELECT id, user_id, filename, requested_doc_type, detected_doc_type,
                       risk_score, verdict, original_image_path,
                       annotated_image_path, ela_image_path, created_at
                FROM scans
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, user_id, filename, requested_doc_type, detected_doc_type,
                       risk_score, verdict, original_image_path,
                       annotated_image_path, ela_image_path, created_at
                FROM scans
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
    return [dict(row) for row in rows]
