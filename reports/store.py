"""
Saved Reports store - PostgreSQL backend.

Tables
------
reports           - auto-saved analyst reports per user
user_preferences  - per-user format preferences (JSONB)

Connection is taken from the DATABASE_URL environment variable.
Each public method opens a short-lived connection, commits, and closes,
which is appropriate for a CLI prototype. Production use should add a
connection pool (e.g. psycopg2.pool.ThreadedConnectionPool).
"""

import json
import os
import re
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Generator, List, Optional

import psycopg2
import psycopg2.extras


_DEFAULT_DSN = "postgresql://opsfleet:opsfleet_secret@localhost:5432/opsfleet"

_DDL = """
CREATE TABLE IF NOT EXISTS reports (
    id          UUID PRIMARY KEY,
    user_id     TEXT NOT NULL,
    title       TEXT NOT NULL,
    content     TEXT NOT NULL,
    sql_query   TEXT,
    question    TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_reports_user_created
    ON reports (user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS user_preferences (
    user_id     TEXT PRIMARY KEY,
    preferences JSONB NOT NULL DEFAULT '{}'::jsonb
);
"""


class ReportsStore:
    def __init__(self, dsn: Optional[str] = None) -> None:
        self.dsn = dsn or os.getenv("DATABASE_URL", _DEFAULT_DSN)
        self._init_db()

    # ---------------------------------------------------------------- #
    #  Internal helpers                                                  #
    # ---------------------------------------------------------------- #

    @contextmanager
    def _conn(self) -> Generator[psycopg2.extensions.connection, None, None]:
        conn = psycopg2.connect(self.dsn)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(_DDL)

    # ---------------------------------------------------------------- #
    #  Reports CRUD                                                      #
    # ---------------------------------------------------------------- #

    def save_report(
        self,
        user_id: str,
        title: str,
        content: str,
        sql_query: Optional[str] = None,
        question: Optional[str] = None,
    ) -> str:
        report_id = str(uuid.uuid4())
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO reports (id, user_id, title, content, sql_query, question)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (report_id, user_id, title, content, sql_query, question),
                )
        return report_id

    def list_reports(self, user_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT id, title, question,
                           created_at AT TIME ZONE 'UTC' AS created_at
                    FROM reports
                    WHERE user_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (user_id, limit),
                )
                rows = cur.fetchall()
        return [_row_to_dict(r) for r in rows]

    def find_reports(
        self,
        user_id: str,
        search_term: Optional[str] = None,
        date_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        sql = """
            SELECT id, title, question,
                   created_at AT TIME ZONE 'UTC' AS created_at
            FROM reports
            WHERE user_id = %s
        """
        params: list = [user_id]

        if search_term:
            sql += " AND (title ILIKE %s OR content ILIKE %s OR question ILIKE %s)"
            pattern = f"%{search_term}%"
            params.extend([pattern, pattern, pattern])

        if date_filter == "today":
            sql += " AND (created_at AT TIME ZONE 'UTC')::date = CURRENT_DATE"

        sql += " ORDER BY created_at DESC"

        with self._conn() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
        return [_row_to_dict(r) for r in rows]

    def delete_reports(self, report_ids: List[str], user_id: str) -> int:
        if not report_ids:
            return 0
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    DELETE FROM reports
                    WHERE id = ANY(%s::uuid[]) AND user_id = %s
                    """,
                    (report_ids, user_id),
                )
                return cur.rowcount

    # ---------------------------------------------------------------- #
    #  User preferences                                                  #
    # ---------------------------------------------------------------- #

    def get_preferences(self, user_id: str) -> Dict[str, Any]:
        with self._conn() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(
                    "SELECT preferences FROM user_preferences WHERE user_id = %s",
                    (user_id,),
                )
                row = cur.fetchone()
        return dict(row["preferences"]) if row else {}

    def set_preferences(self, user_id: str, preferences: Dict[str, Any]) -> None:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO user_preferences (user_id, preferences) VALUES (%s, %s)
                    ON CONFLICT (user_id) DO UPDATE SET preferences = EXCLUDED.preferences
                    """,
                    (user_id, json.dumps(preferences)),
                )


# ------------------------------------------------------------------ #
#  Helpers                                                             #
# ------------------------------------------------------------------ #

def _row_to_dict(row: Any) -> Dict[str, Any]:
    d = dict(row)
    # Normalise timestamps to ISO strings for consistent serialisation
    if "created_at" in d and hasattr(d["created_at"], "isoformat"):
        d["created_at"] = d["created_at"].isoformat()
    return d


def parse_deletion_criteria(question: str) -> Dict[str, Optional[str]]:
    """Extract deletion filters from free-text using fast regex - no LLM call."""
    q = question.lower()
    criteria: Dict[str, Optional[str]] = {"search_term": None, "date_filter": None}

    if re.search(r"\btoday\b", q):
        criteria["date_filter"] = "today"

    # Greedy capture of everything after the keyword until end-of-string or punctuation.
    # e.g. "mentioning Client X"  → "client x"
    #       "about revenue"       → "revenue"
    m = re.search(
        r"\b(?:mentioning|about|containing|regarding|client)\s+(.+?)(?:[.!?]|\s*$)",
        q,
    )
    if m:
        criteria["search_term"] = m.group(1).strip()

    return criteria
