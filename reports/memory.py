"""
Per-manager persistent memory - PostgreSQL backend.

Schema
------
manager_memory
    user_id              TEXT PRIMARY KEY
    preferences          JSONB   - structured prefs  {format: "table"|"bullet"|"mixed"}
    directives           JSONB   - explicit instructions the manager asked to be remembered
    conversation_history JSONB   - last N turns as [{role, content}]
    learned_context      TEXT    - free-text paragraph inferred from interactions
    updated_at           TIMESTAMPTZ
"""

import json
import logging
import os
from contextlib import contextmanager
from typing import Any, Dict, Generator, List, Optional

import psycopg2
import psycopg2.extras

logger = logging.getLogger(__name__)

_DEFAULT_DSN = "postgresql://opsfleet:opsfleet_secret@localhost:5432/opsfleet"

_DDL = """
CREATE TABLE IF NOT EXISTS manager_memory (
    user_id              TEXT        PRIMARY KEY,
    preferences          JSONB       NOT NULL DEFAULT '{}'::jsonb,
    directives           JSONB       NOT NULL DEFAULT '[]'::jsonb,
    conversation_history JSONB       NOT NULL DEFAULT '[]'::jsonb,
    learned_context      TEXT        NOT NULL DEFAULT '',
    updated_at           TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""

_MAX_DIRECTIVES = 30
_MAX_HISTORY = 20


class ManagerMemoryStore:
    def __init__(self, dsn: Optional[str] = None) -> None:
        self.dsn = dsn or os.getenv("DATABASE_URL", _DEFAULT_DSN)
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(_DDL)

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

    # ------------------------------------------------------------------ #
    #  Load / init                                                         #
    # ------------------------------------------------------------------ #

    def load(self, user_id: str) -> Dict[str, Any]:
        """Return the full memory record, creating a blank row on first visit."""
        with self._conn() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(
                    "SELECT * FROM manager_memory WHERE user_id = %s",
                    (user_id,),
                )
                row = cur.fetchone()
            if row:
                return _deserialize(dict(row))
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO manager_memory (user_id) VALUES (%s) ON CONFLICT DO NOTHING",
                    (user_id,),
                )
        return _blank(user_id)

    # ------------------------------------------------------------------ #
    #  Writes                                                              #
    # ------------------------------------------------------------------ #

    def save_directive(self, user_id: str, directive: str) -> None:
        """Atomically append a directive if not already present, cap at _MAX_DIRECTIVES."""
        d_json = json.dumps([directive])
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO manager_memory (user_id, directives)
                    VALUES (%s, %s::jsonb)
                    ON CONFLICT (user_id) DO UPDATE
                        SET directives = CASE
                                WHEN manager_memory.directives @> %s::jsonb
                                THEN manager_memory.directives
                                ELSE (
                                    SELECT jsonb_agg(elem ORDER BY n)
                                    FROM (
                                        SELECT elem, ROW_NUMBER() OVER () AS n
                                        FROM jsonb_array_elements(
                                            manager_memory.directives || %s::jsonb
                                        ) AS elem
                                    ) sub
                                    WHERE n > GREATEST(
                                        jsonb_array_length(
                                            manager_memory.directives || %s::jsonb
                                        ) - %s, 0
                                    )
                                )
                            END,
                            updated_at = NOW()
                    """,
                    (user_id, d_json, d_json, d_json, d_json, _MAX_DIRECTIVES),
                )

    def save_conversation_history(self, user_id: str, turns: List[Dict]) -> None:
        """Persist the last _MAX_HISTORY turns ({role, content} dicts)."""
        kept = turns[-_MAX_HISTORY:]
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO manager_memory (user_id, conversation_history)
                       VALUES (%s, %s::jsonb)
                       ON CONFLICT (user_id) DO UPDATE
                       SET conversation_history = EXCLUDED.conversation_history,
                           updated_at = NOW()""",
                    (user_id, json.dumps(kept)),
                )

    def update_learned_context(self, user_id: str, text: str) -> None:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO manager_memory (user_id, learned_context)
                       VALUES (%s, %s)
                       ON CONFLICT (user_id) DO UPDATE
                       SET learned_context = EXCLUDED.learned_context,
                           updated_at = NOW()""",
                    (user_id, text),
                )


# ------------------------------------------------------------------ #
#  Helpers                                                             #
# ------------------------------------------------------------------ #

def _blank(user_id: str) -> Dict[str, Any]:
    return {
        "user_id": user_id,
        "preferences": {},
        "directives": [],
        "conversation_history": [],
        "learned_context": "",
    }


def _deserialize(row: Dict[str, Any]) -> Dict[str, Any]:
    for key in ("preferences", "directives", "conversation_history"):
        val = row.get(key)
        if isinstance(val, str):
            try:
                row[key] = json.loads(val)
            except Exception:
                row[key] = [] if key != "preferences" else {}
    return row


def compile_manager_context(memory: Dict[str, Any]) -> str:
    """Build the context block injected into every prompt for this manager."""
    parts: List[str] = []

    prefs = memory.get("preferences") or {}
    if prefs.get("format"):
        parts.append(f"Preferred output format: {prefs['format']}")

    directives = memory.get("directives") or []
    if directives:
        bullet_list = "\n".join(f"  • {d}" for d in directives)
        parts.append(f"Manager's explicit instructions:\n{bullet_list}")

    learned = (memory.get("learned_context") or "").strip()
    if learned:
        parts.append(f"Inferred preferences:\n{learned}")

    if not parts:
        return ""
    return "Manager profile:\n" + "\n\n".join(parts)
