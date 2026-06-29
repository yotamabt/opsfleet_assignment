"""
Golden Knowledge Store — PostgreSQL full-text search over (question, SQL, report) trios.

Questions are indexed as tsvector (English stemming + stop-word removal). Retrieval
uses plainto_tsquery + ts_rank_cd — no external embedding API required.

Flow
----
After each successful analytics turn → store_trio() persists the trio; PostgreSQL
computes the tsvector automatically via a GENERATED ALWAYS column.

At SQL generation time → retrieve_similar() runs a full-text query and returns the
top-K ranked trios as few-shot examples for SQL generation.

The knowledge base grows automatically with every manager interaction.
"""

import logging
import os
from contextlib import contextmanager
from typing import Dict, Generator, List, Optional

import psycopg2
import psycopg2.extras

logger = logging.getLogger(__name__)

_DEFAULT_DSN = "postgresql://opsfleet:opsfleet_secret@localhost:5432/opsfleet"

_DDL = """
CREATE TABLE IF NOT EXISTS golden_knowledge (
    id           UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    question     TEXT        NOT NULL,
    sql_query    TEXT        NOT NULL,
    report       TEXT        NOT NULL,
    question_tsv tsvector    GENERATED ALWAYS AS (to_tsvector('english', question)) STORED,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS gk_tsv_idx ON golden_knowledge USING GIN (question_tsv);
"""


class GoldenKnowledgeStore:
    def __init__(self, dsn: Optional[str] = None) -> None:
        self.dsn = dsn or os.getenv("DATABASE_URL", _DEFAULT_DSN)
        try:
            with self._conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(_DDL)
        except Exception:
            logger.exception("golden knowledge store init failed — feature disabled")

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

    def store_trio(self, question: str, sql: str, report: str) -> None:
        """Persist the trio. PostgreSQL computes the tsvector automatically."""
        try:
            with self._conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO golden_knowledge (question, sql_query, report)
                        VALUES (%s, %s, %s)
                        """,
                        (question, sql, report[:2000]),
                    )
            logger.info("golden knowledge trio stored")
        except Exception:
            logger.exception("failed to store golden knowledge trio")

    def retrieve_similar(self, question: str, k: int = 3) -> List[Dict]:
        """
        Return up to k trios whose question best matches the query text,
        ranked by ts_rank_cd. Returns [] if nothing matches or on error.
        """
        try:
            with self._conn() as conn:
                with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                    cur.execute(
                        """
                        SELECT question, sql_query,
                               ts_rank_cd(question_tsv, query) AS similarity
                        FROM   golden_knowledge,
                               plainto_tsquery('english', %s) query
                        WHERE  question_tsv @@ query
                        ORDER  BY similarity DESC
                        LIMIT  %s
                        """,
                        (question, k),
                    )
                    rows = cur.fetchall()
            logger.info(
                "golden knowledge retrieved",
                extra={"matches": len(rows), "question_len": len(question)},
            )
            return [dict(r) for r in rows]
        except Exception:
            logger.exception("golden knowledge retrieval failed")
            return []


def format_golden_context(trios: List[Dict]) -> str:
    """Format retrieved trios as few-shot examples for the SQL generation prompt."""
    if not trios:
        return ""
    parts = ["# Similar past queries — use as SQL reference:\n"]
    for t in trios:
        parts.append(f'**Q:** "{t["question"]}"')
        parts.append(f"**SQL:**\n```sql\n{t['sql_query']}\n```")
        parts.append("---")
    return "\n".join(parts) + "\n\n"
