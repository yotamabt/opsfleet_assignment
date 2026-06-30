"""
Live schema fetcher.

Queries BigQuery once per process and caches:
  - SCHEMA_CONTEXT  - prompt string injected into SQL generation
  - COLUMN_MAP      - {short_table_name: frozenset[column_names]} for pre-flight validation
  - VALID_TABLE_NAMES - frozenset of fully-qualified table names

Falls back to the hardcoded SCHEMA_CONTEXT (and an empty COLUMN_MAP) if
BigQuery is unreachable at fetch time.
"""

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

_DATASET = "bigquery-public-data.thelook_ecommerce"
_KNOWN_TABLES = ["orders", "order_items", "products", "users"]

_SCHEMA_CACHE: Optional[str] = None

# Fully-qualified table names the SQL generator is allowed to reference.
VALID_TABLE_NAMES: frozenset[str] = frozenset(
    f"{_DATASET}.{t}" for t in _KNOWN_TABLES
)

# Populated on first successful fetch: short_name → frozenset of column names.
# Empty when BigQuery is unreachable (falls back to prompt-only defence).
COLUMN_MAP: dict[str, frozenset[str]] = {}


def get_schema_context() -> str:
    """Return a schema context string, fetching live column info from BigQuery if needed."""
    global _SCHEMA_CACHE
    if _SCHEMA_CACHE is not None:
        return _SCHEMA_CACHE

    project_id = os.getenv("GCP_PROJECT_ID")
    try:
        from bq_client import BigQueryRunner

        runner = BigQueryRunner(project_id=project_id, dataset_id=_DATASET)
        parts = [
            f"Database: {_DATASET}\n\n"
            "Tables (use ONLY these fully-qualified names with backticks - "
            "no other tables or columns exist):\n"
        ]
        for table in _KNOWN_TABLES:
            cols_info = runner.get_table_schema(table)
            cols = ", ".join(f"{c['name']} {c['type']}" for c in cols_info)
            parts.append(f"`{_DATASET}.{table}`\n  {cols}\n")
            COLUMN_MAP[table] = frozenset(c["name"].lower() for c in cols_info)
        _SCHEMA_CACHE = "\n".join(parts)
        logger.info(
            "live schema fetched from BigQuery",
            extra={"tables": _KNOWN_TABLES, "total_columns": sum(len(v) for v in COLUMN_MAP.values())},
        )
    except Exception as exc:
        logger.warning(
            "schema fetch failed - using hardcoded fallback, column validation disabled",
            extra={"error": str(exc)},
        )
        from agent.prompts import SCHEMA_CONTEXT
        _SCHEMA_CACHE = SCHEMA_CONTEXT
        # COLUMN_MAP stays empty: _validate_column_refs is a no-op without it.

    return _SCHEMA_CACHE
