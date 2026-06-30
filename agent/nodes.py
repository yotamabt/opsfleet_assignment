"""
LangGraph node implementations.

Implemented requirements
------------------------
REQ-2  Safety & PII Masking  →  mask_pii()
REQ-3  High-Stakes Oversight  →  plan_deletion()  (CLI completes the flow)
REQ-5  Resilience             →  execute_sql() + correct_sql() retry loop
"""

import logging
import math
import os
import re
from typing import Any, Dict, List, Optional

import pandas as pd
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from agent.llm import get_llm
from agent.prompts import (
    DEFAULT_PERSONA,
    EXTRACT_DIRECTIVE_PROMPT,
    INTENT_CLASSIFICATION_PROMPT,
    REPORT_GENERATION_PROMPT,
    SCHEMA_INFO_PROMPT,
    SQL_CORRECTION_PROMPT,
    SQL_GENERATION_PROMPT,
)
from agent.schema import COLUMN_MAP, VALID_TABLE_NAMES, get_schema_context
from agent.state import AgentState
from bq_client import BigQueryRunner
from reports.knowledge import GoldenKnowledgeStore, format_golden_context
from reports.store import ReportsStore, parse_deletion_criteria

logger = logging.getLogger(__name__)


def _content(resp) -> str:
    """Extract plain text from an LLM response.

    Newer Gemini models return AIMessage.content as a list of content blocks
    rather than a plain string. This normalises both formats.
    """
    c = resp.content
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts = []
        for part in c:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                parts.append(part.get("text", ""))
        return "".join(parts)
    return str(c)


# ------------------------------------------------------------------ #
#  PII detection                                                       #
# ------------------------------------------------------------------ #

_PII_COLUMN_NAMES = {
    "email", "phone", "phone_number", "mobile", "cell_phone",
    "first_name", "last_name", "full_name", "street_address",
    "address", "ssn", "social_security_number",
}
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", re.I)
_PHONE_RE = re.compile(r"(\+?1[\s.\-]?)?(\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]?\d{4})")


# ------------------------------------------------------------------ #
#  Helpers                                                             #
# ------------------------------------------------------------------ #

def _clean_sql(raw: str) -> str:
    """Strip markdown fences that models sometimes wrap around SQL."""
    raw = re.sub(r"^```(?:sql)?\s*", "", raw.strip(), flags=re.I)
    raw = re.sub(r"\s*```$", "", raw)
    return raw.strip().rstrip(";")


def _safe_val(val: Any) -> Any:
    if val is None:
        return None
    if hasattr(val, "isoformat"):
        return val.isoformat()
    if isinstance(val, float) and math.isnan(val):
        return None
    return val


def _history_text(messages: List[BaseMessage], max_turns: int = 4) -> str:
    """Format the last N turns as a readable block for prompt injection."""
    if not messages:
        return ""
    lines = []
    for m in messages[-(max_turns * 2):]:
        if isinstance(m, HumanMessage):
            lines.append(f"User: {m.content[:400]}")
        elif isinstance(m, AIMessage):
            lines.append(f"Assistant: {m.content[:400]}")
    if not lines:
        return ""
    return "\nConversation so far:\n" + "\n".join(lines) + "\n"


_FATAL_SUBSTRINGS = (
    "default credentials",
    "credentials were not found",
    "could not automatically determine",
    "permission denied",
    "access denied",
    "billing",
    "quota exceeded",
    "project was not found",
    "invalid project id",
)


def _is_fatal_error(msg: str) -> bool:
    low = msg.lower()
    return any(s in low for s in _FATAL_SUBSTRINGS)


def _strip_extract_clauses(sql: str) -> str:
    """Replace EXTRACT(part FROM ...) with a placeholder.

    BigQuery's EXTRACT syntax contains the keyword FROM, which confuses
    any regex that scans for table references by looking for FROM.
    """
    return re.sub(r'EXTRACT\s*\(\s*\w+\s+FROM\b', 'EXTRACT_SENTINEL(', sql, flags=re.IGNORECASE)


def _validate_table_refs(sql: str) -> Optional[str]:
    """Return an error string if the SQL references an unknown backtick-quoted table.

    Strategy: only examine backtick-quoted references. The prompt instructs the
    LLM to always use fully-qualified backtick names, so hallucinated tables
    will appear as `project.dataset.made_up_table`. CTE names, subquery
    aliases, and EXTRACT expressions are never backtick-quoted, so they
    cannot produce false positives here.
    """
    sql = _strip_extract_clauses(sql)

    # Match one or more backtick-quoted segments after FROM/JOIN.
    # Handles both `` `p.d.table` `` and `` `p.d`.`table` `` split formats.
    raw_refs = re.findall(
        r'(?:FROM|JOIN)\s+(`[^`]+`(?:\s*\.\s*`[^`]+`)*)',
        sql, re.IGNORECASE,
    )
    found: list[str] = []
    for ref in raw_refs:
        # Strip backticks and collapse whitespace around dots.
        normalized = re.sub(r'`([^`]*)`', r'\1', ref)
        normalized = re.sub(r'\s*\.\s*', '.', normalized).strip().lower()
        # Only validate fully-qualified 3-part names (project.dataset.table).
        # Partial paths like "project.dataset" (2 parts) arise when the LLM
        # splits the backtick quoting and our regex only catches the first
        # segment. Flagging them produces false positives; skip them instead.
        if normalized.count('.') == 2:
            found.append(normalized)

    valid_lower = {v.lower() for v in VALID_TABLE_NAMES}
    unknown = list({t for t in found if t not in valid_lower})
    if not unknown:
        return None
    valid_list = ", ".join(f"`{t}`" for t in sorted(VALID_TABLE_NAMES))
    return (
        f"The following table(s) do not exist: {', '.join(unknown)}. "
        f"The only valid tables are: {valid_list}"
    )


# SQL keywords that can appear immediately after a table name (not an alias).
_SQL_KEYWORDS = frozenset({
    "where", "on", "and", "or", "not", "in", "is", "null", "between", "like",
    "limit", "offset", "order", "group", "by", "having", "select", "from",
    "join", "inner", "left", "right", "outer", "cross", "full", "as", "with",
    "case", "when", "then", "else", "end", "set", "distinct", "union", "except",
    "intersect", "using", "natural",
})


def _validate_column_refs(sql: str) -> Optional[str]:
    """Return an error string if the SQL uses alias.column where column does not exist.

    Only runs when COLUMN_MAP has been populated by a successful BigQuery schema
    fetch. Silently skips when the map is empty (hardcoded-fallback path).
    """
    if not COLUMN_MAP:
        return None

    sql = _strip_extract_clauses(sql)

    # Build alias → short_table_name from FROM/JOIN clauses.
    alias_map: dict[str, str] = {}
    for m in re.finditer(
        r'(?:FROM|JOIN)\s+`?[^`\s,()\n]*\.([^`\s,()\n]+)`?(?:\s+(?:AS\s+)?(\w+))?',
        sql, re.IGNORECASE,
    ):
        short_table = m.group(1).lower()
        alias = (m.group(2) or short_table).lower()
        if alias in _SQL_KEYWORDS:
            alias = short_table
        if short_table in COLUMN_MAP:
            alias_map[alias] = short_table

    if not alias_map:
        return None

    # Union of all valid columns across the tables used in this query.
    referenced_tables = set(alias_map.values())
    all_valid_cols: set[str] = set()
    for t in referenced_tables:
        all_valid_cols |= COLUMN_MAP.get(t, set())

    errors: list[str] = []

    # Check alias.column references (e.g. o.revenue).
    for m in re.finditer(r'\b(\w+)\.(\w+)\b', sql):
        alias = m.group(1).lower()
        col = m.group(2).lower()
        if alias not in alias_map:
            continue
        table = alias_map[alias]
        if col not in COLUMN_MAP[table]:
            errors.append(f"`{alias}.{col}` (no column `{col}` in `{table}`)")

    # Check bare column names inside aggregate function calls
    # (e.g. SUM(order_items), COUNT(revenue)).  These are the most common
    # hallucination site when the LLM confuses a table name with a column.
    _AGG_RE = re.compile(
        r'\b(?:SUM|COUNT|AVG|MIN|MAX|STDDEV|VARIANCE|COUNTIF|ARRAY_AGG|STRING_AGG)'
        r'\s*\(\s*(?:DISTINCT\s+)?([a-zA-Z_]\w*)\s*\)',
        re.IGNORECASE,
    )
    for m in _AGG_RE.finditer(sql):
        col = m.group(1).lower()
        if col in _SQL_KEYWORDS or col == "*":
            continue
        if col not in all_valid_cols:
            errors.append(f"`{col}` (not a column in any referenced table)")

    if not errors:
        return None

    sample = errors[:3]
    suffix = f" (and {len(errors) - 3} more)" if len(errors) > 3 else ""
    return (
        f"Invalid column reference(s): {', '.join(sample)}{suffix}. "
        "Use only the columns listed in the schema provided."
    )


def _tabulate(rows: List[dict], max_rows: int = 30) -> str:
    if not rows:
        return "(no data)"
    sample = rows[:max_rows]
    cols = list(sample[0].keys())
    header = " | ".join(cols)
    sep = "-" * min(len(header), 120)
    lines = [header, sep]
    for row in sample:
        lines.append(" | ".join(str(row.get(c, "")) for c in cols))
    if len(rows) > max_rows:
        lines.append(f"… ({len(rows) - max_rows} more rows not shown)")
    return "\n".join(lines)


# ------------------------------------------------------------------ #
#  Nodes                                                               #
# ------------------------------------------------------------------ #

def classify_intent(state: AgentState) -> dict:
    prompt = INTENT_CLASSIFICATION_PROMPT.format(
        history=_history_text(state.get("messages") or []),
        message=state["question"],
    )
    resp = get_llm().invoke([HumanMessage(content=prompt)])
    intent = _content(resp).strip().lower().strip('"').strip("'")
    valid = {"analytics", "schema_info", "list_reports", "delete_reports", "save_memory", "save_report", "general"}
    if intent not in valid:
        intent = "general"
    logger.info("intent classified", extra={"node": "classify_intent", "intent": intent})
    return {"intent": intent, "retry_count": 0, "query_error": None}


def generate_sql(state: AgentState) -> dict:
    trios = GoldenKnowledgeStore().retrieve_similar(state["question"])
    golden = format_golden_context(trios)

    ctx = (state.get("manager_context") or "").strip()
    prompt = SQL_GENERATION_PROMPT.format(
        schema_context=get_schema_context(),
        manager_context=f"\n{ctx}\n" if ctx else "",
        golden_knowledge=golden,
        question=state["question"],
    )
    resp = get_llm().invoke([HumanMessage(content=prompt)])
    sql = _clean_sql(_content(resp))
    logger.info(
        "SQL generated",
        extra={"node": "generate_sql", "sql_len": len(sql), "golden_matches": len(trios)},
    )
    return {"sql_query": sql, "query_error": None}


def execute_sql(state: AgentState) -> dict:
    """
    REQ-5: catches BigQuery errors and tags them so correct_sql can
    attempt self-correction up to 3 times.
    """
    # Pre-flight: reject hallucinated table or column names before hitting BigQuery.
    preflight = _validate_table_refs(state["sql_query"]) or _validate_column_refs(state["sql_query"])
    if preflight:
        logger.warning("pre-flight SQL validation failed", extra={"node": "execute_sql", "error": preflight})
        return {"query_error": preflight, "query_result": None}

    project_id = os.getenv("GCP_PROJECT_ID")
    try:
        runner = BigQueryRunner(project_id=project_id)
        df = runner.execute_query(state["sql_query"])

        if df.empty:
            logger.info("query returned 0 rows", extra={"node": "execute_sql"})
            return {
                "query_error": "EMPTY_RESULT",
                "query_result": None,
                "response": (
                    "The query ran successfully but returned no results. "
                    "The criteria you specified may not match any records in the dataset."
                ),
            }

        rows = [
            {col: _safe_val(val) for col, val in row.items()}
            for _, row in df.iterrows()
        ]
        logger.info(
            "query succeeded",
            extra={"node": "execute_sql", "row_count": len(rows)},
        )
        return {"query_result": rows, "query_error": None}

    except Exception as exc:
        msg = str(exc)
        logger.warning(
            "SQL execution failed",
            extra={
                "node": "execute_sql",
                "retry_count": state["retry_count"] + 1,
                "error_type": type(exc).__name__,
            },
        )
        tagged = f"FATAL: {msg}" if _is_fatal_error(msg) else msg
        return {"query_error": tagged, "query_result": None}


def correct_sql(state: AgentState) -> dict:
    """
    REQ-5: sends error back to the LLM for self-correction.
    retry_count is incremented here; route_retry enforces the cap.
    """
    new_count = state["retry_count"] + 1
    prompt = SQL_CORRECTION_PROMPT.format(
        schema_context=get_schema_context(),
        question=state["question"],
        sql_query=state["sql_query"],
        error=state["query_error"],
    )
    resp = get_llm().invoke([HumanMessage(content=prompt)])
    corrected = _clean_sql(_content(resp))
    logger.info(
        "SQL corrected",
        extra={"node": "correct_sql", "retry_count": new_count},
    )
    # Do NOT reset query_error here - the last error must survive into
    # generate_error_response if route_retry decides to give up.
    # execute_sql clears it on the next successful run.
    return {"sql_query": corrected, "retry_count": new_count}


def mask_pii(state: AgentState) -> dict:
    """
    REQ-2: two-pass PII removal before the report generator sees the data.
    Pass 1 - column name blocklist.
    Pass 2 - regex scan of every string value for emails and phone numbers.
    """
    rows = state.get("query_result") or []
    if not rows:
        return {}

    redaction_count = 0
    masked: List[dict] = []
    for row in rows:
        clean: dict = {}
        for col, val in row.items():
            if col.lower() in _PII_COLUMN_NAMES:
                clean[col] = "[REDACTED]"
                redaction_count += 1
            elif isinstance(val, str):
                new_val = _EMAIL_RE.sub("[EMAIL REDACTED]", val)
                new_val = _PHONE_RE.sub("[PHONE REDACTED]", new_val)
                if new_val != val:
                    redaction_count += 1
                clean[col] = new_val
            else:
                clean[col] = val
        masked.append(clean)

    logger.info(
        "PII masking applied",
        extra={"node": "mask_pii", "row_count": len(masked), "redaction_count": redaction_count},
    )
    return {"query_result": masked}


def generate_report(state: AgentState) -> dict:
    rows = state.get("query_result") or []
    store = ReportsStore()

    # Default format hint. Manager directives in manager_context take precedence
    # because they are injected as explicit instructions earlier in the prompt.
    format_pref = "Use a mix of prose, tables, and bullet points as appropriate."

    persona = os.getenv("AGENT_PERSONA", DEFAULT_PERSONA)

    ctx = (state.get("manager_context") or "").strip()
    prompt = REPORT_GENERATION_PROMPT.format(
        persona_instructions=persona,
        manager_context=f"\n{ctx}\n" if ctx else "",
        question=state["question"],
        row_count=len(rows),
        data_preview=_tabulate(rows),
        format_preference=format_pref,
        sql_query=state["sql_query"],
    )
    resp = get_llm().invoke([HumanMessage(content=prompt)])
    report = _content(resp).strip()

    title = state["question"][:80] + ("…" if len(state["question"]) > 80 else "")
    store.save_report(
        user_id=state["user_id"],
        title=title,
        content=report,
        sql_query=state["sql_query"],
        question=state["question"],
    )
    logger.info("report generated and saved", extra={"node": "generate_report"})

    # Store the (question, SQL, report) trio in the golden knowledge base so
    # future similar questions benefit from this interaction as a few-shot example.
    GoldenKnowledgeStore().store_trio(
        question=state["question"],
        sql=state["sql_query"],
        report=report,
    )

    return {"report": report, "response": report}


def get_schema_info(state: AgentState) -> dict:
    prompt = SCHEMA_INFO_PROMPT.format(
        schema_context=get_schema_context(),
        question=state["question"],
    )
    resp = get_llm().invoke([HumanMessage(content=prompt)])
    return {"response": _content(resp).strip()}


def list_saved_reports(state: AgentState) -> dict:
    store = ReportsStore()
    reports = store.list_reports(state["user_id"])
    if not reports:
        return {"response": "You have no saved reports yet. Ask me a data question and I'll generate one!"}

    lines = ["**Your saved reports:**\n"]
    for i, r in enumerate(reports, 1):
        ts = r["created_at"][:19].replace("T", " ")
        lines.append(f"{i}. [{ts}] {r['title']}")
    return {"response": "\n".join(lines)}


def plan_deletion(state: AgentState) -> dict:
    """
    REQ-3: High-Stakes Oversight - identifies matching reports then halts.
    The CLI handles yes/no and calls ReportsStore.delete_reports().
    """
    criteria = parse_deletion_criteria(state["question"])
    store = ReportsStore()
    matches = store.find_reports(
        user_id=state["user_id"],
        search_term=criteria["search_term"],
        date_filter=criteria["date_filter"],
    )

    if not matches:
        return {
            "response": "No reports found matching your criteria. Nothing to delete.",
            "confirmation_required": False,
        }

    report_list = "\n".join(
        f"  • [{r['created_at'][:10]}] {r['title']}" for r in matches
    )
    msg = (
        f"I found **{len(matches)} report(s)** that match your request:\n\n"
        f"{report_list}\n\n"
        f"⚠️  This action is **irreversible**.\n"
        f"Type **yes** to confirm deletion or **no** to cancel."
    )
    logger.warning(
        "deletion requested",
        extra={"node": "plan_deletion", "count": len(matches), "user_id": state["user_id"]},
    )
    return {
        "response": msg,
        "confirmation_required": True,
        "pending_action": {
            "type": "delete_reports",
            "report_ids": [r["id"] for r in matches],
            "count": len(matches),
            "user_id": state["user_id"],
        },
    }


def generate_error_response(state: AgentState) -> dict:
    err = state.get("query_error") or "unknown"
    count = state["retry_count"]
    logger.error(
        "query failed",
        extra={"node": "generate_error_response", "retry_count": count, "fatal": count == 0},
    )

    if count == 0:
        # Fatal error - SQL correction was never attempted.
        clean_err = err.removeprefix("FATAL:").strip()
        hint = ""
        low = clean_err.lower()
        if "credentials" in low or "default credentials" in low:
            hint = (
                "\n\n**Fix:** Authenticate with GCP before running the agent:\n"
                "```\ngcloud auth application-default login\n```\n"
                "Or set `GOOGLE_APPLICATION_CREDENTIALS=/path/to/key.json` in your `.env`."
            )
        elif "permission" in low or "access denied" in low:
            hint = "\n\n**Fix:** Ensure your GCP account has `roles/bigquery.dataViewer` on the project."
        elif "billing" in low:
            hint = "\n\n**Fix:** Enable billing on your GCP project."
        elif "project" in low:
            hint = "\n\n**Fix:** Check that `GCP_PROJECT_ID` in your `.env` is correct."
        return {"response": f"Could not reach BigQuery:\n\n`{clean_err}`{hint}"}

    return {
        "response": (
            f"I attempted to generate a valid query {count} time(s) "
            "but was unable to produce correct SQL for your question. "
            "Could you rephrase or add more detail?\n\n"
            f"Last error: `{err}`"
        )
    }


def save_manager_directive(state: AgentState) -> dict:
    """save_memory intent - extract the directive, persist it, confirm to the user."""
    from reports.memory import ManagerMemoryStore

    prompt = EXTRACT_DIRECTIVE_PROMPT.format(message=state["question"])
    resp = get_llm().invoke([HumanMessage(content=prompt)])
    directive = _content(resp).strip().strip('"').strip("'")

    store = ManagerMemoryStore()
    store.save_directive(state["user_id"], directive)
    logger.info("directive saved", extra={"node": "save_manager_directive", "user_id": state["user_id"]})

    return {"response": f"Got it - I'll remember:\n\n> {directive}\n\nThis is now part of your profile and will influence all future reports."}


def handle_save_report(state: AgentState) -> dict:
    """save_report intent - reports are auto-saved after every analytics turn; confirm that."""
    return {
        "response": (
            "Every analysis is saved to your report library automatically - "
            "you don't need to do anything extra.\n\n"
            "You can review your saved reports at any time by asking:\n"
            '- *"List my reports"* - see all saved reports\n'
            '- *"Show reports about revenue"* - search by topic\n'
            '- *"Delete my reports from today"* - remove reports'
        )
    }


def generate_direct_response(state: AgentState) -> dict:
    manager_context = state.get("manager_context") or ""
    context_block = f"\n\n{manager_context}" if manager_context else ""
    msgs: List[BaseMessage] = [
        SystemMessage(
            content=(
                "You are a helpful retail data assistant."
                f"{context_block}\n\n"
                "Answer follow-up questions using the conversation history above. "
                "If the user asks about their preferences, directives, or what you remember about them, "
                "summarise the relevant sections from the manager context above. "
                "If asked to show a previous SQL query, find it in the history and display it. "
                "If the question isn't data-related, be friendly but note you specialise "
                "in retail analytics (sales, customers, products, orders)."
            )
        )
    ]
    msgs.extend(state.get("messages") or [])
    msgs.append(HumanMessage(content=state["question"]))
    resp = get_llm().invoke(msgs)
    return {"response": _content(resp).strip()}


# ------------------------------------------------------------------ #
#  Routing functions                                                   #
# ------------------------------------------------------------------ #

def route_intent(state: AgentState) -> str:
    return state["intent"]


def route_sql_result(state: AgentState) -> str:
    err = state.get("query_error")
    if err is None:
        return "success"
    if err == "EMPTY_RESULT":
        return "empty"
    if isinstance(err, str) and err.startswith("FATAL:"):
        return "fatal"
    return "error"


def route_retry(state: AgentState) -> str:
    return "retry" if state["retry_count"] < 3 else "give_up"
