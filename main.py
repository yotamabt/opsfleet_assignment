"""
Retail Data Analysis Chat Assistant - CLI entry point.

Prototype implements:
    REQ-2  Safety & PII Masking
    REQ-3  High-Stakes Oversight (confirmation flow for deletions)
    REQ-5  Resilience & Graceful Error Handling

Logging is fully decoupled from the chat UI:
    - All agent logs go to logs/agent.log (JSON, one record per line)
    - The terminal shows only Rich-rendered chat output
"""

import logging
import os
import sys
from typing import Dict, List

from dotenv import load_dotenv
from langchain_core.messages import AIMessage as LCAi
from langchain_core.messages import HumanMessage as LCHuman

load_dotenv()

# Configure file-based logging BEFORE importing any agent module
# so every logger gets the file handler from the start.
from logging_config import configure_logging

configure_logging(
    log_dir="logs",
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
)

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

console = Console()
logger = logging.getLogger(__name__)

WELCOME = """
# Retail Data Analysis Assistant

Ask any question about sales, customers, products, or orders.

**Examples:**
- "What are the top 10 products by revenue?"
- "Show monthly order counts for 2023"
- "Which age group spends the most?"
- "What tables do you have access to?"
- "Show my saved reports"
- "Delete all my reports from today"
- "Remember that I always want year-over-year comparisons"

Type **exit** to quit.
"""

_INITIAL_STATE = {
    "user_id": "",
    "question": "",
    "intent": "",
    "sql_query": None,
    "query_result": None,
    "query_error": None,
    "retry_count": 0,
    "report": None,
    "response": None,
    "confirmation_required": False,
    "pending_action": None,
    "messages": [],
    "manager_context": "",
}


# ------------------------------------------------------------------ #
#  Conversation history serialisation                                  #
# ------------------------------------------------------------------ #

def _messages_to_dicts(messages: list) -> List[Dict]:
    result = []
    for m in messages:
        if isinstance(m, LCHuman):
            result.append({"role": "user", "content": m.content})
        elif isinstance(m, LCAi):
            result.append({"role": "assistant", "content": m.content})
    return result


def _dicts_to_messages(turns: List[Dict]) -> list:
    result = []
    for t in turns:
        if t.get("role") == "user":
            result.append(LCHuman(content=t["content"]))
        elif t.get("role") == "assistant":
            result.append(LCAi(content=t["content"]))
    return result


# ------------------------------------------------------------------ #
#  Preference learning (runs after analytics turns)                    #
# ------------------------------------------------------------------ #

def _learn_preferences(user_id: str, question: str, report: str,
                        history: list, current_context: str) -> str:
    """Call the LLM to update the manager's preference profile, then persist it."""
    from agent.llm import get_llm
    from agent.nodes import _content
    from agent.prompts import LEARN_PREFERENCES_PROMPT
    from reports.memory import ManagerMemoryStore

    history_dicts = _messages_to_dicts(history)
    history_preview = "\n".join(
        f"{t['role'].capitalize()}: {t['content'][:200]}"
        for t in history_dicts[-6:]
    )
    prompt = LEARN_PREFERENCES_PROMPT.format(
        current_profile=current_context or "(no profile yet)",
        question=question,
        report_preview=report[:600],
        history_preview=history_preview or "(none)",
    )
    try:
        resp = get_llm().invoke([LCHuman(content=prompt)])
        new_context = _content(resp).strip()
        ManagerMemoryStore().update_learned_context(user_id, new_context)
        logger.info("preference profile updated", extra={"user_id": user_id})
        return new_context
    except Exception:
        logger.exception("preference learning failed")
        return current_context


# ------------------------------------------------------------------ #
#  CLI helpers                                                         #
# ------------------------------------------------------------------ #

def _print_response(text: str) -> None:
    console.print()
    console.print(
        Panel(Markdown(text), title="[bold green]Assistant[/bold green]", border_style="green")
    )


def _handle_confirmation(user_input: str, session: dict) -> None:
    from reports.store import ReportsStore

    action = session["pending_action"]
    if user_input.strip().lower() in ("yes", "y", "confirm", "delete"):
        store = ReportsStore()
        deleted = store.delete_reports(action["report_ids"], action["user_id"])
        _print_response(f"Deleted **{deleted}** report(s) successfully.")
    else:
        _print_response("Deletion cancelled. Your reports are safe.")

    session["awaiting_confirmation"] = False
    session["pending_action"] = None


def _check_env() -> bool:
    missing = []
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    if provider == "gemini" and not os.getenv("GOOGLE_API_KEY"):
        missing.append("GOOGLE_API_KEY")
    if not os.getenv("GCP_PROJECT_ID"):
        missing.append("GCP_PROJECT_ID")
    if not os.getenv("DATABASE_URL"):
        missing.append("DATABASE_URL")
    if missing:
        console.print(
            f"[red]Missing environment variables: {', '.join(missing)}[/red]\n"
            "Copy [bold].env.example[/bold] to [bold].env[/bold] and fill in the values."
        )
        return False
    return True


# ------------------------------------------------------------------ #
#  Main loop                                                           #
# ------------------------------------------------------------------ #

def main() -> None:
    if not _check_env():
        sys.exit(1)

    from agent.graph import build_graph
    from reports.memory import ManagerMemoryStore, compile_manager_context

    console.print(Panel(Markdown(WELCOME), title="Welcome", border_style="blue"))
    user_id = Prompt.ask("Your name (used for personalisation)", default="manager")

    # Load persistent memory for this manager.
    mem_store = ManagerMemoryStore()
    memory = mem_store.load(user_id)
    manager_context = compile_manager_context(memory)

    # Restore conversation history from the last session.
    saved_history = _dicts_to_messages(memory.get("conversation_history") or [])

    returning = bool(saved_history)
    greeting = f"Welcome back, [bold]{user_id}[/bold]!" if returning else f"Hello, [bold]{user_id}[/bold]!"
    if manager_context:
        console.print(f"\n{greeting} I remember your preferences. Logs → [dim]logs/agent.log[/dim].\n")
    else:
        console.print(f"\n{greeting} Logs are written to [dim]logs/agent.log[/dim].\n")

    graph = build_graph()
    session: dict = {
        "awaiting_confirmation": False,
        "pending_action": None,
        "history": saved_history,
        "manager_context": manager_context,
    }

    while True:
        try:
            user_input = Prompt.ask("[bold blue]You[/bold blue]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit", "bye", "q"):
            console.print("[dim]Goodbye![/dim]")
            break

        # ── Confirmation gate (REQ-3) ─────────────────────────────── #
        if session["awaiting_confirmation"]:
            _handle_confirmation(user_input, session)
            continue

        # ── Run agent graph ───────────────────────────────────────── #
        with console.status("[dim]Thinking…[/dim]", spinner="dots"):
            try:
                state = {
                    **_INITIAL_STATE,
                    "user_id": user_id,
                    "question": user_input,
                    "messages": session["history"][-10:],
                    "manager_context": session["manager_context"],
                }
                result = graph.invoke(state)
            except Exception as exc:
                logger.exception("Unhandled agent error")
                _print_response(
                    f"An unexpected error occurred. Please try again.\n\n`{exc}`"
                )
                continue

        response = result.get("response") or result.get("report") or "I couldn't process that request."
        _print_response(response)

        # Accumulate in-memory history (SQL embedded so follow-ups can reference it).
        session["history"].append(LCHuman(content=user_input))
        sql = result.get("sql_query")
        ai_content = f"[SQL: `{sql}`]\n\n{response}" if sql and result.get("report") else response
        session["history"].append(LCAi(content=ai_content))

        # Persist conversation history to DB after every turn.
        mem_store.save_conversation_history(user_id, _messages_to_dicts(session["history"]))

        # After an analytics turn: learn preferences and refresh context.
        if result.get("report"):
            with console.status("[dim]Updating your preference profile…[/dim]", spinner="dots"):
                session["manager_context"] = _learn_preferences(
                    user_id=user_id,
                    question=user_input,
                    report=result["report"],
                    history=session["history"],
                    current_context=session["manager_context"],
                )

        # After a save_memory turn: reload context so it's active immediately.
        if result.get("intent") == "save_memory" or (
            result.get("response", "").startswith("Got it")
        ):
            memory = mem_store.load(user_id)
            session["manager_context"] = compile_manager_context(memory)

        if result.get("confirmation_required"):
            session["awaiting_confirmation"] = True
            session["pending_action"] = result.get("pending_action")


if __name__ == "__main__":
    main()
