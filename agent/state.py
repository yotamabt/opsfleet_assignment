from typing import List, Optional, TypedDict

from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    # Core conversation fields
    user_id: str
    question: str

    # Intent classification
    intent: str  # analytics | schema_info | list_reports | delete_reports | save_memory | general

    # SQL generation & execution
    sql_query: Optional[str]
    query_result: Optional[List[dict]]
    query_error: Optional[str]       # "EMPTY_RESULT" is a sentinel value
    retry_count: int

    # Output
    report: Optional[str]
    response: Optional[str]

    # High-stakes confirmation flow (REQ-3)
    confirmation_required: bool
    pending_action: Optional[dict]

    # Conversation history (in-session; loaded from DB at session start)
    messages: List[BaseMessage]

    # Per-manager persistent context injected into every prompt
    manager_context: Optional[str]
