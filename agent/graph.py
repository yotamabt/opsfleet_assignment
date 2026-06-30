from langgraph.graph import END, START, StateGraph

from agent.nodes import (
    classify_intent,
    correct_sql,
    execute_sql,
    generate_direct_response,
    generate_error_response,
    generate_report,
    generate_sql,
    get_schema_info,
    handle_save_report,
    list_saved_reports,
    mask_pii,
    plan_deletion,
    route_intent,
    route_retry,
    route_sql_result,
    save_manager_directive,
)
from agent.state import AgentState


def build_graph():
    g = StateGraph(AgentState)

    # ── Nodes ──────────────────────────────────────────────────────── #
    g.add_node("classify_intent", classify_intent)
    g.add_node("generate_sql", generate_sql)
    g.add_node("execute_sql", execute_sql)
    g.add_node("correct_sql", correct_sql)
    g.add_node("mask_pii", mask_pii)
    g.add_node("generate_report", generate_report)
    g.add_node("get_schema_info", get_schema_info)
    g.add_node("list_saved_reports", list_saved_reports)
    g.add_node("plan_deletion", plan_deletion)
    g.add_node("generate_error_response", generate_error_response)
    g.add_node("generate_direct_response", generate_direct_response)
    g.add_node("save_manager_directive", save_manager_directive)
    g.add_node("handle_save_report", handle_save_report)

    # ── Entry ──────────────────────────────────────────────────────── #
    g.add_edge(START, "classify_intent")

    # ── Intent routing ─────────────────────────────────────────────── #
    g.add_conditional_edges(
        "classify_intent",
        route_intent,
        {
            "analytics": "generate_sql",
            "schema_info": "get_schema_info",
            "list_reports": "list_saved_reports",
            "delete_reports": "plan_deletion",
            "save_memory": "save_manager_directive",
            "save_report": "handle_save_report",
            "general": "generate_direct_response",
        },
    )

    # ── Analytics path ─────────────────────────────────────────────── #
    g.add_edge("generate_sql", "execute_sql")

    g.add_conditional_edges(
        "execute_sql",
        route_sql_result,
        {
            "success": "mask_pii",
            "error": "correct_sql",
            "empty": END,                      # response already written in execute_sql
            "fatal": "generate_error_response", # auth/IAM/billing - no point retrying
        },
    )

    # Self-correction retry loop
    g.add_conditional_edges(
        "correct_sql",
        route_retry,
        {
            "retry": "execute_sql",
            "give_up": "generate_error_response",
        },
    )

    g.add_edge("mask_pii", "generate_report")

    # ── Terminal edges ─────────────────────────────────────────────── #
    for node in (
        "generate_report",
        "get_schema_info",
        "list_saved_reports",
        "plan_deletion",
        "generate_error_response",
        "generate_direct_response",
        "save_manager_directive",
        "handle_save_report",
    ):
        g.add_edge(node, END)

    return g.compile()
