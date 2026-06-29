"""
Unit tests for LangGraph routing functions, SQL validators, and parse_deletion_criteria.

No LLM, no database, no BigQuery — purely deterministic logic.
"""

import pytest

from agent.nodes import _validate_column_refs, _validate_table_refs, route_intent, route_retry, route_sql_result
from agent.schema import COLUMN_MAP
from reports.store import parse_deletion_criteria


# ------------------------------------------------------------------ #
#  route_intent                                                        #
# ------------------------------------------------------------------ #

class TestRouteIntent:
    @pytest.mark.parametrize("intent", [
        "analytics", "schema_info", "list_reports", "delete_reports", "general"
    ])
    def test_valid_intents_pass_through(self, intent):
        assert route_intent({"intent": intent}) == intent


# ------------------------------------------------------------------ #
#  route_sql_result                                                    #
# ------------------------------------------------------------------ #

class TestRouteSqlResult:
    def test_no_error_routes_to_success(self):
        assert route_sql_result({"query_error": None}) == "success"

    def test_empty_result_sentinel_routes_to_empty(self):
        assert route_sql_result({"query_error": "EMPTY_RESULT"}) == "empty"

    def test_real_error_routes_to_error(self):
        assert route_sql_result({"query_error": "Syntax error near SELECT"}) == "error"

    def test_sql_errors_route_to_error(self):
        for msg in ("400 Bad Request", "Table not found", "Unrecognized column name"):
            assert route_sql_result({"query_error": msg}) == "error"

    def test_fatal_credentials_routes_to_fatal(self):
        msg = "FATAL: Your default credentials were not found."
        assert route_sql_result({"query_error": msg}) == "fatal"

    def test_fatal_permission_denied_routes_to_fatal(self):
        assert route_sql_result({"query_error": "FATAL: Permission denied on project"}) == "fatal"

    def test_fatal_quota_routes_to_fatal(self):
        assert route_sql_result({"query_error": "FATAL: Quota exceeded"}) == "fatal"


# ------------------------------------------------------------------ #
#  route_retry                                                         #
# ------------------------------------------------------------------ #

class TestRouteRetry:
    @pytest.mark.parametrize("count", [0, 1, 2])
    def test_under_limit_retries(self, count):
        assert route_retry({"retry_count": count}) == "retry"

    @pytest.mark.parametrize("count", [3, 4, 100])
    def test_at_or_over_limit_gives_up(self, count):
        assert route_retry({"retry_count": count}) == "give_up"


# ------------------------------------------------------------------ #
#  _validate_table_refs                                                #
# ------------------------------------------------------------------ #

class TestValidateTableRefs:
    def test_valid_table_passes(self):
        sql = "SELECT * FROM `bigquery-public-data.thelook_ecommerce.orders` o"
        assert _validate_table_refs(sql) is None

    def test_hallucinated_backtick_table_is_caught(self):
        sql = "SELECT * FROM `bigquery-public-data.thelook_ecommerce.revenue_summary`"
        err = _validate_table_refs(sql)
        assert err is not None
        assert "revenue_summary" in err

    def test_valid_join_passes(self):
        sql = (
            "SELECT * FROM `bigquery-public-data.thelook_ecommerce.orders` o "
            "JOIN `bigquery-public-data.thelook_ecommerce.order_items` oi ON o.order_id = oi.order_id"
        )
        assert _validate_table_refs(sql) is None

    def test_cte_name_not_flagged(self):
        sql = (
            "WITH quarterly_revenue AS (SELECT 1) "
            "SELECT * FROM quarterly_revenue"
        )
        assert _validate_table_refs(sql) is None

    def test_extract_from_not_flagged(self):
        sql = (
            "SELECT EXTRACT(QUARTER FROM o.created_at) "
            "FROM `bigquery-public-data.thelook_ecommerce.orders` o"
        )
        assert _validate_table_refs(sql) is None

    def test_partial_path_not_flagged(self):
        # Two-segment "project.dataset" is a partial capture from split backtick
        # quoting — should be silently ignored, not flagged as a bad table.
        sql = "SELECT * FROM `bigquery-public-data.thelook_ecommerce`"
        assert _validate_table_refs(sql) is None


# ------------------------------------------------------------------ #
#  _validate_column_refs                                               #
# ------------------------------------------------------------------ #

class TestValidateColumnRefs:
    def setup_method(self):
        # Seed COLUMN_MAP with a minimal schema so tests don't need BigQuery.
        COLUMN_MAP.clear()
        COLUMN_MAP["orders"] = frozenset({"order_id", "user_id", "status", "created_at", "num_of_item"})
        COLUMN_MAP["order_items"] = frozenset({"id", "order_id", "user_id", "product_id", "sale_price", "status"})

    def teardown_method(self):
        COLUMN_MAP.clear()

    def test_valid_alias_column_passes(self):
        sql = (
            "SELECT o.order_id, oi.sale_price "
            "FROM `bigquery-public-data.thelook_ecommerce.orders` o "
            "JOIN `bigquery-public-data.thelook_ecommerce.order_items` oi ON o.order_id = oi.order_id"
        )
        assert _validate_column_refs(sql) is None

    def test_hallucinated_column_is_caught(self):
        sql = (
            "SELECT o.revenue "
            "FROM `bigquery-public-data.thelook_ecommerce.orders` o"
        )
        err = _validate_column_refs(sql)
        assert err is not None
        assert "revenue" in err

    def test_empty_column_map_skips_validation(self):
        COLUMN_MAP.clear()
        sql = "SELECT o.totally_made_up FROM `bigquery-public-data.thelook_ecommerce.orders` o"
        assert _validate_column_refs(sql) is None

    def test_bare_column_in_aggregate_is_caught(self):
        # SUM(order_items) — confusing table name with column name
        sql = (
            "SELECT SUM(order_items) "
            "FROM `bigquery-public-data.thelook_ecommerce.orders` o"
        )
        err = _validate_column_refs(sql)
        assert err is not None
        assert "order_items" in err

    def test_valid_bare_column_in_aggregate_passes(self):
        sql = (
            "SELECT SUM(sale_price) "
            "FROM `bigquery-public-data.thelook_ecommerce.order_items` oi"
        )
        assert _validate_column_refs(sql) is None


# ------------------------------------------------------------------ #
#  parse_deletion_criteria                                             #
# ------------------------------------------------------------------ #

class TestParseDeletionCriteria:
    def test_today_filter_detected(self):
        c = parse_deletion_criteria("Delete all my reports from today")
        assert c["date_filter"] == "today"

    def test_mentioning_keyword_extracts_search_term(self):
        c = parse_deletion_criteria("Delete all reports mentioning Client X")
        assert "client" in c["search_term"]

    def test_about_keyword_extracts_search_term(self):
        c = parse_deletion_criteria("Remove reports about revenue")
        assert c["search_term"] == "revenue"

    def test_combined_today_and_term(self):
        c = parse_deletion_criteria("Delete my reports from today about Q4")
        assert c["date_filter"] == "today"

    def test_no_criteria_returns_nones(self):
        c = parse_deletion_criteria("Delete all my reports")
        assert c["search_term"] is None
        assert c["date_filter"] is None

    def test_case_insensitive(self):
        c = parse_deletion_criteria("DELETE REPORTS FROM TODAY")
        assert c["date_filter"] == "today"
