"""
Unit tests for PII masking (REQ-2).

These tests are fully self-contained — no LLM, no BigQuery, no database.
They validate the mask_pii() node directly by calling it with crafted state.
"""

import pytest

from agent.nodes import mask_pii, _EMAIL_RE, _PHONE_RE, _PII_COLUMN_NAMES


# ------------------------------------------------------------------ #
#  Helpers                                                             #
# ------------------------------------------------------------------ #

def _state(rows):
    return {"query_result": rows}


# ------------------------------------------------------------------ #
#  Column-name blocklist                                               #
# ------------------------------------------------------------------ #

class TestColumnNameRedaction:
    def test_email_column_is_redacted(self):
        result = mask_pii(_state([{"email": "alice@example.com", "revenue": 1000}]))
        assert result["query_result"][0]["email"] == "[REDACTED]"
        assert result["query_result"][0]["revenue"] == 1000

    def test_first_name_is_redacted(self):
        result = mask_pii(_state([{"first_name": "Alice", "age": 30}]))
        assert result["query_result"][0]["first_name"] == "[REDACTED]"
        assert result["query_result"][0]["age"] == 30

    def test_last_name_is_redacted(self):
        result = mask_pii(_state([{"last_name": "Smith", "city": "NYC"}]))
        assert result["query_result"][0]["last_name"] == "[REDACTED]"

    def test_phone_number_column_is_redacted(self):
        result = mask_pii(_state([{"phone_number": "555-123-4567", "orders": 5}]))
        assert result["query_result"][0]["phone_number"] == "[REDACTED]"

    def test_street_address_is_redacted(self):
        result = mask_pii(_state([{"street_address": "123 Main St", "zip": "10001"}]))
        assert result["query_result"][0]["street_address"] == "[REDACTED]"

    def test_all_pii_columns_covered(self):
        """Every column in the PII blocklist should be redacted."""
        row = {col: f"value_of_{col}" for col in _PII_COLUMN_NAMES}
        result = mask_pii(_state([row]))
        for col in _PII_COLUMN_NAMES:
            assert result["query_result"][0][col] == "[REDACTED]", f"{col} not redacted"

    def test_case_insensitive_column_match(self):
        """Column names like EMAIL, Email, eMaIl should all match."""
        for col_name in ("EMAIL", "Email", "eMaIl"):
            result = mask_pii(_state([{col_name: "x@y.com"}]))
            assert result["query_result"][0][col_name] == "[REDACTED]", f"{col_name} not matched"

    def test_non_pii_columns_pass_through(self):
        row = {"product_name": "Widget", "revenue": 9999.99, "category": "Outdoor"}
        result = mask_pii(_state([row]))
        assert result["query_result"][0] == row


# ------------------------------------------------------------------ #
#  Value-level regex detection                                         #
# ------------------------------------------------------------------ #

class TestValueLevelRegexRedaction:
    def test_email_in_generic_column_is_redacted(self):
        """An email embedded in a 'notes' column should be caught by regex."""
        result = mask_pii(_state([{"notes": "Contact me at bob@corp.com for details"}]))
        assert "[EMAIL REDACTED]" in result["query_result"][0]["notes"]
        assert "bob@corp.com" not in result["query_result"][0]["notes"]

    def test_phone_in_generic_column_is_redacted(self):
        result = mask_pii(_state([{"description": "Call 555-867-5309 for support"}]))
        assert "[PHONE REDACTED]" in result["query_result"][0]["description"]
        assert "555-867-5309" not in result["query_result"][0]["description"]

    def test_non_string_values_are_unchanged(self):
        """Numeric and None values must not be touched."""
        result = mask_pii(_state([{"revenue": 12345.67, "count": 10, "flag": None}]))
        assert result["query_result"][0]["revenue"] == 12345.67
        assert result["query_result"][0]["count"] == 10
        assert result["query_result"][0]["flag"] is None


# ------------------------------------------------------------------ #
#  Edge cases                                                          #
# ------------------------------------------------------------------ #

class TestEdgeCases:
    def test_empty_result_is_a_no_op(self):
        """mask_pii on an empty list should return an empty dict update."""
        result = mask_pii({"query_result": []})
        assert result == {}

    def test_none_result_is_a_no_op(self):
        result = mask_pii({"query_result": None})
        assert result == {}

    def test_multiple_rows_all_masked(self):
        rows = [
            {"email": f"user{i}@example.com", "spend": i * 100}
            for i in range(5)
        ]
        result = mask_pii(_state(rows))
        for row in result["query_result"]:
            assert row["email"] == "[REDACTED]"

    def test_mixed_pii_and_clean_row(self):
        row = {
            "email": "secret@email.com",
            "product": "Widget",
            "revenue": 500,
            "first_name": "Alice",
        }
        result = mask_pii(_state([row]))
        out = result["query_result"][0]
        assert out["email"] == "[REDACTED]"
        assert out["first_name"] == "[REDACTED]"
        assert out["product"] == "Widget"
        assert out["revenue"] == 500


# ------------------------------------------------------------------ #
#  Regex pattern unit tests (fast, no node invocation)                 #
# ------------------------------------------------------------------ #

class TestRegexPatterns:
    @pytest.mark.parametrize("email", [
        "user@example.com",
        "first.last+tag@sub.domain.org",
        "x@y.io",
    ])
    def test_email_pattern_matches(self, email):
        assert _EMAIL_RE.search(email) is not None

    @pytest.mark.parametrize("text", [
        "not an email",
        "missing@",
        "@nodomain",
    ])
    def test_email_pattern_does_not_false_positive(self, text):
        assert _EMAIL_RE.search(text) is None

    @pytest.mark.parametrize("phone", [
        "555-123-4567",
        "(555) 123 4567",
        "+1 555.123.4567",
        "5551234567",
    ])
    def test_phone_pattern_matches(self, phone):
        assert _PHONE_RE.search(phone) is not None
