"""
Integration tests for ReportsStore (PostgreSQL).

Skipped automatically when DATABASE_URL is not set.
Run against the docker-compose postgres:

    docker compose up -d postgres
    DATABASE_URL=postgresql://opsfleet:opsfleet_secret@localhost:5432/opsfleet \
        pytest tests/test_store.py -v
"""

import os
from datetime import datetime, timezone

import pytest

from reports.store import ReportsStore


pytestmark = pytest.mark.skipif(
    not os.getenv("DATABASE_URL"),
    reason="DATABASE_URL not set — skipping PostgreSQL integration tests",
)


# ------------------------------------------------------------------ #
#  Save & List                                                         #
# ------------------------------------------------------------------ #

class TestSaveAndList:
    def test_save_returns_uuid(self, store, test_user):
        rid = store.save_report(test_user, "Test Report", "Content here")
        assert len(rid) == 36  # UUID format

    def test_listed_report_matches_saved(self, store, test_user):
        store.save_report(test_user, "Revenue Q4", "Report body", question="What is Q4 revenue?")
        reports = store.list_reports(test_user)
        titles = [r["title"] for r in reports]
        assert "Revenue Q4" in titles

    def test_list_respects_user_isolation(self, store, test_user):
        """Reports from other users must not appear in this user's list."""
        other_user = test_user + "_other"
        store.save_report(other_user, "Other User Report", "Secret content")
        reports = store.list_reports(test_user)
        titles = [r["title"] for r in reports]
        assert "Other User Report" not in titles

    def test_list_ordered_newest_first(self, store, test_user):
        store.save_report(test_user, "Old Report", "...")
        store.save_report(test_user, "New Report", "...")
        reports = store.list_reports(test_user, limit=2)
        assert reports[0]["title"] == "New Report"

    def test_list_limit_respected(self, store, test_user):
        for i in range(5):
            store.save_report(test_user, f"Report {i}", "...")
        reports = store.list_reports(test_user, limit=3)
        assert len(reports) <= 3


# ------------------------------------------------------------------ #
#  Find (search + date filter)                                         #
# ------------------------------------------------------------------ #

class TestFind:
    def test_find_by_search_term_in_title(self, store, test_user):
        store.save_report(test_user, "Acme Customer Analysis", "Detailed body", question="Acme?")
        results = store.find_reports(test_user, search_term="Acme")
        assert any("Acme" in r["title"] for r in results)

    def test_find_by_search_term_no_match_returns_empty(self, store, test_user):
        results = store.find_reports(test_user, search_term="xyzzy_no_such_term_12345")
        assert results == []

    def test_find_today_returns_recent_report(self, store, test_user):
        store.save_report(test_user, "Today's Report", "Fresh data")
        results = store.find_reports(test_user, date_filter="today")
        assert any("Today's Report" == r["title"] for r in results)

    def test_find_is_case_insensitive(self, store, test_user):
        store.save_report(test_user, "REVENUE SUMMARY", "Upper case title")
        results = store.find_reports(test_user, search_term="revenue")
        assert any("REVENUE" in r["title"] for r in results)


# ------------------------------------------------------------------ #
#  Delete                                                              #
# ------------------------------------------------------------------ #

class TestDelete:
    def test_delete_removes_report(self, store, test_user):
        rid = store.save_report(test_user, "To Delete", "Bye")
        deleted = store.delete_reports([rid], test_user)
        assert deleted == 1
        remaining = store.list_reports(test_user)
        ids = [r["id"] for r in remaining]
        assert rid not in ids

    def test_delete_returns_correct_count(self, store, test_user):
        ids = [
            store.save_report(test_user, f"Batch {i}", "...")
            for i in range(3)
        ]
        deleted = store.delete_reports(ids, test_user)
        assert deleted == 3

    def test_delete_scoped_to_user(self, store, test_user):
        """A user cannot delete another user's reports."""
        other = test_user + "_other2"
        rid = store.save_report(other, "Protected Report", "Safe")
        deleted = store.delete_reports([rid], test_user)
        assert deleted == 0  # nothing deleted — wrong user

    def test_delete_empty_list_is_safe(self, store, test_user):
        deleted = store.delete_reports([], test_user)
        assert deleted == 0


# ------------------------------------------------------------------ #
#  User preferences                                                    #
# ------------------------------------------------------------------ #

class TestUserPreferences:
    def test_default_preferences_are_empty(self, store, test_user):
        prefs = store.get_preferences(test_user)
        assert prefs == {}

    def test_set_and_get_preferences(self, store, test_user):
        store.set_preferences(test_user, {"format": "bullet", "lang": "en"})
        prefs = store.get_preferences(test_user)
        assert prefs["format"] == "bullet"
        assert prefs["lang"] == "en"

    def test_update_preferences_overwrites(self, store, test_user):
        store.set_preferences(test_user, {"format": "table"})
        store.set_preferences(test_user, {"format": "bullet"})
        prefs = store.get_preferences(test_user)
        assert prefs["format"] == "bullet"
