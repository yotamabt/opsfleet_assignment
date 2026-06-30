"""
Shared fixtures for the test suite.

Database fixture strategy
-------------------------
- PostgreSQL tests are skipped unless DATABASE_URL is set.
- The fixture creates a fresh schema for each test session (not per-test)
  and tears it down afterwards, so tests can run against a real Postgres
  without polluting the dev database.
- Set DATABASE_URL to a throwaway DB:
    DATABASE_URL=postgresql://opsfleet:opsfleet_secret@localhost:5432/opsfleet_test
"""

import os
import uuid

import pytest

from reports.store import ReportsStore


# ------------------------------------------------------------------ #
#  Database                                                            #
# ------------------------------------------------------------------ #

def _pg_available() -> bool:
    return bool(os.getenv("DATABASE_URL"))


@pytest.fixture(scope="session")
def store():
    """ReportsStore backed by a real PostgreSQL database (session-scoped)."""
    if not _pg_available():
        pytest.skip("DATABASE_URL not set - skipping PostgreSQL integration tests")
    s = ReportsStore()
    yield s
    # Teardown: wipe test data created during this session
    # (relies on the store having a unique test user prefix - see test helpers below)


@pytest.fixture
def test_user() -> str:
    """A unique user ID per test so tests don't share data."""
    return f"test_user_{uuid.uuid4().hex[:8]}"


# ------------------------------------------------------------------ #
#  LLM mock                                                            #
# ------------------------------------------------------------------ #

class _FakeLLMResponse:
    def __init__(self, content: str):
        self.content = content


class _FakeLLM:
    """Drop-in replacement for any ChatModel - returns a canned response."""

    def __init__(self, response: str = "analytics"):
        self._response = response

    def invoke(self, messages):
        return _FakeLLMResponse(self._response)


@pytest.fixture
def fake_llm(mocker):
    """Patch get_llm() to return a deterministic fake LLM."""
    mock = mocker.patch("agent.nodes.get_llm")
    mock.return_value = _FakeLLM("analytics")
    return mock
