"""
Integration tests for ManagerMemoryStore.

Requires a live PostgreSQL instance (DATABASE_URL env var).
Run inside the Docker container:
    docker compose run --rm --no-deps app python -m pytest tests/test_memory.py -v
"""

import os
import uuid

import pytest

from reports.memory import ManagerMemoryStore, compile_manager_context


# ------------------------------------------------------------------ #
#  Fixtures                                                            #
# ------------------------------------------------------------------ #

def _pg_available() -> bool:
    return bool(os.getenv("DATABASE_URL"))


@pytest.fixture(scope="module")
def mem():
    if not _pg_available():
        pytest.skip("DATABASE_URL not set")
    return ManagerMemoryStore()


@pytest.fixture
def uid() -> str:
    return f"mem_test_{uuid.uuid4().hex[:8]}"


# ------------------------------------------------------------------ #
#  load / init                                                         #
# ------------------------------------------------------------------ #

class TestLoad:
    def test_first_load_returns_blank_record(self, mem, uid):
        record = mem.load(uid)
        assert record["user_id"] == uid
        assert record["directives"] == []
        assert record["conversation_history"] == []
        assert record["learned_context"] == ""
        assert record["preferences"] == {}

    def test_second_load_returns_same_row(self, mem, uid):
        mem.load(uid)
        record = mem.load(uid)
        assert record["user_id"] == uid

    def test_load_creates_only_one_row(self, mem, uid):
        mem.load(uid)
        mem.load(uid)
        mem.load(uid)
        record = mem.load(uid)
        assert record["directives"] == []


# ------------------------------------------------------------------ #
#  save_directive - append semantics                                   #
# ------------------------------------------------------------------ #

class TestSaveDirective:
    def test_first_directive_is_stored(self, mem, uid):
        mem.load(uid)
        mem.save_directive(uid, "Always show percentages")
        record = mem.load(uid)
        assert "Always show percentages" in record["directives"]

    def test_second_directive_appends_not_overwrites(self, mem, uid):
        mem.load(uid)
        mem.save_directive(uid, "Focus on Q4 data")
        mem.save_directive(uid, "Include YoY comparisons")
        record = mem.load(uid)
        assert "Focus on Q4 data" in record["directives"]
        assert "Include YoY comparisons" in record["directives"]
        assert len(record["directives"]) == 2

    def test_duplicate_directive_is_not_added(self, mem, uid):
        mem.load(uid)
        mem.save_directive(uid, "Show tables")
        mem.save_directive(uid, "Show tables")
        record = mem.load(uid)
        assert record["directives"].count("Show tables") == 1

    def test_many_directives_accumulate(self, mem, uid):
        mem.load(uid)
        directives = [f"directive_{i}" for i in range(10)]
        for d in directives:
            mem.save_directive(uid, d)
        record = mem.load(uid)
        for d in directives:
            assert d in record["directives"]

    def test_directives_capped_at_max(self, mem, uid):
        from reports.memory import _MAX_DIRECTIVES
        mem.load(uid)
        for i in range(_MAX_DIRECTIVES + 5):
            mem.save_directive(uid, f"directive_{i:03d}")
        record = mem.load(uid)
        assert len(record["directives"]) == _MAX_DIRECTIVES

    def test_save_directive_does_not_wipe_other_columns(self, mem, uid):
        mem.load(uid)
        mem.save_conversation_history(uid, [{"role": "user", "content": "hello"}])
        mem.save_directive(uid, "Some rule")
        record = mem.load(uid)
        assert record["conversation_history"] == [{"role": "user", "content": "hello"}]


# ------------------------------------------------------------------ #
#  save_conversation_history                                           #
# ------------------------------------------------------------------ #

class TestSaveConversationHistory:
    def test_history_is_persisted(self, mem, uid):
        mem.load(uid)
        turns = [
            {"role": "user", "content": "What is revenue?"},
            {"role": "assistant", "content": "Revenue is $1M."},
        ]
        mem.save_conversation_history(uid, turns)
        record = mem.load(uid)
        assert record["conversation_history"] == turns

    def test_history_is_replaced_with_full_list(self, mem, uid):
        mem.load(uid)
        mem.save_conversation_history(uid, [{"role": "user", "content": "q1"}])
        mem.save_conversation_history(uid, [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
        ])
        record = mem.load(uid)
        assert len(record["conversation_history"]) == 2

    def test_history_is_trimmed_to_max(self, mem, uid):
        from reports.memory import _MAX_HISTORY
        mem.load(uid)
        turns = [{"role": "user", "content": f"msg_{i}"} for i in range(_MAX_HISTORY + 10)]
        mem.save_conversation_history(uid, turns)
        record = mem.load(uid)
        assert len(record["conversation_history"]) == _MAX_HISTORY

    def test_history_does_not_wipe_directives(self, mem, uid):
        mem.load(uid)
        mem.save_directive(uid, "Remember this")
        mem.save_conversation_history(uid, [{"role": "user", "content": "hello"}])
        record = mem.load(uid)
        assert "Remember this" in record["directives"]


# ------------------------------------------------------------------ #
#  update_learned_context                                              #
# ------------------------------------------------------------------ #

class TestUpdateLearnedContext:
    def test_learned_context_is_saved(self, mem, uid):
        mem.load(uid)
        mem.update_learned_context(uid, "Prefers tables and YoY comparisons.")
        record = mem.load(uid)
        assert record["learned_context"] == "Prefers tables and YoY comparisons."

    def test_learned_context_is_replaced(self, mem, uid):
        mem.load(uid)
        mem.update_learned_context(uid, "First version.")
        mem.update_learned_context(uid, "Updated version with more detail.")
        record = mem.load(uid)
        assert record["learned_context"] == "Updated version with more detail."

    def test_update_does_not_wipe_directives(self, mem, uid):
        mem.load(uid)
        mem.save_directive(uid, "Keep this")
        mem.update_learned_context(uid, "Some learned text.")
        record = mem.load(uid)
        assert "Keep this" in record["directives"]


# ------------------------------------------------------------------ #
#  compile_manager_context                                             #
# ------------------------------------------------------------------ #

class TestCompileManagerContext:
    def test_empty_memory_returns_empty_string(self):
        record = {"preferences": {}, "directives": [], "learned_context": ""}
        assert compile_manager_context(record) == ""

    def test_directives_appear_in_context(self):
        record = {"preferences": {}, "directives": ["Show tables", "Always YoY"], "learned_context": ""}
        ctx = compile_manager_context(record)
        assert "Show tables" in ctx
        assert "Always YoY" in ctx

    def test_learned_context_appears(self):
        record = {"preferences": {}, "directives": [], "learned_context": "Likes concise summaries."}
        ctx = compile_manager_context(record)
        assert "Likes concise summaries." in ctx

    def test_format_preference_appears(self):
        record = {"preferences": {"format": "table"}, "directives": [], "learned_context": ""}
        ctx = compile_manager_context(record)
        assert "table" in ctx

    def test_full_record_compiles_all_sections(self):
        record = {
            "preferences": {"format": "bullet"},
            "directives": ["Always show percentages"],
            "learned_context": "Prefers UK market focus.",
        }
        ctx = compile_manager_context(record)
        assert "bullet" in ctx
        assert "Always show percentages" in ctx
        assert "UK market" in ctx
