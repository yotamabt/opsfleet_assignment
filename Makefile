.PHONY: test test-integration test-eval

# Fast unit tests — no Docker, no API keys required
test:
	pytest tests/test_pii.py tests/test_routing.py -v

# PostgreSQL integration tests (requires DATABASE_URL pointing to a live Postgres)
test-integration:
	pytest tests/test_store.py -v

# LLM-as-Judge evaluation (requires EVAL_MODE=true + all API keys)
test-eval:
	EVAL_MODE=true pytest tests/test_evaluation.py -v -s
