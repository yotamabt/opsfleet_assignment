"""
Structured JSON file logging — zero terminal output.

The Rich CLI owns stdout/stderr entirely. All agent internals (node
timings, SQL, retries, PII redaction counts) are written to
logs/agent.log as newline-delimited JSON for offline analysis or
shipping to Cloud Logging / ELK.
"""

import json
import logging
from pathlib import Path


class _JsonFormatter(logging.Formatter):
    """Emit one JSON object per log record."""

    _EXTRA_KEYS = (
        "node", "user_id", "run_id",
        "latency_ms", "row_count", "retry_count",
        "intent", "error_type",
    )

    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        for key in self._EXTRA_KEYS:
            val = record.__dict__.get(key)
            if val is not None:
                payload[key] = val
        return json.dumps(payload, default=str)


def configure_logging(log_dir: str = "logs", level: int = logging.INFO) -> None:
    """
    Route all Python logging to a JSON file.
    Call once at startup before importing agent modules.
    """
    Path(log_dir).mkdir(exist_ok=True)
    log_path = Path(log_dir) / "agent.log"

    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(_JsonFormatter())

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    root.addHandler(handler)

    # Mute chatty third-party loggers at WARNING unless DEBUG mode is on
    if level > logging.DEBUG:
        for name in ("httpx", "httpcore", "google", "urllib3", "grpc"):
            logging.getLogger(name).setLevel(logging.WARNING)
