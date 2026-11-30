"""JSON logging tests. No files are written; output stays on stdout."""

import json
import logging
import sys

from src.logging_config import JSONFormatter, setup_logger


def _record(message: str = "Prediction generated") -> logging.LogRecord:
    return logging.LogRecord(
        name="mp190-api",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=message,
        args=(),
        exc_info=None,
    )


def test_formatter_emits_one_json_object_with_core_fields():
    payload = json.loads(JSONFormatter().format(_record()))
    assert payload["level"] == "INFO"
    assert payload["logger"] == "mp190-api"
    assert payload["message"] == "Prediction generated"
    assert "timestamp" in payload
    assert "\n" not in JSONFormatter().format(_record())


def test_formatter_keeps_prediction_fields_and_drops_secrets():
    record = _record()
    record.extra_fields = {
        "event": "prediction",
        "model_version": "2.0",
        "prediction": 48.9,
        "station_zone": "Central",
        "day_type": "weekday",
        "status": "success",
        "password": "do-not-log",
        "email": "student@example.com",
    }
    payload = json.loads(JSONFormatter().format(record))
    assert payload["event"] == "prediction"
    assert payload["station_zone"] == "Central"
    assert payload["prediction"] == 48.9
    assert "password" not in payload
    assert "email" not in payload


def test_setup_logger_writes_to_stdout_and_not_a_second_handler():
    logger = setup_logger("mp190-ops-test")
    assert len(logger.handlers) == 1
    handler = logger.handlers[0]
    assert isinstance(handler, logging.StreamHandler)
    assert handler.stream is sys.stdout
    assert isinstance(handler.formatter, JSONFormatter)
    setup_logger("mp190-ops-test")
    assert len(logger.handlers) == 1
