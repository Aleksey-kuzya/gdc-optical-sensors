"""Tests for logger utilities and wrappers."""

import logging
from pathlib import Path
import sys
from unittest.mock import Mock

from GDCOpticalSensors.core.logger import (
    ColoredFormatter,
    FlightAssistantLogger,
    get_custom_logger,
    get_logger,
    setup_handler,
)


class TestColoredFormatter:
    def test_format_adds_timestamp_and_colorized_level(self):
        formatter = ColoredFormatter(
            fmt="%(timestamp)s [%(levelname)s] %(name)s: %(message)s"
        )
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="hello",
            args=(),
            exc_info=None,
        )

        out = formatter.format(record)

        assert "hello" in out
        assert "\x1b[32mINFO\x1b[0m" in out
        assert "[" in out


class TestFlightAssistantLogger:
    def test_init_is_idempotent(self):
        logger_obj = FlightAssistantLogger()
        first = logger_obj._logger

        logger_obj.__init__()

        assert logger_obj._logger is first

    def test_get_path_uses_home_fallback_when_default_not_writable(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(
            "GDCOpticalSensors.core.logger.os.access",
            lambda *_args, **_kwargs: False,
        )
        monkeypatch.setattr(Path, "home", lambda: tmp_path)

        path = FlightAssistantLogger.get_path()

        assert (
            path == tmp_path / ".local" / "share" / "flight-assistant" / "logs"
        )

    def test_wrapper_methods_delegate_to_underlying_logger(self):
        logger_obj = FlightAssistantLogger()
        original = logger_obj._logger
        fake = Mock()
        logger_obj._logger = fake
        try:
            logger_obj.debug("d")
            logger_obj.info("i")
            logger_obj.warning("w")
            logger_obj.error("e")
            logger_obj.critical("c")
            logger_obj.exception("x")
        finally:
            logger_obj._logger = original

        fake.debug.assert_called_once_with("d")
        fake.info.assert_called_once_with("i")
        fake.warning.assert_called_once_with("w")
        fake.error.assert_called_once_with("e")
        fake.critical.assert_called_once_with("c")
        fake.exception.assert_called_once_with("x")

    def test_set_level_known_level_updates_stdout_handler(self):
        logger_obj = FlightAssistantLogger()
        original = logger_obj._logger
        custom_logger = logging.getLogger("test-set-level-known")
        custom_logger.handlers = []
        custom_logger.setLevel(logging.DEBUG)
        stdout_handler = logging.StreamHandler(sys.stdout)
        stderr_handler = logging.StreamHandler(sys.stderr)
        custom_logger.addHandler(stdout_handler)
        custom_logger.addHandler(stderr_handler)
        logger_obj._logger = custom_logger
        try:
            logger_obj.set_level("ERROR")
        finally:
            logger_obj._logger = original
            custom_logger.handlers = []

        assert custom_logger.level == logging.ERROR
        assert stdout_handler.level == logging.ERROR
        assert stderr_handler.level != logging.ERROR

    def test_set_level_unknown_calls_warning(self):
        logger_obj = FlightAssistantLogger()
        warning_mock = Mock()
        original_warning = logger_obj.warning
        logger_obj.warning = warning_mock
        try:
            logger_obj.set_level("NOPE")
        finally:
            logger_obj.warning = original_warning

        warning_mock.assert_called_once()


class TestLoggerHelpers:
    def test_setup_handler_adds_rotating_handler(self, tmp_path):
        logger = logging.getLogger("test-setup-handler")
        logger.handlers = []

        path = tmp_path / "logs" / "module.log"
        setup_handler(logger, logging.INFO, path)

        assert path.parent.exists()
        assert len(logger.handlers) == 1
        assert isinstance(
            logger.handlers[0], logging.handlers.RotatingFileHandler
        )

        logger.handlers = []

    def test_get_custom_logger_uses_setup_handler(self, monkeypatch, tmp_path):
        fake_logger = logging.getLogger("test-get-custom-logger")
        fake_logger.handlers = []
        setup_mock = Mock()

        monkeypatch.setattr(
            "GDCOpticalSensors.core.logger.get_logger",
            lambda _name: fake_logger,
        )
        monkeypatch.setattr(
            "GDCOpticalSensors.core.logger.setup_handler",
            setup_mock,
        )
        monkeypatch.setattr(
            "GDCOpticalSensors.core.logger.FlightAssistantLogger.get_path",
            lambda: tmp_path,
        )

        out = get_custom_logger(
            name="custom",
            path=Path("custom.log"),
            max_level=logging.WARNING,
        )

        assert out is fake_logger
        setup_mock.assert_called_once_with(
            fake_logger,
            logging.WARNING,
            tmp_path / Path("custom.log"),
        )

    def test_get_logger_without_name_returns_root_logger(self):
        logger = get_logger()
        assert logger.name == "FlightAssistant"

    def test_logger_property_returns_underlying_logger(self):
        logger_obj = FlightAssistantLogger()
        assert logger_obj.logger is logger_obj._logger
