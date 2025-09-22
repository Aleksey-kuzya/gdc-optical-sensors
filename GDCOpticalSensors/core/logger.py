from datetime import datetime
import logging
import logging.handlers
import os
from pathlib import Path
import sys
from typing import Optional


class ColoredFormatter(logging.Formatter):
    """Форматтер с цветным выводом для консоли."""

    # ANSI цветовые коды
    COLORS = {
        "DEBUG": "\033[36m",  # Cyan
        "INFO": "\033[32m",  # Green
        "WARNING": "\033[33m",  # Yellow
        "ERROR": "\033[31m",  # Red
        "CRITICAL": "\033[35m",  # Magenta
        "RESET": "\033[0m",  # Reset
    }

    def format(self, record):
        # Добавляем цвет к уровню логирования
        if record.levelname in self.COLORS:
            record.levelname = (
                f"{self.COLORS[record.levelname]}{record.levelname}"
                f"{self.COLORS['RESET']}"
            )

        # Добавляем временную метку
        record.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

        return super().format(record)


class FlightAssistantLogger:
    """Логгер для системы Flight Assistant."""

    _instance: Optional["FlightAssistantLogger"] = None
    _logger: Optional[logging.Logger] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if self._logger is not None:
            return

        self._logger = logging.getLogger("FlightAssistant")
        self._logger.setLevel(logging.DEBUG)

        # Предотвращаем дублирование логов
        if not self._logger.handlers:
            self._setup_handlers(self._logger)

    @staticmethod
    def get_path() -> Path:
        log_dir = Path("/var/log/flight-assistant")
        if not os.access(log_dir, os.W_OK):
            log_dir = (
                Path.home() / ".local" / "share" / "flight-assistant" / "logs"
            )

        return log_dir

    @staticmethod
    def _setup_handlers(logger: logging.Logger):
        """Настройка обработчиков логов."""
        # Консольный обработчик
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)

        # Цветной форматтер для консоли
        console_formatter = ColoredFormatter(
            fmt="%(timestamp)s [%(levelname)s] %(name)s: %(message)s",
            datefmt=None,
        )
        console_handler.setFormatter(console_formatter)

        # Файловый обработчик для всех логов
        log_dir = FlightAssistantLogger.get_path()
        log_dir.mkdir(parents=True, exist_ok=True)

        file_handler = logging.handlers.RotatingFileHandler(
            log_dir / "flight-assistant.log",
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)

        # Форматтер для файла (без цветов)
        file_formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(file_formatter)

        # Обработчик для ошибок
        error_handler = logging.handlers.RotatingFileHandler(
            log_dir / "errors.log",
            maxBytes=10 * 1024 * 1024,  # 5MB
            backupCount=3,
            encoding="utf-8",
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(file_formatter)

        # Добавляем обработчики
        logger.addHandler(console_handler)
        logger.addHandler(file_handler)
        logger.addHandler(error_handler)

    @property
    def logger(self) -> logging.Logger:
        """Возвращает настроенный логгер."""
        return self._logger

    def debug(self, message: str, *args, **kwargs):
        """Логирование отладочной информации."""
        self._logger.debug(message, *args, **kwargs)

    def info(self, message: str, *args, **kwargs):
        """Логирование информационных сообщений."""
        self._logger.info(message, *args, **kwargs)

    def warning(self, message: str, *args, **kwargs):
        """Логирование предупреждений."""
        self._logger.warning(message, *args, **kwargs)

    def error(self, message: str, *args, **kwargs):
        """Логирование ошибок."""
        self._logger.error(message, *args, **kwargs)

    def critical(self, message: str, *args, **kwargs):
        """Логирование критических ошибок."""
        self._logger.critical(message, *args, **kwargs)

    def exception(self, message: str, *args, **kwargs):
        """Логирование исключений с трейсбеком."""
        self._logger.exception(message, *args, **kwargs)

    def set_level(self, level: str):
        """Установка уровня логирования."""
        level_map = {
            "DEBUG": logging.DEBUG,
            "INFO": logging.INFO,
            "WARNING": logging.WARNING,
            "ERROR": logging.ERROR,
            "CRITICAL": logging.CRITICAL,
        }

        if level.upper() in level_map:
            self._logger.setLevel(level_map[level.upper()])
            for handler in self._logger.handlers:
                if (
                    isinstance(handler, logging.StreamHandler)
                    and handler.stream == sys.stdout
                ):
                    handler.setLevel(level_map[level.upper()])
        else:
            self.warning(f"Неизвестный уровень логирования: {level}")


# Глобальный экземпляр логгера
logger = FlightAssistantLogger()


def get_logger(name: str = None) -> logging.Logger:
    """Получить логгер с указанным именем."""
    if name:
        return logging.getLogger(f"FlightAssistant.{name}")
    return logger.logger


def setup_handler(logger: logging.Logger, level, path: Path):
    log_dir = path.parent
    log_dir.mkdir(parents=True, exist_ok=True)

    file_handler = logging.handlers.RotatingFileHandler(
        path,
        maxBytes=10 * 1024 * 1024,  # 10MB
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(level)

    # Форматтер для файла (без цветов)
    file_formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler.setFormatter(file_formatter)

    logger.addHandler(file_handler)


def get_custom_logger(
    name: str = None,
    path: Path = None,
    max_level: int = logging.DEBUG,
) -> logging.Logger:
    logger = get_logger(name)

    root_path = FlightAssistantLogger.get_path()
    setup_handler(logger, max_level, root_path / path)

    return logger
