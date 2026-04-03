"""
Утилиты для унифицированной записи CSV-логов в timestamp-сессию.
"""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path


CSV_LOG_SESSION_DIR_ENV = "GDC_OF_CSV_LOG_SESSION_DIR"
CSV_LOG_LAST_CLEANUP_NS_ENV = "GDC_OF_CSV_LOG_LAST_CLEANUP_NS"

_LOG_KIND_TO_FILENAME_FIELD = {
    "frame_latency": "frame_latency_filename",
    "kernel_latency": "kernel_latency_filename",
    "flow_vectors": "flow_vectors_filename",
    "quality_breakdown": "quality_breakdown_filename",
    "rangefinder_debug": "rangefinder_debug_filename",
    "led_control": "led_control_filename",
}


def _scan_sessions(service_dir: Path) -> list[tuple[Path, int, float]]:
    sessions: list[tuple[Path, int, float]] = []
    if not service_dir.exists():
        return sessions
    for session_path in service_dir.iterdir():
        if not session_path.is_dir():
            continue
        try:
            total_size = 0
            for file_path in session_path.rglob("*"):
                if file_path.is_file():
                    total_size += file_path.stat().st_size
            mtime = session_path.stat().st_mtime
            sessions.append((session_path, total_size, mtime))
        except OSError:
            continue
    sessions.sort(key=lambda x: x[2])  # oldest first
    return sessions


def _cleanup_csv_sessions_if_needed(csv_logs_cfg, current_session_dir: Path) -> None:
    max_storage_size_mb = int(getattr(csv_logs_cfg, "max_storage_size_mb", 8096))
    max_storage_size_bytes = max_storage_size_mb * 1024 * 1024
    cleanup_check_period_s = int(
        getattr(csv_logs_cfg, "cleanup_check_period_s", 10)
    )
    now_ns = datetime.now().timestamp() * 1e9
    last_cleanup_ns_raw = os.getenv(CSV_LOG_LAST_CLEANUP_NS_ENV, "0")
    try:
        last_cleanup_ns = int(float(last_cleanup_ns_raw))
    except ValueError:
        last_cleanup_ns = 0
    if (now_ns - last_cleanup_ns) < (cleanup_check_period_s * 1_000_000_000):
        return
    os.environ[CSV_LOG_LAST_CLEANUP_NS_ENV] = str(int(now_ns))

    root_dir = getattr(csv_logs_cfg, "root_dir", None) or getattr(
        csv_logs_cfg, "root_directory", "/opt"
    )
    app_subdir = getattr(csv_logs_cfg, "app_subdir", None) or getattr(
        csv_logs_cfg, "service_subdirectory", "gdc-optical-sensors"
    )
    service_dir = Path(root_dir) / app_subdir
    sessions = _scan_sessions(service_dir)
    current_size = sum(size for _, size, _ in sessions)
    if current_size <= max_storage_size_bytes:
        return

    current_resolved = str(current_session_dir.resolve())
    for session_path, size, _ in sessions:
        if current_size <= max_storage_size_bytes:
            break
        if str(session_path.resolve()) == current_resolved:
            continue
        try:
            import shutil

            shutil.rmtree(session_path)
            current_size -= size
        except OSError:
            continue


def _build_session_dir(csv_logs_cfg) -> Path:
    root_dir = getattr(csv_logs_cfg, "root_dir", None) or getattr(
        csv_logs_cfg, "root_directory", "/opt"
    )
    app_subdir = getattr(csv_logs_cfg, "app_subdir", None) or getattr(
        csv_logs_cfg, "service_subdirectory", "gdc-optical-sensors"
    )
    timestamp_format = getattr(
        csv_logs_cfg, "timestamp_format", "%Y%m%d_%H%M%S"
    )
    root = Path(root_dir)
    service_dir = root / app_subdir
    timestamp = datetime.now().strftime(timestamp_format)
    return service_dir / timestamp


def _get_or_create_session_dir(
    csv_logs_cfg, *, force_new: bool = False
) -> Path:
    if not force_new:
        existing = os.getenv(CSV_LOG_SESSION_DIR_ENV, "")
        if existing:
            return Path(existing)

    session_dir = _build_session_dir(csv_logs_cfg)
    session_dir.mkdir(parents=True, exist_ok=True)
    os.environ[CSV_LOG_SESSION_DIR_ENV] = str(session_dir)
    _cleanup_csv_sessions_if_needed(csv_logs_cfg, session_dir)
    return session_dir


def prepare_csv_logs_session(config) -> str | None:
    """
    Создаёт новую timestamp-папку логов и сохраняет её в env.

    Вызывать в launcher до старта дочерних процессов.
    """
    csv_logs_cfg = getattr(config, "csv_logs", None)
    if csv_logs_cfg is None or not csv_logs_cfg.enabled:
        return None
    perf_enabled = bool(
        getattr(csv_logs_cfg, "performance_metrics_enabled", False)
    )
    flow_enabled = bool(getattr(csv_logs_cfg, "flow_vectors_enabled", False))
    if not perf_enabled and not flow_enabled:
        return None
    session_dir = _get_or_create_session_dir(csv_logs_cfg, force_new=True)
    return str(session_dir)


def resolve_csv_log_path(config, log_kind: str) -> str | None:
    """
    Возвращает абсолютный путь CSV для указанного типа лога.

    Возвращает None, если запись данного типа лога отключена.
    """
    csv_logs_cfg = getattr(config, "csv_logs", None)
    if csv_logs_cfg is None or not csv_logs_cfg.enabled:
        return None

    perf_enabled = bool(
        getattr(csv_logs_cfg, "performance_metrics_enabled", False)
    )
    flow_enabled = bool(getattr(csv_logs_cfg, "flow_vectors_enabled", False))
    quality_enabled_cfg = getattr(
        csv_logs_cfg, "quality_breakdown_enabled", None
    )
    rangefinder_enabled_cfg = getattr(
        csv_logs_cfg, "rangefinder_debug_enabled", None
    )
    led_control_enabled_cfg = getattr(csv_logs_cfg, "led_control_enabled", None)
    quality_enabled = (
        perf_enabled
        if quality_enabled_cfg is None
        else bool(quality_enabled_cfg)
    )
    rangefinder_enabled = (
        perf_enabled
        if rangefinder_enabled_cfg is None
        else bool(rangefinder_enabled_cfg)
    )
    led_control_enabled = (
        False
        if led_control_enabled_cfg is None
        else bool(led_control_enabled_cfg)
    )
    if log_kind == "flow_vectors" and not flow_enabled:
        return None
    if log_kind in ("frame_latency", "kernel_latency") and not perf_enabled:
        return None
    if log_kind == "quality_breakdown" and not quality_enabled:
        return None
    if log_kind == "rangefinder_debug" and not rangefinder_enabled:
        return None
    if log_kind == "led_control" and not led_control_enabled:
        return None

    filename_field = _LOG_KIND_TO_FILENAME_FIELD.get(log_kind)
    if filename_field is None:
        raise ValueError(f"Unknown CSV log kind: {log_kind}")

    filename = getattr(csv_logs_cfg, filename_field)
    session_dir = _get_or_create_session_dir(csv_logs_cfg, force_new=False)
    return str(session_dir / filename)
