"""
Утилиты для унифицированной записи CSV-логов в timestamp-сессию.
"""

from __future__ import annotations

import csv
from datetime import datetime
import os
from pathlib import Path

try:
    import fcntl
except Exception:  # pragma: no cover - non-POSIX fallback
    fcntl = None


CSV_LOG_SESSION_DIR_ENV = "GDC_OF_CSV_LOG_SESSION_DIR"
CSV_LOG_LAST_CLEANUP_NS_ENV = "GDC_OF_CSV_LOG_LAST_CLEANUP_NS"
CSV_LOG_ACTIVE_CHUNK_LINK = "current_chunk"

_LOG_KIND_TO_FILENAME_FIELD = {
    "frame_latency": "frame_latency_filename",
    "kernel_latency": "kernel_latency_filename",
    "flow_vectors": "flow_vectors_filename",
    "quality_breakdown": "quality_breakdown_filename",
    "rangefinder_debug": "rangefinder_debug_filename",
    "led_control": "led_control_filename",
    "combined": "combined_filename",
}

_COMBINED_SOURCE_FIELDS: dict[str, list[str]] = {
    "frame_latency": [
        "processing_finished_ns",
        "fc_received_ns",
        "fc_sent_ns",
        "processing_ms",
        "transfer_ms",
        "fc_ms",
        "total_ms",
    ],
    "kernel_latency": [
        "pre_process_start_ns",
        "pre_process_end_ns",
        "process_start_ns",
        "get_features_end_ns",
        "lk_end_ns",
        "filter_end_ns",
        "process_end_ns",
        "pre_process_ms",
        "get_features_ms",
        "lk_ms",
        "filter_ms",
        "post_lk_update_ms",
        "outlier_filter_ms",
        "total_kernel_ms",
        "tracked_features_before_get_count",
        "tracked_features_after_get_count",
        "get_features_detected_new",
        "corners0_count",
        "lk_valid_count",
        "lk_retry_used",
        "tracked_after_lk_count",
        "topup_requested",
        "topup_need_count",
        "topup_add_max",
        "topup_added_count",
        "topup_budget_limited",
        "tracked_after_update_count",
        "flow_vectors_count",
        "fallback_used",
        "tracking_reset",
        "tracking_state",
        "exit_reason",
    ],
    "quality_breakdown": [
        "mode",
        "quality",
        "mav_sent_quality",
        "q_total",
        "q_total_raw",
        "q_illum",
        "q_track",
        "q_inlier",
        "q_consistency",
        "q_coverage",
        "q_temporal",
        "dt_s",
        "roll_vector",
        "pitch_vector",
        "divergence",
        "features_count",
        "tracked_count",
        "inlier_count",
    ],
    "flow_vectors": [
        "dt_s",
        "div",
        "roll",
        "pitch",
        "n_pts",
        "active_model",
        "active_ax",
        "active_ay",
        "active_tx",
        "active_ty",
        "active_mode",
        "legacy_ax",
        "legacy_ay",
        "legacy_tx",
        "legacy_ty",
        "legacy_inlier_ratio",
        "legacy_rmse",
        "similarity_ax",
        "similarity_ay",
        "similarity_tx",
        "similarity_ty",
        "similarity_s",
        "similarity_omega",
        "similarity_foe_x",
        "similarity_foe_y",
        "similarity_mode",
        "similarity_inlier_ratio",
        "similarity_rmse",
    ],
    "rangefinder_debug": [
        "mode",
        "short_distance_cm",
        "short_quality",
        "short_age_ms",
        "short_fresh",
        "long_distance_cm",
        "long_quality",
        "long_age_ms",
        "long_fresh",
        "selected_distance_cm",
        "selected_quality",
        "selected_source",
        "selected_sensor_id",
        "selected_time_usec",
        "selected_min_distance_cm",
        "selected_max_distance_cm",
        "armed",
        "fc_online",
    ],
    "led_control": [
        "mode",
        "reason",
        "servo_number",
        "pwm",
        "illum_norm",
        "armed",
        "is_landing",
        "fc_mode",
        "hagl_m",
        "input_age_ms",
        "target_system",
        "target_component",
        "target_illum",
        "error",
        "p_term",
        "i_term",
        "integral",
        "dt_s",
        "base_pwm",
        "delta_pwm",
        "target_pwm",
    ],
}


def _combined_header() -> list[str]:
    header = ["timestamp_ns"]
    for src, fields in _COMBINED_SOURCE_FIELDS.items():
        for field in fields:
            header.append(f"{src}.{field}")
    return header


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


def _is_chunked_with_video_enabled(config) -> bool:
    csv_logs_cfg = getattr(config, "csv_logs", None)
    if csv_logs_cfg is None:
        return False
    return bool(getattr(csv_logs_cfg, "chunk_with_video_enabled", False))


def get_csv_logs_session_dir() -> Path | None:
    existing = os.getenv(CSV_LOG_SESSION_DIR_ENV, "")
    if not existing:
        return None
    return Path(existing)


def set_active_csv_chunk_dir(config, chunk_dir: Path) -> None:
    """Update 'current_chunk' symlink inside CSV session directory."""
    if not _is_chunked_with_video_enabled(config):
        return
    session_dir = get_csv_logs_session_dir()
    if session_dir is None:
        return
    session_dir.mkdir(parents=True, exist_ok=True)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    link_path = session_dir / CSV_LOG_ACTIVE_CHUNK_LINK
    tmp_link = session_dir / f"{CSV_LOG_ACTIVE_CHUNK_LINK}.tmp"
    try:
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        tmp_link.symlink_to(chunk_dir, target_is_directory=True)
        tmp_link.replace(link_path)
    except Exception:
        # Fallback: if symlink update fails, keep writing to session root.
        return


def prepare_csv_logs_session(config) -> str | None:
    """
    Создаёт новую timestamp-папку логов и сохраняет её в env.

    Вызывать в launcher до старта дочерних процессов.
    """
    csv_logs_cfg = getattr(config, "csv_logs", None)
    if csv_logs_cfg is None or not csv_logs_cfg.enabled:
        return None
    perf_enabled = bool(getattr(csv_logs_cfg, "performance_metrics_enabled", False))
    flow_enabled = bool(getattr(csv_logs_cfg, "flow_vectors_enabled", False))
    quality_enabled_cfg = getattr(csv_logs_cfg, "quality_breakdown_enabled", None)
    rangefinder_enabled_cfg = getattr(csv_logs_cfg, "rangefinder_debug_enabled", None)
    led_control_enabled_cfg = getattr(csv_logs_cfg, "led_control_enabled", None)
    quality_enabled = (
        perf_enabled if quality_enabled_cfg is None else bool(quality_enabled_cfg)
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
    combined_enabled = bool(getattr(csv_logs_cfg, "combined_enabled", False))
    if not any(
        [
            perf_enabled,
            flow_enabled,
            quality_enabled,
            rangefinder_enabled,
            led_control_enabled,
            combined_enabled,
        ]
    ):
        return None
    session_dir = _get_or_create_session_dir(csv_logs_cfg, force_new=True)
    if _is_chunked_with_video_enabled(config):
        # Default target before recorder sets the first real chunk.
        set_active_csv_chunk_dir(config, Path(session_dir))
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
    if log_kind == "combined" and not bool(
        getattr(csv_logs_cfg, "combined_enabled", False)
    ):
        return None

    filename_field = _LOG_KIND_TO_FILENAME_FIELD.get(log_kind)
    if filename_field is None:
        raise ValueError(f"Unknown CSV log kind: {log_kind}")

    filename = getattr(csv_logs_cfg, filename_field)
    session_dir = _get_or_create_session_dir(csv_logs_cfg, force_new=False)
    base_dir = session_dir
    if _is_chunked_with_video_enabled(config):
        chunk_link = session_dir / CSV_LOG_ACTIVE_CHUNK_LINK
        if chunk_link.exists():
            base_dir = chunk_link
    return str(base_dir / filename)


def append_combined_csv_row_by_path(
    combined_path: str | None,
    *,
    timestamp_ns: int,
    source: str,
    payload: dict,
) -> None:
    """Append one row to wide combined CSV log."""
    if not combined_path:
        return
    fields = _COMBINED_SOURCE_FIELDS.get(source, [])
    if not fields:
        return
    header = _combined_header()
    row_map = {col: "" for col in header}
    row_map["timestamp_ns"] = int(timestamp_ns)
    for field in fields:
        if field in payload:
            row_map[f"{source}.{field}"] = payload[field]
    row = [row_map[col] for col in header]
    try:
        with open(combined_path, "a", newline="", encoding="utf-8") as f:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                f.seek(0, os.SEEK_END)
                need_header = f.tell() == 0
                writer = csv.writer(f)
                if need_header:
                    writer.writerow(header)
                writer.writerow(row)
            finally:
                if fcntl is not None:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    except Exception:
        # Combined log must never break real-time loops.
        return
