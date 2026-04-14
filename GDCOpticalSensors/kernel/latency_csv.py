"""
Запись CSV с временами по этапам ядра optical flow (pre_process, get_features,
lk, filter, total). Отдельный файл от frame-to-FC latency.
"""

import csv
import os
from typing import Optional

from GDCOpticalSensors.utils.csv_logs import append_combined_csv_row_by_path


def write_kernel_latency_row(
    path: str,
    frame_entered_ns: int,
    timings: dict,
    need_header: bool = False,
    combined_path: str | None = None,
) -> None:
    """Пишет одну строку в CSV с временами по этапам ядра.

    Args:
        path: путь к CSV-файлу
        frame_entered_ns: системное время входа кадра (time.time_ns())
        timings: словарь из get_last_kernel_timings(): pre_process_start_ns,
            pre_process_end_ns, process_start_ns, get_features_end_ns,
            lk_end_ns, filter_end_ns, process_end_ns (часть ключей может
            отсутствовать)
        need_header: если True, записать заголовок перед строкой
    """
    if not path or not timings:
        return

    def _ns(key: str) -> Optional[int]:
        return timings.get(key)

    def _ms(start_key: str, end_key: str) -> str:
        s, e = _ns(start_key), _ns(end_key)
        if s is not None and e is not None and e >= s:
            return f"{(e - s) / 1e6: .3f}"
        return ""

    process_end = _ns("process_end_ns") or 0
    pre_process_ms = _ms("pre_process_start_ns", "pre_process_end_ns")
    get_features_ms = _ms("process_start_ns", "get_features_end_ns")
    lk_ms = _ms("get_features_end_ns", "lk_end_ns")
    filter_ms = _ms("lk_end_ns", "filter_end_ns")
    post_lk_update_ms = _ms("lk_end_ns", "post_lk_update_end_ns")
    outlier_filter_ms = _ms("filter_start_ns", "filter_end_ns")
    total_kernel_ms = ""
    if frame_entered_ns and process_end:
        total_kernel_ms = f"{(process_end - frame_entered_ns) / 1e6: .3f}"

    row = [
        frame_entered_ns,
        _ns("pre_process_start_ns") or "",
        _ns("pre_process_end_ns") or "",
        _ns("process_start_ns") or "",
        _ns("get_features_end_ns") or "",
        _ns("lk_end_ns") or "",
        _ns("filter_end_ns") or "",
        process_end or "",
        pre_process_ms,
        get_features_ms,
        lk_ms,
        filter_ms,
        post_lk_update_ms,
        outlier_filter_ms,
        total_kernel_ms,
        timings.get("tracked_features_before_get_count", ""),
        timings.get("tracked_features_after_get_count", ""),
        timings.get("get_features_detected_new", ""),
        timings.get("corners0_count", ""),
        timings.get("lk_valid_count", ""),
        timings.get("lk_retry_used", ""),
        timings.get("tracked_after_lk_count", ""),
        timings.get("topup_requested", ""),
        timings.get("topup_need_count", ""),
        timings.get("topup_add_max", ""),
        timings.get("topup_added_count", ""),
        timings.get("topup_budget_limited", ""),
        timings.get("tracked_after_update_count", ""),
        timings.get("flow_vectors_count", ""),
        timings.get("fallback_used", ""),
        timings.get("tracking_reset", ""),
        timings.get("tracking_state", ""),
        timings.get("exit_reason", ""),
    ]
    row_payload = {
        "pre_process_start_ns": row[1],
        "pre_process_end_ns": row[2],
        "process_start_ns": row[3],
        "get_features_end_ns": row[4],
        "lk_end_ns": row[5],
        "filter_end_ns": row[6],
        "process_end_ns": row[7],
        "pre_process_ms": row[8],
        "get_features_ms": row[9],
        "lk_ms": row[10],
        "filter_ms": row[11],
        "post_lk_update_ms": row[12],
        "outlier_filter_ms": row[13],
        "total_kernel_ms": row[14],
        "tracked_features_before_get_count": row[15],
        "tracked_features_after_get_count": row[16],
        "get_features_detected_new": row[17],
        "corners0_count": row[18],
        "lk_valid_count": row[19],
        "lk_retry_used": row[20],
        "tracked_after_lk_count": row[21],
        "topup_requested": row[22],
        "topup_need_count": row[23],
        "topup_add_max": row[24],
        "topup_added_count": row[25],
        "topup_budget_limited": row[26],
        "tracked_after_update_count": row[27],
        "flow_vectors_count": row[28],
        "fallback_used": row[29],
        "tracking_reset": row[30],
        "tracking_state": row[31],
        "exit_reason": row[32],
    }

    need_header = (
        need_header or not os.path.exists(path) or os.path.getsize(path) == 0
    )
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if need_header:
            w.writerow(
                [
                    "frame_entered_ns",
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
                ]
            )
        w.writerow(row)
    append_combined_csv_row_by_path(
        combined_path,
        timestamp_ns=frame_entered_ns,
        source="kernel_latency",
        payload=row_payload,
    )


def write_quality_debug_row(
    path: str,
    timestamp_ns: int,
    payload: dict,
    need_header: bool = False,
    combined_path: str | None = None,
) -> None:
    """Пишет одну строку в CSV с разложением quality по компонентам."""
    if not path or not payload:
        return

    header = [
        "timestamp_ns",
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
    ]
    row = [
        timestamp_ns,
        payload.get("mode", ""),
        payload.get("quality", ""),
        payload.get("mav_sent_quality", ""),
        payload.get("q_total", ""),
        payload.get("q_total_raw", ""),
        payload.get("q_illum", ""),
        payload.get("q_track", ""),
        payload.get("q_inlier", ""),
        payload.get("q_consistency", ""),
        payload.get("q_coverage", ""),
        payload.get("q_temporal", ""),
        payload.get("dt_s", ""),
        payload.get("roll_vector", ""),
        payload.get("pitch_vector", ""),
        payload.get("divergence", ""),
        payload.get("features_count", ""),
        payload.get("tracked_count", ""),
        payload.get("inlier_count", ""),
    ]

    need_header = (
        need_header or not os.path.exists(path) or os.path.getsize(path) == 0
    )
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if need_header:
            w.writerow(header)
        w.writerow(row)
    append_combined_csv_row_by_path(
        combined_path,
        timestamp_ns=timestamp_ns,
        source="quality_breakdown",
        payload=dict(payload),
    )
