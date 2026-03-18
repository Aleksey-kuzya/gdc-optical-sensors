"""Unit tests for kernel latency CSV writer."""

import csv

from GDCOpticalSensors.kernel.latency_csv import (
    write_kernel_latency_row,
    write_quality_debug_row,
)


def test_write_kernel_latency_row_returns_without_path_or_timings(tmp_path):
    out_path = tmp_path / "kernel_latency.csv"

    write_kernel_latency_row(
        path="",
        frame_entered_ns=1_000_000_000,
        timings={"process_end_ns": 1_001_000_000},
    )
    write_kernel_latency_row(
        path=str(out_path),
        frame_entered_ns=1_000_000_000,
        timings={},
    )

    assert not out_path.exists()


def test_write_kernel_latency_row_writes_header_and_data(tmp_path):
    out_path = tmp_path / "kernel_latency.csv"
    timings = {
        "pre_process_start_ns": 1_001_000_000,
        "pre_process_end_ns": 1_003_000_000,
        "process_start_ns": 1_003_000_000,
        "get_features_end_ns": 1_008_000_000,
        "lk_end_ns": 1_012_000_000,
        "post_lk_update_end_ns": 1_013_000_000,
        "filter_start_ns": 1_012_500_000,
        "filter_end_ns": 1_015_000_000,
        "process_end_ns": 1_016_000_000,
        "tracked_features_before_get_count": 10,
        "tracked_features_after_get_count": 11,
        "get_features_detected_new": 2,
        "corners0_count": 20,
        "lk_valid_count": 18,
        "lk_retry_used": 1,
        "tracked_after_lk_count": 17,
        "topup_requested": 1,
        "topup_need_count": 3,
        "topup_add_max": 5,
        "topup_added_count": 2,
        "topup_budget_limited": 0,
        "tracked_after_update_count": 19,
        "flow_vectors_count": 18,
        "fallback_used": 0,
        "tracking_reset": 0,
        "tracking_state": "steady",
        "exit_reason": "ok",
    }

    write_kernel_latency_row(
        path=str(out_path),
        frame_entered_ns=1_000_000_000,
        timings=timings,
    )

    with out_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))

    assert rows[0][0:8] == [
        "frame_entered_ns",
        "pre_process_start_ns",
        "pre_process_end_ns",
        "process_start_ns",
        "get_features_end_ns",
        "lk_end_ns",
        "filter_end_ns",
        "process_end_ns",
    ]
    assert rows[1][0:8] == [
        "1000000000",
        "1001000000",
        "1003000000",
        "1003000000",
        "1008000000",
        "1012000000",
        "1015000000",
        "1016000000",
    ]
    assert rows[1][8].strip() == "2.000"
    assert rows[1][9].strip() == "5.000"
    assert rows[1][10].strip() == "4.000"
    assert rows[1][11].strip() == "3.000"
    assert rows[1][12].strip() == "1.000"
    assert rows[1][13].strip() == "2.500"
    assert rows[1][14].strip() == "16.000"
    header = rows[0]
    values = rows[1]
    row_map = dict(zip(header, values))
    assert row_map["tracked_features_before_get_count"] == "10"
    assert row_map["tracked_features_after_get_count"] == "11"
    assert row_map["get_features_detected_new"] == "2"
    assert row_map["corners0_count"] == "20"
    assert row_map["lk_valid_count"] == "18"
    assert row_map["lk_retry_used"] == "1"
    assert row_map["tracked_after_lk_count"] == "17"
    assert row_map["topup_requested"] == "1"
    assert row_map["topup_need_count"] == "3"
    assert row_map["topup_add_max"] == "5"
    assert row_map["topup_added_count"] == "2"
    assert row_map["topup_budget_limited"] == "0"
    assert row_map["tracked_after_update_count"] == "19"
    assert row_map["flow_vectors_count"] == "18"
    assert row_map["fallback_used"] == "0"
    assert row_map["tracking_reset"] == "0"
    assert row_map["tracking_state"] == "steady"
    assert row_map["exit_reason"] == "ok"


def test_write_kernel_latency_row_appends_without_duplicate_header(tmp_path):
    out_path = tmp_path / "kernel_latency.csv"
    base_timings = {"process_end_ns": 1_001_000_000}

    write_kernel_latency_row(
        path=str(out_path),
        frame_entered_ns=1_000_000_000,
        timings=base_timings,
    )
    write_kernel_latency_row(
        path=str(out_path),
        frame_entered_ns=2_000_000_000,
        timings={"process_end_ns": 2_001_000_000},
    )

    with out_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))

    assert len(rows) == 3
    assert rows[0][0] == "frame_entered_ns"
    assert rows[1][0] == "1000000000"
    assert rows[2][0] == "2000000000"


def test_write_quality_debug_row_writes_header_and_data(tmp_path):
    out_path = tmp_path / "quality_debug.csv"
    payload = {
        "mode": "track",
        "quality": 210,
        "q_total": 0.82,
        "q_total_raw": 0.84,
        "q_illum": 0.90,
        "q_track": 0.75,
        "q_inlier": 0.80,
        "q_consistency": 0.88,
        "q_coverage": 0.66,
        "q_temporal": 0.92,
        "dt_s": 0.02,
        "roll_vector": 0.12,
        "pitch_vector": -0.08,
        "divergence": 0.01,
        "features_count": 25,
        "tracked_count": 24,
        "inlier_count": 20,
    }

    write_quality_debug_row(str(out_path), 123456789, payload)

    with out_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))

    assert rows[0][0:5] == [
        "timestamp_ns",
        "mode",
        "quality",
        "q_total",
        "q_total_raw",
    ]
    assert rows[1][0:5] == ["123456789", "track", "210", "0.82", "0.84"]
    row_map = dict(zip(rows[0], rows[1]))
    assert row_map["features_count"] == "25"
    assert row_map["tracked_count"] == "24"
    assert row_map["inlier_count"] == "20"
