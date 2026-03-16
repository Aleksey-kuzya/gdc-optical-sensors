"""Unit tests for kernel latency CSV writer."""

import csv

from GDCOpticalSensors.kernel.latency_csv import write_kernel_latency_row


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
        "tracked_after_lk_count": 17,
        "topup_requested": 1,
        "topup_need_count": 3,
        "topup_add_max": 5,
        "topup_added_count": 2,
        "tracked_after_update_count": 19,
        "flow_vectors_count": 18,
        "fallback_used": 0,
        "tracking_reset": 0,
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
    assert rows[1][15:31] == [
        "10",
        "11",
        "2",
        "20",
        "18",
        "17",
        "1",
        "3",
        "5",
        "2",
        "19",
        "18",
        "0",
        "0",
        "ok",
    ]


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
