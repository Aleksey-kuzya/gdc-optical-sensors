"""Tests for quality helpers and scoring."""

import numpy as np

from GDCOpticalSensors.kernel.quality import (
    apply_quality_hard_gates,
    clamp01,
    compute_brightness_norm,
    compute_coverage_ratio,
    compute_illum_quality,
    compute_temporal_quality,
    weighted_geometric_mean,
)


def make_nv12_frame(height: int, width: int, y_value: int) -> np.ndarray:
    frame = np.zeros((height * 3 // 2, width), dtype=np.uint8)
    frame[:height, :width] = y_value
    return frame


class TestComputeIllumQuality:
    def test_returns_zero_for_empty_roi_sample(self):
        frame = make_nv12_frame(4, 4, 128)
        score = compute_illum_quality(
            frame,
            height=4,
            width=4,
            roi_frac=0.0,
        )
        assert score == 0

    def test_high_score_for_target_median(self):
        frame = make_nv12_frame(16, 16, 126)
        score = compute_illum_quality(
            frame,
            height=16,
            width=16,
        )
        assert score >= 240

    def test_low_score_for_very_dark_frame(self):
        frame = make_nv12_frame(16, 16, 0)
        score = compute_illum_quality(
            frame,
            height=16,
            width=16,
        )
        assert score == 0

    def test_low_score_for_very_bright_frame(self):
        frame = make_nv12_frame(16, 16, 255)
        score = compute_illum_quality(
            frame,
            height=16,
            width=16,
        )
        assert score == 0

    def test_subsample_parameter_is_handled(self):
        frame = make_nv12_frame(32, 32, 126)
        score = compute_illum_quality(
            frame,
            height=32,
            width=32,
            subsample=4,
        )
        assert 0 <= score <= 255


class TestComputeBrightnessNorm:
    def test_dark_and_bright_levels(self):
        dark = make_nv12_frame(16, 16, 0)
        bright = make_nv12_frame(16, 16, 255)
        q_dark = compute_brightness_norm(dark, height=16, width=16)
        q_bright = compute_brightness_norm(bright, height=16, width=16)
        assert 0.0 <= q_dark < 0.1
        assert 0.9 < q_bright <= 1.0

    def test_respects_roi_and_subsample(self):
        frame = make_nv12_frame(32, 32, 126)
        q = compute_brightness_norm(
            frame,
            height=32,
            width=32,
            roi_frac=0.7,
            subsample=4,
        )
        assert 0.0 <= q <= 1.0

    def test_bright_percentile_weight_emphasizes_bright_areas(self):
        frame = make_nv12_frame(32, 32, 32)
        frame[8:24, 8:24] = 220
        q_median_only = compute_brightness_norm(
            frame,
            height=32,
            width=32,
            bright_weight=0.0,
            median_weight=1.0,
        )
        q_bright_only = compute_brightness_norm(
            frame,
            height=32,
            width=32,
            bright_weight=1.0,
            median_weight=0.0,
            bright_percentile=90.0,
        )
        assert q_bright_only > q_median_only


def test_clamp01_clamps_boundaries():
    assert clamp01(-1.0) == 0.0
    assert clamp01(0.3) == 0.3
    assert clamp01(2.0) == 1.0


def test_compute_coverage_ratio_handles_empty_and_bounds():
    assert compute_coverage_ratio(None, 100, 100) == 0.0
    assert compute_coverage_ratio(np.array([]), 100, 100) == 0.0
    assert compute_coverage_ratio(np.array([[1, 1]]), 0, 100) == 0.0

    pts = np.array(
        [
            [10, 10],
            [50, 50],
            [90, 90],
            [-1, 0],  # ignored
            [1000, 1000],  # ignored
        ],
        dtype=float,
    )
    ratio = compute_coverage_ratio(
        pts,
        width=100,
        height=100,
        grid_rows=2,
        grid_cols=2,
    )
    assert 0.0 < ratio <= 1.0


def test_compute_temporal_quality_and_weighted_gmean():
    assert (
        compute_temporal_quality(1.0, 1.0, 1.0, 1.0, dt_s=0.0, jerk_ref=1.0)
        == 1.0
    )
    assert (
        compute_temporal_quality(1.0, 1.0, 1.0, 1.0, dt_s=1.0, jerk_ref=0.0)
        == 1.0
    )

    q = compute_temporal_quality(2.0, 1.0, 0.0, 0.0, dt_s=1.0, jerk_ref=1.0)
    assert 0.0 < q < 1.0

    components = {"illum": 0.5, "track": 1.0, "ignore": 0.0}
    weights = {"illum": 1.0, "track": 1.0, "ignore": 0.0}
    gm = weighted_geometric_mean(components, weights)
    assert 0.0 < gm <= 1.0

    assert weighted_geometric_mean({"a": 1.0}, {"a": 0.0}) == 0.0


def test_apply_quality_hard_gates():
    gates = type(
        "Gates",
        (),
        {
            "min_track_ratio": 0.2,
            "min_inlier_ratio": 0.2,
            "min_coverage_ratio": 0.2,
            "min_consistency": 0.2,
            "min_features_count": 5,
        },
    )()

    ok = apply_quality_hard_gates(
        0.8,
        track_ratio=0.9,
        inlier_ratio=0.9,
        coverage_ratio=0.9,
        consistency=0.9,
        features_count=10,
        gates=gates,
    )
    assert 0.0 < ok <= 1.0

    assert (
        apply_quality_hard_gates(
            0.8,
            track_ratio=0.1,
            inlier_ratio=0.9,
            coverage_ratio=0.9,
            consistency=0.9,
            features_count=10,
            gates=gates,
        )
        == 0.0
    )
