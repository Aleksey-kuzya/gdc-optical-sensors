"""Tests for illumination quality scoring."""

import numpy as np

from GDCOpticalSensors.kernel.quality import compute_illum_quality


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
