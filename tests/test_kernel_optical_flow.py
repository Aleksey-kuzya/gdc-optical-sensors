"""Tests for optical flow kernel helper logic."""

import importlib
import math
import sys
import types
from unittest.mock import patch

import numpy as np


if "cv2" not in sys.modules:
    fake_cv2 = types.SimpleNamespace(
        GaussianBlur=lambda img, _k, _s: img,
        resize=lambda img, _dsize=None, **_kwargs: img,
        goodFeaturesToTrack=lambda *_args, **_kwargs: None,
        calcOpticalFlowPyrLK=lambda *_args, **_kwargs: (None, None, None),
        circle=lambda *_args, **_kwargs: None,
        INTER_LINEAR=1,
        TERM_CRITERIA_EPS=1,
        TERM_CRITERIA_COUNT=2,
    )
    sys.modules["cv2"] = fake_cv2

optical_flow_module = importlib.import_module(
    "GDCOpticalSensors.kernel.optical_flow"
)
OpticalFlow = optical_flow_module.OpticalFlow


class TestOpticalFlowHelpers:
    def test_add_to_history_respects_max_size(self):
        of = OpticalFlow()
        of.max_history_size = 2

        of._add_to_history(1.0, 2.0, 0.1)
        of._add_to_history(2.0, 3.0, 0.1)
        of._add_to_history(3.0, 4.0, 0.1)

        assert len(of.flow_history) == 2
        assert of.flow_history[-1]["flow_x"] == 3.0

    def test_get_predicted_flow_no_history_and_single_entry(self):
        of = OpticalFlow()
        assert of._get_predicted_flow(0.1) == (0.0, 0.0)

        of._add_to_history(5.0, -2.0, 0.1)
        assert of._get_predicted_flow(0.2) == (5.0, -2.0)

    def test_get_predicted_flow_uses_recent_trend_with_clamping(self):
        of = OpticalFlow()
        of._add_to_history(0.0, 0.0, 0.1)
        of._add_to_history(100.0, -100.0, 0.1)
        of._add_to_history(200.0, -200.0, 0.1)

        x, y = of._get_predicted_flow(1.0)

        assert -50.0 <= x <= 50.0
        assert -50.0 <= y <= 50.0

    def test_adaptive_feature_params_and_fallback_predicate(self):
        of = OpticalFlow()
        of.consecutive_failures = 0
        assert of._get_adaptive_feature_params() == of.base_feature_params
        of.consecutive_failures = 2
        assert of._get_adaptive_feature_params() == of.relaxed_feature_params
        of.consecutive_failures = 3
        emergency = of._get_adaptive_feature_params()
        assert emergency["maxCorners"] == 500

        of.flow_history = []
        assert of._should_use_fallback() is False
        of.flow_history = [{"flow_x": 1.0, "flow_y": 2.0, "dt": 0.1}]
        assert of._should_use_fallback() is True

    def test_pre_process_and_basic_getters_setters(self):
        of = OpticalFlow()
        image = np.zeros((8, 8), dtype=np.uint8)
        out = of.pre_process(image)

        assert out.shape == image.shape
        of.set_amplification_factor(2.5)
        assert of.get_amplification_factor() == 2.5
        of.set_outlier_threshold(3.3)
        assert of.get_outlier_threshold() == 3.3

    def test_feature_tracking_and_fallback_configuration_helpers(self):
        of = OpticalFlow()
        of.set_feature_tracking_params(
            max_lifetime=10,
            min_threshold=7,
            search_interval=3,
        )
        params = of.get_feature_tracking_params()
        assert params["max_lifetime"] == 10
        assert params["min_threshold"] == 7
        assert params["search_interval"] == 3

        of.set_fallback_params(
            max_consecutive_failures=6,
            max_history_size=9,
            recovery_frames=4,
        )
        status = of.get_fallback_status()
        assert status["max_consecutive_failures"] == 6
        assert status["max_history_size"] == 9
        assert status["recovery_frames"] == 4

        of.set_feature_detection_params(
            base_max_corners=12,
            base_quality_level=0.02,
            base_min_distance=6,
            base_block_size=5,
        )
        det = of.get_feature_detection_params()
        assert det["base_params"]["maxCorners"] == 12

    def test_reset_feature_tracking_and_state(self):
        of = OpticalFlow()
        of.tracked_features = np.array([[[1.0, 2.0]]], dtype=np.float32)
        of.feature_lifetime = 4
        of.consecutive_failures = 2
        of.feature_recovery_counter = 1
        of.flow_history = [{"flow_x": 1.0, "flow_y": 2.0, "dt": 0.1}]
        of.roll_vector = 10.0
        of.pitch_vector = -5.0

        of.reset_feature_tracking()
        of.reset_state()

        assert of.tracked_features is None
        assert of.feature_lifetime == 0
        assert of.consecutive_failures == 0
        assert of.feature_recovery_counter == 0
        assert of.flow_history == []
        assert of.get_roll_vector() == 0.0
        assert of.get_pitch_vector() == 0.0

    def test_process_first_frame_returns_zero_flow_and_sets_prev(self):
        of = OpticalFlow()
        frame = np.zeros((20, 20), dtype=np.uint8)

        pts, vx, vy, dt = of.process(frame, capture_time=1.0)

        assert pts.size == 0
        assert vx.size == 0
        assert vy.size == 0
        assert dt == 0.0
        assert of.prev_image is not None
        assert of.prev_image_time == 1.0

    def test_process_no_corners_uses_fallback_prediction(self):
        of = OpticalFlow()
        of.prev_image = np.zeros((20, 20), dtype=np.uint8)
        of.prev_image_time = 1.0
        of.consecutive_failures = 1
        of._add_to_history(1.5, -2.5, 0.1)

        frame = np.zeros((20, 20), dtype=np.uint8)
        with patch(
            "GDCOpticalSensors.kernel.optical_flow.cv2.goodFeaturesToTrack",
            return_value=None,
        ):
            pts, vx, vy, dt = of.process(frame, capture_time=1.2)

        assert pts.size == 0
        assert vx.size == 0
        assert vy.size == 0
        assert math.isclose(dt, 0.2, rel_tol=0.0, abs_tol=1e-9)
        assert of.roll_vector == 1.5
        assert of.pitch_vector == -2.5

    def test_process_no_corners_without_fallback(self):
        of = OpticalFlow()
        of.prev_image = np.zeros((20, 20), dtype=np.uint8)
        of.prev_image_time = 1.0
        of.consecutive_failures = 0
        of.flow_history = []
        frame = np.zeros((20, 20), dtype=np.uint8)

        with patch(
            "GDCOpticalSensors.kernel.optical_flow.cv2.goodFeaturesToTrack",
            return_value=None,
        ):
            pts, vx, vy, dt = of.process(frame, capture_time=1.2)

        assert pts.size == 0
        assert vx.size == 0
        assert vy.size == 0
        assert math.isclose(dt, 0.2, rel_tol=0.0, abs_tol=1e-9)
        assert of.tracked_features is None
