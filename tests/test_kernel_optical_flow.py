"""Tests for optical flow kernel helper logic."""

import asyncio
import importlib
import math
import sys
import types
from unittest.mock import Mock, patch

import numpy as np


if "cv2" not in sys.modules:
    fake_cv2 = types.SimpleNamespace(
        GaussianBlur=lambda img, _k, _s: img,
        addWeighted=lambda img1, a, img2, b, g: (
            (a * img1 + b * img2 + g).clip(0, 255).astype(img1.dtype)
        ),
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
FlowHistory = optical_flow_module.FlowHistory
ProcessFrameContext = optical_flow_module.ProcessFrameContext


class TestOpticalFlowHelpers:
    def test_flow_history_respects_max_size(self):
        history = FlowHistory(max_size=2)

        history.add(1.0, 2.0, 0.1)
        history.add(2.0, 3.0, 0.1)
        history.add(3.0, 4.0, 0.1)

        assert len(history) == 2
        assert history.history[-1]["flow_x"] == 3.0

    def test_flow_history_predict_no_history_and_single_entry(self):
        history = FlowHistory()
        assert history.predict(0.1) == (0.0, 0.0)

        history.add(5.0, -2.0, 0.1)
        assert history.predict(0.2) == (5.0, -2.0)

    def test_flow_history_predict_uses_recent_trend_with_clamping(self):
        history = FlowHistory()
        history.add(0.0, 0.0, 0.1)
        history.add(100.0, -100.0, 0.1)
        history.add(200.0, -200.0, 0.1)

        x, y = history.predict(1.0)

        assert -50.0 <= x <= 50.0
        assert -50.0 <= y <= 50.0

    def test_feature_tracker_adaptive_params_and_fallback(self):
        of = OpticalFlow()
        tracker = of.feature_tracker

        tracker.consecutive_failures = 0
        assert tracker.get_adaptive_params() == tracker.base_feature_params
        tracker.consecutive_failures = 2
        assert tracker.get_adaptive_params() == tracker.relaxed_feature_params
        tracker.consecutive_failures = 3
        emergency = tracker.get_adaptive_params()
        assert emergency["maxCorners"] == 500

        assert tracker.should_use_fallback(history_len=0) is False
        assert tracker.should_use_fallback(history_len=1) is True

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
            min_threshold=7,
            search_interval=3,
        )
        params = of.get_feature_tracking_params()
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
        assert det["base_max_corners"] == 12

    def test_reset_feature_tracking_and_state(self):
        of = OpticalFlow()
        of.feature_tracker.tracked_features = np.array(
            [[[1.0, 2.0]]], dtype=np.float32
        )
        of.feature_tracker.feature_lifetime = 4
        of.feature_tracker.consecutive_failures = 2
        of.feature_tracker.feature_recovery_counter = 1
        of.flow_history.add(1.0, 2.0, 0.1)
        of.roll_vector = 10.0
        of.pitch_vector = -5.0

        of.reset_feature_tracking()
        of.reset_state()

        assert of.feature_tracker.tracked_features is None
        assert of.feature_tracker.feature_lifetime == 0
        assert of.feature_tracker.consecutive_failures == 0
        assert of.feature_tracker.feature_recovery_counter == 0
        assert len(of.flow_history) == 0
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
        of.feature_tracker.consecutive_failures = 1
        of.flow_history.add(1.5, -2.5, 0.1)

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
        of.feature_tracker.consecutive_failures = 0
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
        assert of.feature_tracker.tracked_features is None

    def test_filter_outliers_and_average_uses_weighted_average(self):
        of = OpticalFlow()
        flow_vectors = np.array(
            [[1.0, 1.0], [1.2, 0.9], [0.8, 1.1], [10.0, -10.0]],
            dtype=np.float32,
        )
        good_errors = np.array([[0.1], [0.2], [0.1], [5.0]], dtype=np.float32)

        flow_x, flow_y, filter_stats = of._filter_outliers_and_average(
            flow_vectors, good_errors
        )

        assert abs(flow_x - 1.0) < 0.25
        assert abs(flow_y - 1.0) < 0.25
        assert filter_stats["inlier_count"] >= 1
        assert 0.0 <= filter_stats["inlier_ratio"] <= 1.0

    def test_filter_outliers_and_average_falls_back_to_median(self):
        of = OpticalFlow()
        of.config.outlier_threshold = 0.0
        flow_vectors = np.array([[1.0, 3.0], [2.0, 4.0]], dtype=np.float32)
        good_errors = np.array([[1.0], [1.0]], dtype=np.float32)

        flow_x, flow_y, filter_stats = of._filter_outliers_and_average(
            flow_vectors, good_errors
        )

        assert flow_x == np.median(flow_vectors[:, 0])
        assert flow_y == np.median(flow_vectors[:, 1])
        assert filter_stats["inlier_count"] == 0

    def test_process_success_path_updates_state_and_history(self):
        of = OpticalFlow()
        of.prev_image = np.zeros((20, 20), dtype=np.uint8)
        of.prev_image_time = 1.0

        def _set_corners0(ctx):
            ctx.corners0 = np.array(
                [[[1.0, 1.0]], [[3.0, 4.0]]], dtype=np.float32
            )

        def _set_lk_results(ctx, _lk_params):
            ctx.corners1 = np.array(
                [[[2.0, 1.0]], [[4.0, 6.0]]], dtype=np.float32
            )
            ctx.st = np.array([[1], [1]], dtype=np.uint8)
            ctx.err = np.array([[0.1], [0.2]], dtype=np.float32)

        of._get_or_detect_features = _set_corners0
        of._run_lk = _set_lk_results
        of._filter_outliers_and_average = Mock(
            return_value=(
                0.5,
                -0.25,
                {
                    "inlier_count": 2,
                    "inlier_ratio": 1.0,
                    "consistency_score": 1.0,
                    "flow_spread_std": 0.0,
                    "flow_mean_abs": 0.56,
                },
            )
        )
        of.feature_tracker.update_after_lk = Mock(
            return_value={
                "tracked_after_lk_count": 2,
                "topup_requested": 0,
                "topup_need_count": 0,
                "topup_add_max": 0,
                "topup_added_count": 0,
                "topup_budget_limited": 0,
                "tracked_after_update_count": 2,
                "tracking_state": "stable",
                "lk_retry_used": 0,
            }
        )

        frame = np.zeros((20, 20), dtype=np.uint8)
        points, vx, vy, dt = of.process(frame, capture_time=1.2)

        assert points.shape == (2, 1, 2)
        assert vx.shape == (2,)
        assert vy.shape == (2,)
        assert math.isclose(dt, 0.2, rel_tol=0.0, abs_tol=1e-9)
        assert math.isclose(of.roll_vector, 0.5, rel_tol=0.0, abs_tol=1e-9)
        assert math.isclose(of.pitch_vector, -0.25, rel_tol=0.0, abs_tol=1e-9)
        assert len(of.flow_history) == 1
        assert of._last_kernel_timings["exit_reason"] == "ok"

    def test_process_with_no_valid_lk_points_uses_failure_handler(self):
        of = OpticalFlow()
        of.prev_image = np.zeros((20, 20), dtype=np.uint8)
        of.prev_image_time = 1.0

        def _set_corners0(ctx):
            ctx.corners0 = np.array(
                [[[1.0, 1.0]], [[3.0, 4.0]]], dtype=np.float32
            )

        def _set_lk_results(ctx, _lk_params):
            ctx.corners1 = np.array(
                [[[2.0, 1.0]], [[4.0, 6.0]]], dtype=np.float32
            )
            ctx.st = np.array([[0], [0]], dtype=np.uint8)
            ctx.err = np.array([[0.1], [0.2]], dtype=np.float32)

        expected = (np.array([]), np.array([]), np.array([]), 0.2)
        of._get_or_detect_features = _set_corners0
        of._run_lk = _set_lk_results
        of._handle_failure_with_optional_fallback = Mock(return_value=expected)

        result = of.process(
            np.zeros((20, 20), dtype=np.uint8), capture_time=1.2
        )

        assert result == expected
        of._handle_failure_with_optional_fallback.assert_called_once()

    def test_process_invalid_point_shapes_returns_empty_result(self):
        of = OpticalFlow()
        of.prev_image = np.zeros((20, 20), dtype=np.uint8)
        of.prev_image_time = 1.0

        def _set_corners0(ctx):
            ctx.corners0 = np.array(
                [[[1.0, 1.0]], [[3.0, 4.0]]], dtype=np.float32
            )

        def _set_lk_results(ctx, _lk_params):
            ctx.corners1 = np.array([[2.0, 1.0], [4.0, 6.0]], dtype=np.float32)
            ctx.st = np.array([[1], [1]], dtype=np.uint8)
            ctx.err = np.array([[0.1], [0.2]], dtype=np.float32)

        of._get_or_detect_features = _set_corners0
        of._run_lk = _set_lk_results
        of.feature_tracker.update_after_lk = Mock(return_value={})

        points, vx, vy, dt = of.process(
            np.zeros((20, 20), dtype=np.uint8), capture_time=1.2
        )

        assert points.size == 0
        assert vx.size == 0
        assert vy.size == 0
        assert math.isclose(dt, 0.2, rel_tol=0.0, abs_tol=1e-9)
        assert of._last_kernel_timings["exit_reason"] == "invalid_point_shapes"

    def test_process_empty_flow_vectors_returns_empty_result(self):
        of = OpticalFlow()
        of.prev_image = np.zeros((20, 20), dtype=np.uint8)
        of.prev_image_time = 1.0

        def _set_corners0(ctx):
            ctx.corners0 = np.zeros((2, 0, 2), dtype=np.float32)

        def _set_lk_results(ctx, _lk_params):
            ctx.corners1 = np.zeros((2, 0, 2), dtype=np.float32)
            ctx.st = np.array([[1], [1]], dtype=np.uint8)
            ctx.err = np.array([[0.1], [0.2]], dtype=np.float32)

        of._get_or_detect_features = _set_corners0
        of._run_lk = _set_lk_results
        of.feature_tracker.update_after_lk = Mock(return_value={})

        points, vx, vy, dt = of.process(
            np.zeros((20, 20), dtype=np.uint8), capture_time=1.2
        )

        assert points.size == 0
        assert vx.size == 0
        assert vy.size == 0
        assert math.isclose(dt, 0.2, rel_tol=0.0, abs_tol=1e-9)
        assert of._last_kernel_timings["exit_reason"] == "empty_flow_vectors"

    def test_get_last_kernel_timings_and_placeholder_methods(self):
        of = OpticalFlow()

        assert of.get_last_kernel_timings() is None
        assert of.get_flow_points() is None
        assert of.get_stabilized_frame() is None
        assert asyncio.run(of.wait_started()) is None

    def test_compute_flow_divergence_handles_small_inputs(self):
        of = OpticalFlow()
        good_old = np.array([[1.0, 1.0], [2.0, 2.0]], dtype=np.float32)
        flow_vectors = np.array([[0.1, 0.1], [0.1, 0.1]], dtype=np.float32)

        div = of._compute_flow_divergence(good_old, flow_vectors, (100, 100))

        assert div == 0.0

    def test_compute_flow_divergence_filters_center_points(self):
        of = OpticalFlow()
        good_old = np.array(
            [[50.0, 50.0], [50.5, 50.5], [51.0, 51.0]],
            dtype=np.float32,
        )
        flow_vectors = np.array(
            [[0.2, 0.2], [0.2, 0.2], [0.2, 0.2]],
            dtype=np.float32,
        )

        div = of._compute_flow_divergence(good_old, flow_vectors, (100, 100))

        assert div == 0.0

    def test_compute_flow_divergence_returns_mean_and_getter(self):
        of = OpticalFlow()
        good_old = np.array(
            [[10.0, 10.0], [90.0, 10.0], [10.0, 90.0], [90.0, 90.0]],
            dtype=np.float32,
        )
        flow_vectors = np.array(
            [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]],
            dtype=np.float32,
        )

        div = of._compute_flow_divergence(good_old, flow_vectors, (100, 100))

        assert isinstance(div, float)
        assert div > 0.0
        of.divergence = div
        assert of.get_divergence() == div

    def test_run_lk_uses_retry_when_it_improves_valid_count(self):
        of = OpticalFlow()
        of.prev_image = np.zeros((20, 20), dtype=np.uint8)
        of._init_process_timings()
        of.config.rev_flow_enabled = False
        of.config.lk.retry_enabled = True
        of.config.lk.retry_min_valid_points = 2

        ctx = ProcessFrameContext(
            curr_image_grey=np.zeros((20, 20), dtype=np.uint8),
            capture_time=1.0,
            corners0=np.array(
                [[[1.0, 1.0]], [[2.0, 2.0]], [[3.0, 3.0]]],
                dtype=np.float32,
            ),
        )

        with patch(
            "GDCOpticalSensors.kernel.optical_flow.cv2.calcOpticalFlowPyrLK",
            side_effect=[
                (
                    np.array(
                        [[[1.1, 1.0]], [[2.1, 2.0]], [[3.1, 3.0]]],
                        dtype=np.float32,
                    ),
                    np.array([[1], [0], [0]], dtype=np.uint8),
                    np.array([[0.1], [0.1], [0.1]], dtype=np.float32),
                ),
                (
                    np.array(
                        [[[1.2, 1.0]], [[2.2, 2.0]], [[3.2, 3.0]]],
                        dtype=np.float32,
                    ),
                    np.array([[1], [1], [0]], dtype=np.uint8),
                    np.array([[0.1], [0.1], [0.1]], dtype=np.float32),
                ),
            ],
        ):
            of._run_lk(ctx, of._lk_params())

        assert int(np.sum(ctx.st)) == 2
        assert of._last_kernel_timings["lk_retry_used"] == 1
        assert of._last_kernel_timings["lk_valid_count"] == 2

    def test_handle_failure_without_fallback_uses_debug_reset_branch(self):
        of = OpticalFlow()
        of._init_process_timings()
        of.feature_tracker.should_use_fallback = Mock(return_value=False)

        ctx = ProcessFrameContext(
            curr_image_grey=np.zeros((10, 10), dtype=np.uint8),
            capture_time=1.0,
            dt=0.2,
        )
        points, vx, vy, dt = of._handle_failure_with_optional_fallback(
            ctx,
            fallback_exit_reason="unused",
            fallback_log_prefix="unused",
            reset_exit_reason="reset_debug",
            reset_log_message="debug reset path",
            reset_log_level="debug",
        )

        assert points.size == 0
        assert vx.size == 0
        assert vy.size == 0
        assert dt == 0.2
        assert of._last_kernel_timings["tracking_reset"] == 1
        assert of._last_kernel_timings["exit_reason"] == "reset_debug"
