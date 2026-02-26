"""Tests for rangefinder fusion controller logic."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

from GDCOpticalSensors.platforms.lidar.switcher import (
    RangefinderFusionController,
)
from GDCOpticalSensors.platforms.types.data import RangefinderData


def make_config(enabled: bool = True):
    selector = SimpleNamespace(
        max_age_ms=500,
        min_quality=50,
        prefer_sensor_ids=[10, 20],
    )
    fusion = SimpleNamespace(
        enabled=enabled,
        blend_start_cm=200,
        blend_end_cm=400,
        short_range_off_cm=700,
        short_max_age_ms=0,
        long_max_age_ms=0,
        long_min_valid_cm=300,
        debug_line_enabled=False,
        debug_line_period_ms=200,
        debug_line_width=160,
    )
    return SimpleNamespace(
        rangefinder=SimpleNamespace(selector=selector, fusion=fusion)
    )


def make_data(
    *,
    sensor_id: int,
    distance_cm: int,
    source: str | None,
    quality: int | None = 100,
) -> RangefinderData:
    return RangefinderData(
        time_usec=1,
        sensor_id=sensor_id,
        distance_cm=distance_cm,
        min_distance_cm=30,
        max_distance_cm=1200,
        orientation=0,
        covariance=10,
        sensor_type=1,
        quality=quality,
        source=source,
    )


class TestSwitcherHelpers:
    def test_max_age_uses_selector_fallback_when_override_is_zero(self):
        c = RangefinderFusionController(make_config())
        assert c._max_age_s("short") == 0.5
        assert c._max_age_s("long") == 0.5

    def test_classify_source_uses_source_and_sensor_ids(self):
        c = RangefinderFusionController(make_config())

        assert (
            c._classify_source(
                make_data(sensor_id=1, distance_cm=1, source="mav_of")
            )
            == "short"
        )
        assert (
            c._classify_source(
                make_data(sensor_id=1, distance_cm=1, source="lidar2000")
            )
            == "long"
        )
        assert (
            c._classify_source(
                make_data(sensor_id=10, distance_cm=1, source=None)
            )
            == "long"
        )
        assert (
            c._classify_source(
                make_data(sensor_id=20, distance_cm=1, source=None)
            )
            == "short"
        )
        assert (
            c._classify_source(
                make_data(sensor_id=99, distance_cm=1, source=None)
            )
            == "unknown"
        )

    def test_quality_rules_allow_none_and_reject_low(self):
        c = RangefinderFusionController(make_config())
        assert c._is_quality_ok(
            make_data(
                sensor_id=1, distance_cm=1, source="mav_of", quality=None
            )
        )
        assert not c._is_quality_ok(
            make_data(sensor_id=1, distance_cm=1, source="mav_of", quality=10)
        )

    def test_blend_weight_and_mode_thresholds(self):
        c = RangefinderFusionController(make_config())
        assert c._compute_blend_weight(100) == 0.0
        assert c._compute_blend_weight(300) == 0.5
        assert c._compute_blend_weight(500) == 1.0

        assert c._mode_from_long(150) == "LOW"
        assert c._mode_from_long(300) == "BLEND"
        assert c._mode_from_long(500) == "LONG"
        assert c._mode_from_long(750) == "S_OFF"

    def test_fuse_clamps_result_and_marks_source(self):
        c = RangefinderFusionController(make_config())
        short = make_data(sensor_id=20, distance_cm=1000, source="mav_of")
        long = make_data(sensor_id=10, distance_cm=5000, source="lidar2000")
        short.max_distance_cm = 900
        long.max_distance_cm = 950

        fused = c._fuse(short, long)

        assert fused.distance_cm == 950
        assert fused.source == "rangefinder_fused"
        assert fused.sensor_id == 10

    def test_fuse_and_weight_when_blend_window_invalid(self):
        cfg = make_config()
        cfg.rangefinder.fusion.blend_start_cm = 500
        cfg.rangefinder.fusion.blend_end_cm = 400
        c = RangefinderFusionController(cfg)
        short = make_data(sensor_id=20, distance_cm=100, source="mav_of")
        long = make_data(sensor_id=10, distance_cm=200, source="lidar2000")

        fused = c._fuse(short, long)
        w = c._compute_blend_weight(250)

        assert fused.distance_cm == 200
        assert w == 1.0

    def test_get_mode_change_reason_branches(self):
        c = RangefinderFusionController(make_config())
        c._short = SimpleNamespace(
            data=make_data(sensor_id=20, distance_cm=150, source="mav_of")
        )
        c._long = SimpleNamespace(
            data=make_data(sensor_id=10, distance_cm=250, source="lidar2000")
        )

        assert "short-range устарел" in c._get_mode_change_reason(
            "LOW", "ONLY_L", False, True
        )
        assert "long-range устарел" in c._get_mode_change_reason(
            "LOW", "ONLY_S", True, False
        )
        assert "оба датчика устарели" in c._get_mode_change_reason(
            "LOW", "NONE", False, False
        )
        assert "снова свежий" in c._get_mode_change_reason(
            "ONLY_L", "LOW", True, False
        )
        assert "снова свежий" in c._get_mode_change_reason(
            "ONLY_S", "LOW", False, True
        )
        assert "в зоне смешивания" in c._get_mode_change_reason(
            "LOW", "BLEND", True, True
        )
        assert ">= blend_end" in c._get_mode_change_reason(
            "LOW", "LONG", True, True
        )
        assert ">= short_off" in c._get_mode_change_reason(
            "LONG", "S_OFF", True, True
        )

    def test_debug_line_emits_formatted_log(self):
        cfg = make_config()
        cfg.rangefinder.fusion.debug_line_enabled = True
        cfg.rangefinder.fusion.debug_line_period_ms = 1
        c = RangefinderFusionController(cfg)
        c.logger = Mock()
        c._short = SimpleNamespace(
            data=make_data(sensor_id=20, distance_cm=120, source="mav_of"),
            arrival_ts=0.0,
        )
        c._long = SimpleNamespace(
            data=make_data(sensor_id=10, distance_cm=450, source="lidar2000"),
            arrival_ts=0.0,
        )

        c._debug_line(
            now=1.0,
            mode="BLEND",
            w=0.5,
            selected=make_data(
                sensor_id=10, distance_cm=300, source="rangefinder_fused"
            ),
            short_ok=True,
            long_ok=True,
        )

        c.logger.info.assert_called_once()

    def test_debug_line_early_return_due_to_period(self):
        cfg = make_config()
        cfg.rangefinder.fusion.debug_line_enabled = True
        cfg.rangefinder.fusion.debug_line_period_ms = 500
        c = RangefinderFusionController(cfg)
        c.logger = Mock()
        c._dbg_last_print_ts = 10.0

        c._debug_line(
            now=10.1,
            mode="LOW",
            w=None,
            selected=None,
            short_ok=False,
            long_ok=False,
        )

        c.logger.info.assert_not_called()

    def test_get_mode_change_reason_low_fall_and_unknown(self):
        c = RangefinderFusionController(make_config())
        c._short = SimpleNamespace(
            data=make_data(sensor_id=20, distance_cm=100, source="mav_of")
        )
        c._long = SimpleNamespace(
            data=make_data(sensor_id=10, distance_cm=150, source="lidar2000")
        )

        reason = c._get_mode_change_reason("LOW", "LOW", True, True)
        assert "упал ниже blend_start" in reason
        assert (
            c._get_mode_change_reason("x", "y", False, False) == "неизвестно"
        )


class TestSwitcherHandleData:
    def test_handle_data_fusion_disabled_passes_short_and_long(self):
        c = RangefinderFusionController(make_config(enabled=False))
        c.logger = Mock()

        short = make_data(sensor_id=20, distance_cm=120, source="mav_of")
        long = make_data(sensor_id=10, distance_cm=450, source="lidar2000")

        out_short = c.handle_data(short, arrival_ts=10.0)
        out_long = c.handle_data(long, arrival_ts=11.0)

        assert out_short is short
        assert out_long is long

    def test_handle_data_enabled_rejects_bad_input(self):
        c = RangefinderFusionController(make_config(enabled=True))
        c.logger = Mock()

        low_quality = make_data(
            sensor_id=20, distance_cm=100, source="mav_of", quality=1
        )
        zero_distance = make_data(
            sensor_id=20, distance_cm=0, source="mav_of", quality=100
        )
        invalid_long = make_data(
            sensor_id=10, distance_cm=200, source="lidar2000", quality=100
        )

        assert c.handle_data(low_quality, arrival_ts=10.0) is None
        assert c.handle_data(zero_distance, arrival_ts=10.0) is None
        assert c.handle_data(invalid_long, arrival_ts=10.0) is None

    def test_handle_data_enabled_only_short_mode(self):
        c = RangefinderFusionController(make_config(enabled=True))
        c.logger = Mock()
        short = make_data(sensor_id=20, distance_cm=150, source="mav_of")

        with patch(
            "GDCOpticalSensors.platforms.lidar.switcher.time.perf_counter",
            return_value=100.1,
        ):
            out = c.handle_data(short, arrival_ts=100.0)

        assert out is short

    def test_handle_data_enabled_only_long_mode(self):
        c = RangefinderFusionController(make_config(enabled=True))
        c.logger = Mock()
        long = make_data(sensor_id=10, distance_cm=450, source="lidar2000")

        with patch(
            "GDCOpticalSensors.platforms.lidar.switcher.time.perf_counter",
            return_value=200.1,
        ):
            out = c.handle_data(long, arrival_ts=200.0)

        assert out is long

    def test_handle_data_enabled_blend_mode_returns_fused(self):
        c = RangefinderFusionController(make_config(enabled=True))
        c.logger = Mock()
        short = make_data(sensor_id=20, distance_cm=180, source="mav_of")
        long = make_data(sensor_id=10, distance_cm=300, source="lidar2000")

        with patch(
            "GDCOpticalSensors.platforms.lidar.switcher.time.perf_counter",
            side_effect=[10.0, 10.2],
        ):
            c.handle_data(short, arrival_ts=10.0)
            out = c.handle_data(long, arrival_ts=10.2)

        assert out is not None
        assert out.source == "rangefinder_fused"
        assert 180 <= out.distance_cm <= 300

    def test_get_latest_readings(self):
        c = RangefinderFusionController(make_config(enabled=True))
        c.logger = Mock()
        short = make_data(sensor_id=20, distance_cm=123, source="mav_of")
        long = make_data(sensor_id=10, distance_cm=456, source="lidar2000")

        with patch(
            "GDCOpticalSensors.platforms.lidar.switcher.time.perf_counter",
            side_effect=[1.0, 1.1],
        ):
            c.handle_data(short, arrival_ts=1.0)
            c.handle_data(long, arrival_ts=1.1)

        short_dist, long_dist = c.get_latest_readings()
        assert short_dist == 123
        assert long_dist == 456

    def test_handle_data_disabled_returns_none_for_unknown_source(self):
        c = RangefinderFusionController(make_config(enabled=False))
        c.logger = Mock()
        unknown = make_data(sensor_id=999, distance_cm=100, source=None)

        out = c.handle_data(unknown, arrival_ts=1.0)

        assert out is None

    def test_handle_data_enabled_rejects_unknown_source(self):
        c = RangefinderFusionController(make_config(enabled=True))
        c.logger = Mock()
        unknown = make_data(sensor_id=999, distance_cm=400, source=None)

        out = c.handle_data(unknown, arrival_ts=1.0)

        assert out is None

    def test_handle_data_enabled_low_and_s_off_modes(self):
        cfg = make_config(enabled=True)
        cfg.rangefinder.fusion.long_min_valid_cm = 1
        c = RangefinderFusionController(cfg)
        c.logger = Mock()
        short = make_data(sensor_id=20, distance_cm=180, source="mav_of")
        low_long = make_data(sensor_id=10, distance_cm=200, source="lidar2000")
        high_long = make_data(
            sensor_id=10, distance_cm=800, source="lidar2000"
        )

        with patch(
            "GDCOpticalSensors.platforms.lidar.switcher.time.perf_counter",
            side_effect=[10.0, 10.1, 10.2],
        ):
            c.handle_data(short, arrival_ts=10.0)
            low_out = c.handle_data(low_long, arrival_ts=10.1)
            high_out = c.handle_data(high_long, arrival_ts=10.2)

        assert low_out.distance_cm == 180
        assert high_out.distance_cm == 800

    def test_handle_data_enabled_returns_none_when_both_data_stale(self):
        c = RangefinderFusionController(make_config(enabled=True))
        c.logger = Mock()
        short = make_data(sensor_id=20, distance_cm=180, source="mav_of")
        long = make_data(sensor_id=10, distance_cm=350, source="lidar2000")

        with patch(
            "GDCOpticalSensors.platforms.lidar.switcher.time.perf_counter",
            side_effect=[10.0, 10.1, 20.0],
        ):
            c.handle_data(short, arrival_ts=10.0)
            c.handle_data(long, arrival_ts=10.1)
            out = c.handle_data(long, arrival_ts=10.1)

        assert out is None

    def test_handle_data_periodic_debug_branch_with_should_log(self):
        cfg = make_config(enabled=True)
        cfg.rangefinder.fusion.long_min_valid_cm = 1
        c = RangefinderFusionController(cfg)
        c.logger = Mock()
        c._log_every_n_messages = 1

        short = make_data(sensor_id=20, distance_cm=120, source="mav_of")
        long = make_data(sensor_id=10, distance_cm=500, source="lidar2000")
        with patch(
            "GDCOpticalSensors.platforms.lidar.switcher.time.perf_counter",
            side_effect=[1.0, 1.1],
        ):
            c.handle_data(short, arrival_ts=1.0)
            c.handle_data(long, arrival_ts=1.1)

        # should_log=True emits debug when both sensors are available.
        c.logger.debug.assert_called()
