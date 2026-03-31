"""Unit tests for flight controller command and control logic."""

import csv
from types import SimpleNamespace
from unittest.mock import Mock, patch

from GDCOpticalSensors.platforms.mav.flight_controller import (
    MavLinkFlightController,
)
from GDCOpticalSensors.platforms.types.data import (
    CommandType,
    LedControlInputData,
    OpticalFlowData,
    RangefinderData,
)


def build_controller_stub() -> MavLinkFlightController:
    """Create controller object without heavy constructor side effects."""
    controller = object.__new__(MavLinkFlightController)
    controller._mailbox = Mock()
    controller._previous_armed = False
    controller._armed = False
    controller._of_command_resend_period_s = 1.0
    controller._last_of_command_type = None
    controller._last_of_command_sent_s = None
    controller.logger = Mock()
    controller._fc_online_last_time_s = None
    controller._fc_online = True
    controller._heartbeat_timeout_s = 5.0
    controller._reconnect_enabled = True
    controller._reconnect_timeout_s = 3.0
    controller._reconnect_delay_s = 2.0
    controller._last_reconnect_attempt_s = None
    controller._fc_offline_start_s = None
    controller._led_enabled = False
    controller._led_cfg = SimpleNamespace(enabled=False)
    controller._rangefinder_controller = SimpleNamespace(
        _short=None,
        _long=None,
        _last_mode="none",
        _is_fresh=lambda *_args, **_kwargs: False,
    )
    controller._last_optical_flow_x = None
    controller._last_optical_flow_y = None
    controller._last_optical_flow_quality = None
    controller._last_optical_flow_time_usec = None
    controller._last_optical_flow_sent_monotonic_s = None
    controller._last_frame_to_fc_latency_ms = None
    controller._frame_latency_csv_path = None
    controller._rangefinder_debug_csv_path = None
    controller._config = SimpleNamespace(
        fc=SimpleNamespace(frame_latency_csv_path=None)
    )
    controller._conn = Mock()
    controller._conn.mav = Mock()
    return controller


class TestOpticalFlowControlCommand:
    def test_first_callback_sends_suspend_immediately(self, monkeypatch):
        controller = build_controller_stub()
        monkeypatch.setattr(
            "GDCOpticalSensors.platforms.mav.flight_controller.time.monotonic",
            lambda: 10.0,
        )

        controller._optical_flow_control_callback()

        controller._mailbox.put_output.assert_called_once()
        sent_msg = controller._mailbox.put_output.call_args.args[0]
        assert sent_msg.get_type() == "command"
        assert sent_msg.get_data() == CommandType.SUSPEND
        assert controller._last_of_command_type == CommandType.SUSPEND
        assert controller._last_of_command_sent_s == 10.0

    def test_no_resend_before_period_if_state_unchanged(self, monkeypatch):
        controller = build_controller_stub()
        controller._last_of_command_type = CommandType.SUSPEND
        controller._last_of_command_sent_s = 10.0

        monkeypatch.setattr(
            "GDCOpticalSensors.platforms.mav.flight_controller.time.monotonic",
            lambda: 10.5,
        )
        controller._optical_flow_control_callback()

        controller._mailbox.put_output.assert_not_called()

    def test_periodic_resend_after_one_second(self, monkeypatch):
        controller = build_controller_stub()
        controller._last_of_command_type = CommandType.SUSPEND
        controller._last_of_command_sent_s = 10.0

        monkeypatch.setattr(
            "GDCOpticalSensors.platforms.mav.flight_controller.time.monotonic",
            lambda: 11.1,
        )
        controller._optical_flow_control_callback()

        controller._mailbox.put_output.assert_called_once()
        sent_msg = controller._mailbox.put_output.call_args.args[0]
        assert sent_msg.get_data() == CommandType.SUSPEND
        assert controller._last_of_command_sent_s == 11.1

    def test_state_change_sends_resume_immediately(self, monkeypatch):
        controller = build_controller_stub()
        controller._previous_armed = False
        controller._armed = True
        controller._last_of_command_type = CommandType.SUSPEND
        controller._last_of_command_sent_s = 10.0

        monkeypatch.setattr(
            "GDCOpticalSensors.platforms.mav.flight_controller.time.monotonic",
            lambda: 10.2,
        )
        controller._optical_flow_control_callback()

        controller._mailbox.put_output.assert_called_once()
        sent_msg = controller._mailbox.put_output.call_args.args[0]
        assert sent_msg.get_data() == CommandType.RESUME
        assert controller._previous_armed is True
        assert controller._last_of_command_type == CommandType.RESUME


class TestHeartbeatAndReconnect:
    def test_handler_heartbeat_updates_armed_state(self, monkeypatch):
        controller = build_controller_stub()
        msg = Mock()
        msg.id = 0
        msg.get_srcSystem.return_value = 1
        msg.get_srcComponent.return_value = 1
        msg.base_mode = 0x80

        mavlink_mod = (
            "GDCOpticalSensors.platforms.mav.flight_controller.mavutil.mavlink"
            ".MAVLINK_MSG_ID_HEARTBEAT"
        )
        monkeypatch.setattr(mavlink_mod, 0)
        monkeypatch.setattr(
            "GDCOpticalSensors.platforms.mav.flight_controller.time.monotonic",
            lambda: 100.0,
        )

        controller._handler_heartbeat_callback(msg)

        assert controller._armed is True
        assert controller._fc_online_last_time_s == 100.0

    def test_handler_heartbeat_ignores_non_fc_source(self, monkeypatch):
        controller = build_controller_stub()
        msg = Mock()
        msg.id = 0
        msg.get_srcSystem.return_value = 42
        msg.get_srcComponent.return_value = 1
        msg.base_mode = 0x80

        mavlink_mod = (
            "GDCOpticalSensors.platforms.mav.flight_controller.mavutil.mavlink"
            ".MAVLINK_MSG_ID_HEARTBEAT"
        )
        monkeypatch.setattr(mavlink_mod, 0)

        controller._handler_heartbeat_callback(msg)

        assert controller._fc_online_last_time_s is None
        assert controller._armed is False

    def test_check_fc_online_marks_offline_and_tries_reconnect(
        self, monkeypatch
    ):
        controller = build_controller_stub()
        controller._fc_online_last_time_s = 10.0
        controller._fc_online = True
        controller._try_reconnect = Mock()

        monkeypatch.setattr(
            "GDCOpticalSensors.platforms.mav.flight_controller.time.monotonic",
            lambda: 20.5,
        )
        controller._check_fc_online()

        assert controller._fc_online is False
        controller._try_reconnect.assert_called_once()

    def test_try_reconnect_success_resets_offline_timer(self):
        controller = build_controller_stub()
        controller.reconnect = Mock(return_value=True)
        controller._fc_offline_start_s = 0.0
        controller._try_reconnect(current_time=5.0)

        assert controller._last_reconnect_attempt_s == 5.0
        assert controller._fc_offline_start_s == 5.0

    def test_try_reconnect_failure_keeps_state_for_retry(self):
        controller = build_controller_stub()
        controller.reconnect = Mock(return_value=False)
        controller._fc_offline_start_s = 0.0
        controller._try_reconnect(current_time=5.0)

        assert controller._last_reconnect_attempt_s == 5.0
        assert controller._fc_offline_start_s == 0.0

    def test_check_fc_online_recovers_and_resets_timers(self, monkeypatch):
        controller = build_controller_stub()
        controller._fc_online = False
        controller._fc_online_last_time_s = 9.8
        controller._last_reconnect_attempt_s = 5.0
        controller._fc_offline_start_s = 4.0
        controller._try_reconnect = Mock()

        monkeypatch.setattr(
            "GDCOpticalSensors.platforms.mav.flight_controller.time.monotonic",
            lambda: 10.0,
        )

        controller._check_fc_online()

        assert controller._fc_online is True
        assert controller._fc_offline_start_s is None
        assert controller._last_reconnect_attempt_s is None
        controller._try_reconnect.assert_not_called()

    def test_try_reconnect_sets_offline_start_on_first_call(self):
        controller = build_controller_stub()
        controller._fc_offline_start_s = None
        controller.reconnect = Mock()

        controller._try_reconnect(current_time=10.0)

        assert controller._fc_offline_start_s == 10.0
        controller.reconnect.assert_not_called()

    def test_try_reconnect_respects_timeout_and_delay(self):
        controller = build_controller_stub()
        controller.reconnect = Mock(return_value=True)
        controller._fc_offline_start_s = 8.5
        controller._reconnect_timeout_s = 3.0
        controller._last_reconnect_attempt_s = 10.0
        controller._reconnect_delay_s = 2.0

        # Offline too short => no reconnect
        controller._try_reconnect(current_time=10.0)
        # Delay not elapsed => no reconnect
        controller._try_reconnect(current_time=11.0)

        controller.reconnect.assert_not_called()


class TestMailboxAndProcessing:
    def test_write_frame_latency_csv_returns_when_path_is_not_configured(self):
        controller = build_controller_stub()
        controller._config.fc.frame_latency_csv_path = None

        controller._write_frame_latency_csv(
            frame_received_ns=100,
            processing_finished_ns=120,
            fc_received_ns=130,
            fc_sent_ns=150,
        )

        controller.logger.debug.assert_not_called()

    def test_write_frame_latency_csv_writes_header_and_row(self, tmp_path):
        controller = build_controller_stub()
        csv_path = tmp_path / "frame_latency.csv"
        controller._frame_latency_csv_path = str(csv_path)

        controller._write_frame_latency_csv(
            frame_received_ns=1_000_000_000,
            processing_finished_ns=1_015_000_000,
            fc_received_ns=1_025_000_000,
            fc_sent_ns=1_030_000_000,
        )

        with csv_path.open("r", encoding="utf-8", newline="") as file:
            rows = list(csv.reader(file))

        assert rows[0] == [
            "frame_received_ns",
            "processing_finished_ns",
            "fc_received_ns",
            "fc_sent_ns",
            "processing_ms",
            "transfer_ms",
            "fc_ms",
            "total_ms",
        ]
        assert rows[1][0:4] == [
            "1000000000",
            "1015000000",
            "1025000000",
            "1030000000",
        ]
        assert rows[1][4:] == ["15.0", "10.0", "5.0", "30.0"]

    def test_write_frame_latency_csv_logs_debug_on_io_error(self):
        controller = build_controller_stub()
        controller._frame_latency_csv_path = "/tmp/frame_latency.csv"

        with patch(
            "GDCOpticalSensors.platforms.mav.flight_controller.open",
            side_effect=OSError("disk full"),
        ):
            controller._write_frame_latency_csv(
                frame_received_ns=100,
                processing_finished_ns=120,
                fc_received_ns=130,
                fc_sent_ns=150,
            )

        controller.logger.debug.assert_called_once()

    def test_write_rangefinder_debug_csv_returns_when_path_not_set(self):
        controller = build_controller_stub()
        data = RangefinderData(
            time_usec=1,
            sensor_id=1,
            distance_cm=100,
            min_distance_cm=10,
            max_distance_cm=500,
            orientation=0,
            covariance=0,
            sensor_type=0,
            quality=120,
            source="short",
        )

        controller._write_rangefinder_debug_csv(data)

        controller.logger.debug.assert_not_called()

    def test_write_rangefinder_debug_csv_writes_header_and_row(self, tmp_path):
        controller = build_controller_stub()
        csv_path = tmp_path / "rangefinder_debug.csv"
        controller._rangefinder_debug_csv_path = str(csv_path)
        controller._fc_online_last_time_s = 10.0
        controller._heartbeat_timeout_s = 5.0
        controller._armed = True
        short_data = RangefinderData(
            time_usec=111000,
            sensor_id=10,
            distance_cm=120,
            min_distance_cm=10,
            max_distance_cm=500,
            orientation=0,
            covariance=0,
            sensor_type=0,
            quality=190,
            source="mav_of",
        )
        long_data = RangefinderData(
            time_usec=222000,
            sensor_id=11,
            distance_cm=330,
            min_distance_cm=20,
            max_distance_cm=4000,
            orientation=0,
            covariance=0,
            sensor_type=0,
            quality=210,
            source="lidar2000",
        )
        controller._rangefinder_controller._short = SimpleNamespace(
            data=short_data,
            arrival_ts=11.5,
        )
        controller._rangefinder_controller._long = SimpleNamespace(
            data=long_data,
            arrival_ts=10.8,
        )
        controller._rangefinder_controller._last_mode = "BLEND"
        controller._rangefinder_controller._is_fresh = (
            lambda _tr, _now, kind: kind == "short"
        )
        data = RangefinderData(
            time_usec=123456,
            sensor_id=7,
            distance_cm=321,
            min_distance_cm=20,
            max_distance_cm=1000,
            orientation=0,
            covariance=0,
            sensor_type=0,
            quality=200,
            source="rangefinder_fused",
        )

        with (
            patch(
                "GDCOpticalSensors.platforms.mav."
                "flight_controller.time.monotonic",
                return_value=12.0,
            ),
            patch(
                "GDCOpticalSensors.platforms.mav."
                "flight_controller.time.time_ns",
                return_value=999999,
            ),
            patch(
                "GDCOpticalSensors.platforms.mav."
                "flight_controller.time.perf_counter",
                return_value=12.0,
            ),
        ):
            controller._write_rangefinder_debug_csv(data)

        with csv_path.open("r", encoding="utf-8", newline="") as file:
            rows = list(csv.reader(file))

        assert rows[0][0:5] == [
            "timestamp_ns",
            "mode",
            "short_distance_cm",
            "short_quality",
            "short_age_ms",
        ]
        assert rows[1][0:5] == ["999999", "BLEND", "120", "190", "500"]
        row_map = dict(zip(rows[0], rows[1]))
        assert row_map["short_fresh"] == "1"
        assert row_map["long_distance_cm"] == "330"
        assert row_map["long_quality"] == "210"
        assert int(row_map["long_age_ms"]) in (1199, 1200)
        assert row_map["long_fresh"] == "0"
        assert row_map["selected_distance_cm"] == "321"
        assert row_map["selected_quality"] == "200"
        assert row_map["selected_source"] == "rangefinder_fused"
        assert row_map["selected_sensor_id"] == "7"
        assert row_map["selected_time_usec"] == "123456"
        assert row_map["selected_min_distance_cm"] == "20"
        assert row_map["selected_max_distance_cm"] == "1000"
        assert row_map["armed"] == "1"
        assert row_map["fc_online"] == "1"

    def test_mailbox_callback_ignores_empty_and_unknown_message_type(self):
        controller = build_controller_stub()
        controller._handle_rangefinder = Mock()
        controller._process_optical_flow_message = Mock()
        unknown = Mock()
        unknown.get_type.return_value = "x"
        controller._mailbox.get_input_wait.side_effect = [None, unknown]

        controller._mailbox_callback()
        controller._mailbox_callback()

        controller._handle_rangefinder.assert_not_called()
        controller._process_optical_flow_message.assert_not_called()

    def test_mailbox_callback_dispatches_rangefinder(self):
        controller = build_controller_stub()
        msg = Mock()
        msg.get_type.return_value = "rangefinder"
        controller._mailbox.get_input_wait.return_value = msg
        controller._handle_rangefinder = Mock()
        controller._process_optical_flow_message = Mock()

        controller._mailbox_callback()

        controller._handle_rangefinder.assert_called_once_with(msg)
        controller._process_optical_flow_message.assert_not_called()

    def test_mailbox_callback_dispatches_optical_flow(self):
        controller = build_controller_stub()
        msg = Mock()
        msg.get_type.return_value = "optical_flow_camera"
        controller._mailbox.get_input_wait.return_value = msg
        controller._handle_rangefinder = Mock()
        controller._process_optical_flow_message = Mock()

        controller._mailbox_callback()

        controller._process_optical_flow_message.assert_called_once_with(msg)
        controller._handle_rangefinder.assert_not_called()

    def test_process_optical_flow_message_updates_last_values(self):
        controller = build_controller_stub()
        data = OpticalFlowData(
            time_usec=500,
            sensor_id=0,
            flow_x=1.23,
            flow_y=-0.4,
            flow_comp_m_x=0,
            flow_comp_m_y=0,
            ground_distance=0,
            quality=77,
            processing_finished_time_ns=900,
        )
        msg = Mock()
        msg.get_data.return_value = data
        msg.get_timestamp.return_value = 500
        controller._conn.mav.optical_flow_encode.return_value = "encoded"
        controller._write_frame_latency_csv = Mock()

        fc_time_ns_path = (
            "GDCOpticalSensors.platforms.mav.flight_controller." "time.time_ns"
        )
        fc_monotonic_path = (
            "GDCOpticalSensors.platforms.mav.flight_controller."
            "time.monotonic"
        )
        with (
            patch(
                fc_time_ns_path,
                side_effect=[1000, 1500],
            ),
            patch(
                fc_monotonic_path,
                return_value=123.0,
            ),
        ):
            controller._process_optical_flow_message(msg)

        controller._conn.mav.send.assert_called_once_with("encoded")
        assert controller._last_optical_flow_x == 123
        assert controller._last_optical_flow_y == -40
        assert controller._last_optical_flow_quality == 77
        assert controller._last_optical_flow_time_usec == 0
        assert controller._last_frame_to_fc_latency_ms == 0.001
        assert controller._last_optical_flow_sent_monotonic_s == 123.0
        controller._write_frame_latency_csv.assert_called_once_with(
            500, 900, 1000, 1500
        )

    def test_calculate_min_max_distances_clamps_uint16(self):
        controller = build_controller_stub()
        data = RangefinderData(
            time_usec=0,
            sensor_id=1,
            distance_cm=0,
            min_distance_cm=-10,
            max_distance_cm=100000,
            orientation=0,
            covariance=0,
            sensor_type=0,
        )

        min_distance, max_distance = controller._calculate_min_max_distances(
            data
        )

        assert min_distance == 0
        assert max_distance == 65535

    def test_rangefinder_from_mavlink_maps_fields(self):
        controller = build_controller_stub()
        mav_msg = SimpleNamespace(
            id=2,
            time_usec=10,
            min_distance=5,
            max_distance=400,
            current_distance=50,
            orientation=1,
            covariance=3,
            type=2,
            signal_quality=80,
            source="test",
        )

        out = controller._rangefinder_from_mavlink(mav_msg, arrival_ts=12.0)

        assert out.sensor_id == 2
        assert out.time_usec == 10
        assert out.distance_cm == 50
        assert out.min_distance_cm == 5
        assert out.max_distance_cm == 400
        assert out.quality == 80

    def test_log_rangefinder_status_does_not_raise(self):
        controller = build_controller_stub()
        controller._log_rangefinder_status()
        controller.logger.info.assert_called()

    def test_handle_rangefinder_with_tuple_and_non_rangefinder_first_item(
        self,
    ):
        controller = build_controller_stub()
        controller._rangefinder_controller.handle_data = Mock(
            return_value=None
        )
        msg = Mock()
        msg.get_timestamp.return_value = 1.5
        msg.get_data.return_value = (
            SimpleNamespace(current_distance=50),
            object(),
        )
        controller._rangefinder_from_mavlink = Mock(
            return_value=RangefinderData(
                time_usec=1,
                sensor_id=1,
                distance_cm=50,
                min_distance_cm=1,
                max_distance_cm=100,
                orientation=0,
                covariance=0,
                sensor_type=0,
            )
        )

        controller._handle_rangefinder(msg)

        controller._rangefinder_from_mavlink.assert_called_once()
        controller._send_rangefinder = Mock()

    def test_handle_rangefinder_logs_warning_when_data_unparsed(self):
        controller = build_controller_stub()
        msg = Mock()
        msg.get_timestamp.return_value = 2.0
        msg.get_data.return_value = None
        controller._rangefinder_from_mavlink = Mock(return_value=None)

        controller._handle_rangefinder(msg)

        controller.logger.warning.assert_called_once()

    def test_send_rangefinder_clamps_and_sends(self):
        controller = build_controller_stub()
        data = RangefinderData(
            time_usec=2**40,
            sensor_id=999,
            distance_cm=70000,
            min_distance_cm=-5,
            max_distance_cm=100000,
            orientation=999,
            covariance=999,
            sensor_type=999,
        )

        controller._send_rangefinder(data)

        controller._conn.mav.distance_sensor_send.assert_called_once()
        kwargs = controller._conn.mav.distance_sensor_send.call_args.kwargs
        assert 0 <= kwargs["time_boot_ms"] <= 0xFFFFFFFF
        assert kwargs["min_distance"] == 0
        assert kwargs["max_distance"] == 65535
        assert kwargs["current_distance"] == 65535
        assert kwargs["type"] == 255
        assert kwargs["id"] == 255
        assert kwargs["orientation"] == 360
        assert kwargs["covariance"] == 255

    def test_send_rangefinder_logs_error_on_exception(self):
        controller = build_controller_stub()
        controller._conn.mav.distance_sensor_send.side_effect = RuntimeError(
            "fail"
        )
        data = RangefinderData(
            time_usec=1,
            sensor_id=1,
            distance_cm=10,
            min_distance_cm=1,
            max_distance_cm=100,
            orientation=0,
            covariance=0,
            sensor_type=0,
        )

        controller._send_rangefinder(data)

        controller.logger.error.assert_called_once()

    def test_rangefinder_from_mavlink_fallback_paths(self):
        controller = build_controller_stub()
        # None path
        assert (
            controller._rangefinder_from_mavlink(None, arrival_ts=1.0) is None
        )

        # time_boot_ms fallback and quality fallback
        msg = SimpleNamespace(
            sensor_id=3,
            time_boot_ms=7,
            min_distance=0,
            max_distance=0,
            current_distance=9999,
            quality=66,
        )
        out = controller._rangefinder_from_mavlink(msg, arrival_ts=2.0)
        assert out.time_usec == 7000
        assert out.min_distance_cm == 1
        assert out.max_distance_cm == 4000
        assert out.distance_cm == 4000
        assert out.quality == 66

        # arrival_ts fallback
        msg2 = SimpleNamespace(current_distance=10)
        out2 = controller._rangefinder_from_mavlink(msg2, arrival_ts=3.0)
        assert out2.time_usec == 3_000_000


class TestFlightControllerInitAndOpen:
    def test_init_applies_reconnect_kwargs(self):
        cfg = SimpleNamespace(
            kernel=SimpleNamespace(led_control=SimpleNamespace(enabled=False)),
            rangefinder=SimpleNamespace(
                selector=SimpleNamespace(
                    max_age_ms=100, min_quality=0, prefer_sensor_ids=[]
                ),
                fusion=SimpleNamespace(
                    enabled=False,
                    blend_start_cm=1,
                    blend_end_cm=2,
                    short_range_off_cm=3,
                    short_max_age_ms=0,
                    long_max_age_ms=0,
                    long_min_valid_cm=1,
                    debug_line_enabled=False,
                    debug_line_period_ms=100,
                    debug_line_width=120,
                ),
            ),
            fc={},
        )
        with (
            patch(
                "GDCOpticalSensors.platforms.mav.flight_controller."
                "OpticalFlowSyncConfigManager.load",
                return_value=cfg,
            ),
            patch(
                "GDCOpticalSensors.platforms.mav.flight_controller."
                "RangefinderFusionController",
                return_value=Mock(),
            ),
        ):
            c = MavLinkFlightController(
                name="fc",
                url="udp:localhost:14550",
                reconnect_enabled=False,
                reconnect_timeout_s=9.0,
                reconnect_delay_s=4.0,
            )

        assert c._reconnect_enabled is False
        assert c._reconnect_timeout_s == 9.0
        assert c._reconnect_delay_s == 4.0

    def test_open_registers_callbacks_and_opens_rangefinder(self):
        c = build_controller_stub()
        c._rangefinder_controller = Mock()
        c.add_callback = Mock()
        c.add_mav_reader_callback = Mock()

        with patch(
            "GDCOpticalSensors.platforms.mav.flight_controller."
            "PyMavLinkEntry.open",
            autospec=True,
        ) as super_open:
            MavLinkFlightController.open(c)

        super_open.assert_called_once_with(c)
        c._rangefinder_controller.open.assert_called_once()
        assert c.add_callback.call_count == 5
        assert c.add_mav_reader_callback.call_count == 4


def build_led_controller_stub() -> MavLinkFlightController:
    controller = build_controller_stub()
    controller._led_enabled = True
    controller._led_mode_value = 1
    controller._led_mode_last_time_s = 100.0
    controller._led_input_last_time_s = 100.0
    controller._led_hagl_last_time_s = 100.0
    controller._led_q_illum = 0.4
    controller._led_brightness_norm = 0.4
    controller._led_hagl_m = 2.0
    controller._led_last_pwm_sent = None
    controller._led_fc_mode_name = "LAND"
    controller._is_landing = True
    controller._led_cfg = SimpleNamespace(
        mode_static=0,
        mode_auto=1,
        mode_beacon=2,
        rc_mode_switch_enabled=False,
        rc_mode_channel=9,
        static_pwm=14000,
        beacon_pwm=18000,
        beacon_hz=1.0,
        off_pwm=0,
        illum_timeout_ms=1000,
        auto_no_illum_pwm=0,
        auto_require_armed=True,
        hagl_timeout_ms=1000,
        hagl_stale_action="ignore",
        auto_pwm_min=2000,
        auto_pwm_max=19000,
        force_off_above_hagl_m=15.0,
        illum_target_norm=0.45,
        pi_kp=0.08,
        pi_ki=0.04,
        pi_integral_limit=2.0,
        keepalive_ms=500,
        log_keepalive=False,
        servo_number=7,
        q_illum_alpha=0.2,
    )
    return controller


class TestLedControlHelpers:
    def test_mode_mapping_and_fresh_checks(self):
        controller = build_led_controller_stub()

        assert controller._mode_name_from_value(0) == "static"
        assert controller._mode_name_from_value(1) == "auto"
        assert controller._mode_name_from_value(2) == "beacon"
        assert controller._mode_name_from_value(999) == "unknown"

        assert controller._is_led_data_fresh(None, 1000, 10.0) is False
        assert controller._is_led_data_fresh(10.0, 0, 100.0) is True
        assert controller._is_led_data_fresh(10.0, 1000, 10.5) is True
        assert controller._is_led_data_fresh(10.0, 1000, 12.0) is False
        assert controller._mode_value_from_rc_pwm(1000) == 0
        assert controller._mode_value_from_rc_pwm(1500) == 1
        assert controller._mode_value_from_rc_pwm(2000) == 2

    def test_auto_require_armed_gate(self):
        controller = build_led_controller_stub()
        controller._led_mode_value = controller._led_cfg.mode_auto
        controller._led_input_last_time_s = 101.0
        controller._led_brightness_norm = 0.2
        controller._armed = False
        pwm, mode, reason = controller._compute_led_target_pwm(now=101.1)
        assert (mode, reason, pwm) == (
            "auto",
            "auto_wait_armed",
            controller._led_cfg.off_pwm,
        )

        controller._armed = True
        pwm, mode, reason = controller._compute_led_target_pwm(now=101.2)
        assert mode == "auto"
        assert reason == "ok"
        assert (
            controller._led_cfg.auto_pwm_min
            <= pwm
            <= controller._led_cfg.auto_pwm_max
        )

    def test_compute_target_pwm_latched_mode_and_auto(self):
        controller = build_led_controller_stub()
        controller._led_mode_value = controller._led_cfg.mode_static
        pwm, mode, reason = controller._compute_led_target_pwm(now=200.0)
        assert (pwm, mode, reason) == (14000, "static", "ok")

        controller._led_mode_value = controller._led_cfg.mode_auto
        controller._led_input_last_time_s = 101.0
        controller._led_brightness_norm = 0.2
        controller._led_q_illum = 0.2
        pwm, mode, reason = controller._compute_led_target_pwm(now=101.0)
        assert mode == "auto"
        assert reason == "ok"
        assert (
            controller._led_cfg.auto_pwm_min
            <= pwm
            <= controller._led_cfg.auto_pwm_max
        )

    def test_beacon_and_pwm_clip(self):
        controller = build_led_controller_stub()
        controller._led_mode_value = controller._led_cfg.mode_beacon

        pwm_hi, mode, reason = controller._compute_led_target_pwm(now=0.1)
        assert mode == "beacon"
        assert reason == "ok"
        assert pwm_hi in (
            controller._led_cfg.beacon_pwm,
            controller._led_cfg.off_pwm,
        )

        controller._led_last_pwm_sent = 1000
        limited = controller._apply_led_rate_limit(2000)
        assert limited == 2000

    def test_hagl_limit_forces_led_off_only_in_auto(self):
        controller = build_led_controller_stub()
        controller._led_hagl_m = 16.0
        controller._led_hagl_last_time_s = 199.9
        controller._led_cfg.force_off_above_hagl_m = 15.0
        controller._led_cfg.hagl_timeout_ms = 1000
        controller._led_cfg.hagl_stale_action = "ignore"

        controller._led_mode_value = controller._led_cfg.mode_static
        pwm, mode, reason = controller._compute_led_target_pwm(now=200.0)
        assert mode == "static"
        assert reason == "ok"
        assert pwm == controller._led_cfg.static_pwm

        controller._led_mode_value = controller._led_cfg.mode_beacon
        pwm, mode, reason = controller._compute_led_target_pwm(now=200.0)
        assert mode == "beacon"
        assert reason == "ok"
        assert pwm in (
            controller._led_cfg.beacon_pwm,
            controller._led_cfg.off_pwm,
        )

        controller._led_mode_value = controller._led_cfg.mode_auto
        controller._led_input_last_time_s = 199.9
        controller._led_brightness_norm = 0.2
        pwm, mode, reason = controller._compute_led_target_pwm(now=200.0)
        assert mode == "auto"
        assert reason == "hagl_force_off"
        assert pwm == controller._led_cfg.off_pwm

    def test_hagl_stale_policy_ignore_vs_force_off(self):
        controller = build_led_controller_stub()
        controller._led_mode_value = controller._led_cfg.mode_auto
        controller._led_hagl_m = 20.0
        controller._led_hagl_last_time_s = 100.0
        controller._led_cfg.force_off_above_hagl_m = 15.0
        controller._led_cfg.hagl_timeout_ms = 500
        controller._led_input_last_time_s = 199.9
        controller._led_brightness_norm = 0.2
        controller._armed = True

        controller._led_cfg.hagl_stale_action = "ignore"
        pwm, mode, reason = controller._compute_led_target_pwm(now=200.0)
        assert mode == "auto"
        assert reason == "ok"
        assert (
            controller._led_cfg.auto_pwm_min
            <= pwm
            <= controller._led_cfg.auto_pwm_max
        )

        controller._led_cfg.hagl_stale_action = "force_off"
        pwm, mode, reason = controller._compute_led_target_pwm(now=200.0)
        assert mode == "auto"
        assert reason == "hagl_stale_force_off"
        assert pwm == controller._led_cfg.off_pwm

    def test_led_control_callback_send_and_keepalive_skip(self, monkeypatch):
        controller = build_led_controller_stub()
        controller._compute_led_target_pwm = Mock(
            return_value=(1500, "auto", "ok")
        )
        controller._send_led_pwm = Mock()

        # First call should send because no previous PWM exists.
        monkeypatch.setattr(
            "GDCOpticalSensors.platforms.mav.flight_controller.time.monotonic",
            lambda: 10.0,
        )
        controller._led_control_callback()
        controller._send_led_pwm.assert_called_once()

        # Second call should be skipped: same PWM and keepalive not due.
        controller._send_led_pwm.reset_mock()
        monkeypatch.setattr(
            "GDCOpticalSensors.platforms.mav.flight_controller.time.monotonic",
            lambda: 10.1,
        )
        controller._led_control_callback()
        controller._send_led_pwm.assert_not_called()

    def test_send_led_pwm_uses_default_targets_and_logs(self):
        controller = build_led_controller_stub()
        controller._conn.target_system = None
        controller._conn.target_component = None

        controller._send_led_pwm(
            1234,
            mode_name="auto",
            reason="test",
            force_log=True,
        )

        controller._conn.mav.command_long_send.assert_called_once()
        args = controller._conn.mav.command_long_send.call_args.args
        assert args[0] == 1
        assert args[1] == 1
        assert int(args[2]) > 0  # MAV_CMD_DO_SET_SERVO
        assert args[4] == float(controller._led_cfg.servo_number)
        assert args[5] == 1234.0
        controller.logger.info.assert_called()

    def test_handler_named_value_int_updates_mode_by_name(self, monkeypatch):
        controller = build_led_controller_stub()
        controller._led_cfg.mode_name = "led_mode"
        controller._led_mode_value = 0

        msg = SimpleNamespace(name=b"led_mode\x00", value=2)
        monkeypatch.setattr(
            "GDCOpticalSensors.platforms.mav.flight_controller.time.monotonic",
            lambda: 55.0,
        )
        controller._handler_named_value_int_callback(msg)

        assert controller._led_mode_value == 2
        assert controller._led_mode_last_time_s == 55.0

        # Wrong name must be ignored.
        msg_bad = SimpleNamespace(name=b"other\x00", value=1)
        controller._handler_named_value_int_callback(msg_bad)
        assert controller._led_mode_value == 2

    def test_handler_named_value_int_ignored_when_rc_switch_enabled(
        self, monkeypatch
    ):
        controller = build_led_controller_stub()
        controller._led_cfg.mode_name = "led_mode"
        controller._led_cfg.rc_mode_switch_enabled = True
        controller._led_mode_value = 0
        msg = SimpleNamespace(name=b"led_mode\x00", value=2)
        monkeypatch.setattr(
            "GDCOpticalSensors.platforms.mav.flight_controller.time.monotonic",
            lambda: 55.0,
        )
        controller._handler_named_value_int_callback(msg)
        assert controller._led_mode_value == 0

    def test_handler_rc_channels_updates_mode_from_config_channel(
        self, monkeypatch
    ):
        controller = build_led_controller_stub()
        controller._led_cfg.rc_mode_switch_enabled = True
        controller._led_cfg.rc_mode_channel = 8
        controller._led_mode_value = controller._led_cfg.mode_auto
        msg = SimpleNamespace(chan8_raw=2000)
        monkeypatch.setattr(
            "GDCOpticalSensors.platforms.mav.flight_controller.time.monotonic",
            lambda: 66.0,
        )

        controller._handler_rc_channels_callback(msg)
        assert controller._led_mode_value == controller._led_cfg.mode_beacon
        assert controller._led_mode_last_time_s == 66.0

    def test_handler_extended_sys_state_updates_landing(self, monkeypatch):
        controller = build_led_controller_stub()
        msg = SimpleNamespace(landed_state=4)
        monkeypatch.setattr(
            "GDCOpticalSensors.platforms.mav.flight_controller."
            "mavutil.mavlink.MAV_LANDED_STATE_LANDING",
            4,
        )
        monkeypatch.setattr(
            "GDCOpticalSensors.platforms.mav.flight_controller.time.monotonic",
            lambda: 77.0,
        )

        controller._handler_extended_sys_state_callback(msg)
        assert controller._is_landing is True
        assert controller._led_landing_state_last_time_s == 77.0

    def test_handle_led_control_input_updates_ema_and_hagl(self, monkeypatch):
        controller = build_led_controller_stub()
        controller._led_q_illum_ema = None
        controller._led_q_illum = None

        data = LedControlInputData(
            time_usec=1,
            q_illum=0.3,
            brightness_norm=0.7,
            quality=100,
            hagl_m=1.5,
            is_landing=False,
        )
        msg = SimpleNamespace(get_data=lambda: data)
        monkeypatch.setattr(
            "GDCOpticalSensors.platforms.mav.flight_controller.time.monotonic",
            lambda: 88.0,
        )
        controller._handle_led_control_input(msg)

        assert controller._led_input_last_time_s == 88.0
        assert controller._led_q_illum is not None
        assert controller._led_brightness_norm == 0.7
        assert controller._led_hagl_m == 1.5
        assert controller._is_landing is False

    def test_auto_mode_missing_input_keeps_off(self):
        controller = build_led_controller_stub()
        controller._led_mode_value = controller._led_cfg.mode_auto
        controller._led_input_last_time_s = 0.0
        controller._armed = True

        pwm, mode, reason = controller._compute_led_target_pwm(now=100.0)
        assert mode == "auto"
        assert reason == "auto_no_illum"
        assert pwm == controller._led_cfg.off_pwm

    def test_auto_mode_missing_input_uses_configured_pwm(self):
        controller = build_led_controller_stub()
        controller._led_mode_value = controller._led_cfg.mode_auto
        controller._led_input_last_time_s = 0.0
        controller._led_cfg.auto_no_illum_pwm = 5000
        controller._armed = True

        pwm, mode, reason = controller._compute_led_target_pwm(now=100.0)
        assert mode == "auto"
        assert reason == "auto_no_illum"
        assert pwm == 5000
