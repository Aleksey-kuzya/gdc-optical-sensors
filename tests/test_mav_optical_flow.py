"""Tests for MAV optical flow adapter callbacks."""

import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock, patch

from GDCOpticalSensors.platforms.mav.optical_flow import MavLinkOpticalFlow
from GDCOpticalSensors.platforms.types.data import (
    OpticalFlowData,
    RangefinderData,
)


def build_of_stub() -> MavLinkOpticalFlow:
    obj = object.__new__(MavLinkOpticalFlow)
    obj._mailbox = Mock()
    obj._gpio_line = None
    obj._gpio_chip = None
    obj._gpio_enabled = False
    obj.logger = Mock()
    return obj


class TestMavOpticalFlowCallbacks:
    def test_optical_flow_read_callback_maps_values(self):
        of = build_of_stub()
        msg = SimpleNamespace(
            time_usec=10,
            sensor_id=2,
            flow_x=123,
            flow_y=-456,
            flow_comp_m_x=1.2,
            flow_comp_m_y=2.3,
            ground_distance=3.4,
            quality=55,
        )

        of._optical_flow_read_callback(msg)

        sent = of._mailbox.put_output.call_args.args[0]
        assert sent.get_type() == "optical_flow"
        data = sent.get_data()
        assert isinstance(data, OpticalFlowData)
        assert data.flow_x == 1.23
        assert data.flow_y == -4.56
        assert data.quality == 55

    def test_rangefinder_read_callback_ignores_wrong_message_type(self):
        of = build_of_stub()
        msg = SimpleNamespace(msgname="OTHER")

        of._rangefinder_read_callback(msg)

        of._mailbox.put_output.assert_not_called()

    def test_rangefinder_read_callback_maps_distance_sensor(self):
        of = build_of_stub()
        msg = SimpleNamespace(
            msgname="DISTANCE_SENSOR",
            id=7,
            time_usec=1000,
            current_distance=111,
            min_distance=10,
            max_distance=500,
            orientation=3,
            covariance=4,
            type=6,
            signal_quality=88,
        )

        of._rangefinder_read_callback(msg)

        sent = of._mailbox.put_output.call_args.args[0]
        assert sent.get_type() == "rangefinder"
        data, original = sent.get_data()
        assert isinstance(data, RangefinderData)
        assert original is msg
        assert data.sensor_id == 7
        assert data.distance_cm == 111
        assert data.quality == 88

    def test_rangefinder_read_callback_fallbacks_time_boot_ms(self):
        of = build_of_stub()
        msg = SimpleNamespace(
            msgname="DISTANCE_SENSOR",
            sensor_id=5,
            time_boot_ms=12,
            current_distance=90,
            min_distance=1,
            max_distance=300,
            orientation=0,
            covariance=0,
            type=0,
        )

        of._rangefinder_read_callback(msg)
        sent = of._mailbox.put_output.call_args.args[0]
        data, _ = sent.get_data()
        assert data.time_usec == 12000
        assert data.sensor_id == 5

    def test_rangefinder_read_callback_defaults_time_to_zero(self):
        of = build_of_stub()
        msg = SimpleNamespace(
            msgname="DISTANCE_SENSOR",
            sensor_id=5,
            current_distance=90,
            min_distance=1,
            max_distance=300,
            orientation=0,
            covariance=0,
            type=0,
        )

        of._rangefinder_read_callback(msg)
        sent = of._mailbox.put_output.call_args.args[0]
        data, _ = sent.get_data()
        assert data.time_usec == 0


class TestMavOpticalFlowHelpers:
    def test_get_config_returns_of_section(self):
        cfg = SimpleNamespace(of={"key": "value"})
        with patch(
            "GDCOpticalSensors.platforms.mav.optical_flow."
            "OpticalFlowSyncConfigManager.load",
            return_value=cfg,
        ):
            out = MavLinkOpticalFlow.get_config()
        assert out == {"key": "value"}

    def test_close_releases_gpio_and_calls_parent_close(self):
        of = build_of_stub()
        of._gpio_line = Mock()
        of._gpio_chip = Mock()
        with (
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow.GPIOD_V2",
                True,
            ),
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow."
                "PyMavLinkEntry.close",
                autospec=True,
            ) as close_mock,
        ):
            MavLinkOpticalFlow.close(of)

        of._gpio_line.release.assert_called_once()
        of._gpio_chip.close.assert_called_once()
        close_mock.assert_called_once_with(of)

    def test_close_ignores_gpio_release_errors(self):
        of = build_of_stub()
        of._gpio_line = Mock()
        of._gpio_line.release.side_effect = RuntimeError("release")
        of._gpio_chip = Mock()
        of._gpio_chip.close.side_effect = RuntimeError("close")

        with (
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow.GPIOD_V2",
                True,
            ),
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow."
                "PyMavLinkEntry.close",
                autospec=True,
            ) as close_mock,
        ):
            MavLinkOpticalFlow.close(of)

        close_mock.assert_called_once_with(of)

    def test_open_without_gpiod_adds_reader_callbacks(self):
        cfg = SimpleNamespace(
            rangefinder=SimpleNamespace(
                mav_gpio=SimpleNamespace(enabled=True),
            )
        )
        with (
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow."
                "OpticalFlowSyncConfigManager.load",
                return_value=cfg,
            ),
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow.HAS_GPIOD",
                False,
            ),
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow."
                "PyMavLinkEntry.open",
                autospec=True,
            ),
        ):
            of = MavLinkOpticalFlow(name="of", url="udp:localhost:14550")
            of.logger = Mock()
            of.add_mav_reader_callback = Mock()
            of.open()

        assert of.add_mav_reader_callback.call_count == 2
        of.logger.warning.assert_called_once()

    def test_open_with_gpio_disabled_still_adds_reader_callbacks(self):
        cfg = SimpleNamespace(
            rangefinder=SimpleNamespace(
                mav_gpio=SimpleNamespace(enabled=False),
            )
        )
        with (
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow."
                "OpticalFlowSyncConfigManager.load",
                return_value=cfg,
            ),
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow."
                "PyMavLinkEntry.open",
                autospec=True,
            ),
        ):
            of = MavLinkOpticalFlow(name="of", url="udp:localhost:14550")
            of.logger = Mock()
            of.add_mav_reader_callback = Mock()
            of.open()

        assert of.add_mav_reader_callback.call_count == 2
        of.logger.warning.assert_not_called()

    def test_open_with_gpiod_v1_enables_gpio(self):
        cfg = SimpleNamespace(
            rangefinder=SimpleNamespace(
                mav_gpio=SimpleNamespace(
                    enabled=True,
                    gpio_chip="gpiochip0",
                    gpio_line=3,
                    active_high=True,
                ),
            )
        )
        fake_line = Mock()
        fake_chip = Mock()
        fake_chip.get_line.return_value = fake_line
        fake_gpiod = SimpleNamespace(
            LINE_REQ_DIR_OUT=1,
            Chip=Mock(return_value=fake_chip),
        )

        with (
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow."
                "OpticalFlowSyncConfigManager.load",
                return_value=cfg,
            ),
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow.HAS_GPIOD",
                True,
            ),
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow.GPIOD_V2",
                False,
            ),
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow.gpiod",
                fake_gpiod,
                create=True,
            ),
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow."
                "PyMavLinkEntry.open",
                autospec=True,
            ),
        ):
            of = MavLinkOpticalFlow(name="of", url="udp:localhost:14550")
            of.logger = Mock()
            of.add_mav_reader_callback = Mock()
            of.open()

        fake_gpiod.Chip.assert_called_once_with("gpiochip0")
        fake_chip.get_line.assert_called_once_with(3)
        fake_line.request.assert_called_once()
        fake_line.set_value.assert_called_once_with(1)
        assert of._gpio_enabled is True

    def test_open_logs_error_if_gpio_init_fails(self):
        cfg = SimpleNamespace(
            rangefinder=SimpleNamespace(
                mav_gpio=SimpleNamespace(
                    enabled=True,
                    gpio_chip="gpiochip0",
                    gpio_line=3,
                    active_high=True,
                ),
            )
        )
        fake_gpiod = SimpleNamespace(
            LINE_REQ_DIR_OUT=1,
            Chip=Mock(side_effect=RuntimeError("gpio fail")),
        )

        with (
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow."
                "OpticalFlowSyncConfigManager.load",
                return_value=cfg,
            ),
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow.HAS_GPIOD",
                True,
            ),
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow.GPIOD_V2",
                False,
            ),
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow.gpiod",
                fake_gpiod,
                create=True,
            ),
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow."
                "PyMavLinkEntry.open",
                autospec=True,
            ),
        ):
            of = MavLinkOpticalFlow(name="of", url="udp:localhost:14550")
            of.logger = Mock()
            of.add_mav_reader_callback = Mock()
            of.open()

        of.logger.error.assert_called_once()
        assert of.add_mav_reader_callback.call_count == 2

    def test_open_with_gpiod_v2_enables_gpio(self):
        cfg = SimpleNamespace(
            rangefinder=SimpleNamespace(
                mav_gpio=SimpleNamespace(
                    enabled=True,
                    gpio_chip="gpiochip0",
                    gpio_line=3,
                    active_high=True,
                ),
            )
        )
        fake_line_request = Mock()
        fake_chip = Mock()
        fake_chip.request_lines.return_value = fake_line_request

        class Direction:
            OUTPUT = "out"

        class Value:
            ACTIVE = "active"
            INACTIVE = "inactive"

        fake_line_module = types.SimpleNamespace(
            Direction=Direction,
            Value=Value,
        )
        fake_gpiod = types.SimpleNamespace(
            Chip=Mock(return_value=fake_chip),
            LineSettings=Mock(return_value="line-settings"),
        )

        with (
            patch.dict(
                sys.modules,
                {"gpiod": fake_gpiod, "gpiod.line": fake_line_module},
            ),
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow."
                "OpticalFlowSyncConfigManager.load",
                return_value=cfg,
            ),
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow.HAS_GPIOD",
                True,
            ),
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow.GPIOD_V2",
                True,
            ),
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow.gpiod",
                fake_gpiod,
                create=True,
            ),
            patch(
                "GDCOpticalSensors.platforms.mav.optical_flow."
                "PyMavLinkEntry.open",
                autospec=True,
            ),
        ):
            of = MavLinkOpticalFlow(name="of", url="udp:localhost:14550")
            of.logger = Mock()
            of.add_mav_reader_callback = Mock()
            of.open()

        fake_gpiod.Chip.assert_called_once_with("gpiochip0")
        fake_gpiod.LineSettings.assert_called_once()
        fake_chip.request_lines.assert_called_once()
        assert of._gpio_enabled is True
