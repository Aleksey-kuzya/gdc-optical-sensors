"""Additional coverage tests for base MAVLink module."""

import multiprocessing as mp
from unittest.mock import Mock, patch

import pytest

from GDCOpticalSensors.core.base.mail import MailBox
from GDCOpticalSensors.core.base.mavlink import MavLinkEntry


class ProbeEntry(MavLinkEntry):
    """Minimal probe entry for testing base implementations."""

    def __init__(self, name: str = "probe"):
        super().__init__(name=name, heartbeat_wait=False)
        self._con_str = "udp:localhost:14550"
        self._baudrate = 115200

    @classmethod
    def get_config(cls):
        return {"name": "probe"}

    def _create_connection_impl(self, con_str: str, baudrate: int, **kwargs):
        return super()._create_connection_impl(con_str, baudrate, **kwargs)

    def _close_impl(self):
        return super()._close_impl()

    def _get_mavlink_constants(self):
        return super()._get_mavlink_constants()

    def _is_connected(self) -> bool:
        return super()._is_connected()

    def _start_entry_impl(self, mailbox: MailBox, stop_event: mp.Event):
        return super()._start_entry_impl(mailbox, stop_event)

    def _request_mav_message_impl(self, message_id: int, rate_hz: int):
        return super()._request_mav_message_impl(message_id, rate_hz)

    def _wait_heartbeat_impl(self, timeout: float = 2.0):
        return super()._wait_heartbeat_impl(timeout)


class ProcessLoopEntry(ProbeEntry):
    """Entry with harmless methods for _process_loop tests."""

    def _create_connection_impl(self, con_str: str, baudrate: int, **kwargs):
        return Mock()

    def _close_impl(self):
        return None

    def _get_mavlink_constants(self):
        return Mock()

    def _is_connected(self) -> bool:
        return self._conn is not None

    def _start_entry_impl(self, mailbox: MailBox, stop_event: mp.Event):
        return None

    def _request_mav_message_impl(self, message_id: int, rate_hz: int):
        return None

    def _wait_heartbeat_impl(self, timeout: float = 2.0):
        return True


class TestBaseNotImplementedPaths:
    def test_base_methods_raise_not_implemented(self):
        entry = ProbeEntry()

        with pytest.raises(NotImplementedError):
            entry._create_connection_impl("x", 1)
        with pytest.raises(NotImplementedError):
            entry._close_impl()
        with pytest.raises(NotImplementedError):
            entry._get_mavlink_constants()
        with pytest.raises(NotImplementedError):
            entry._is_connected()
        with pytest.raises(NotImplementedError):
            entry._start_entry_impl(MailBox("m"), mp.Event())
        with pytest.raises(NotImplementedError):
            entry._receive_mav_message_impl(True, 0.1)
        with pytest.raises(NotImplementedError):
            entry._request_mav_message_impl(1, 1)
        with pytest.raises(NotImplementedError):
            entry._wait_heartbeat_impl(0.1)

    def test_base_classmethod_get_config_raises_not_implemented(self):
        with pytest.raises(NotImplementedError):
            MavLinkEntry.get_config()


class TestProcessLoopExceptions:
    def test_process_loop_handles_keyboard_interrupt(self):
        start_event = mp.Event()
        stop_event = mp.Event()
        mailbox = MailBox("mb")
        mock_logger = Mock()

        with (
            patch(
                "GDCOpticalSensors.core.logger.get_logger",
                return_value=mock_logger,
            ),
            patch(
                "GDCOpticalSensors.core.base.mavlink.time.sleep",
                side_effect=KeyboardInterrupt,
            ),
        ):
            ProcessLoopEntry._process_loop(start_event, stop_event, mailbox)

        # Event is set during start and cleared on shutdown.
        assert not start_event.is_set()
        mock_logger.info.assert_called()

    def test_process_loop_handles_generic_exception(self):
        start_event = mp.Event()
        stop_event = mp.Event()
        mailbox = MailBox("mb")
        mock_logger = Mock()

        with (
            patch(
                "GDCOpticalSensors.core.logger.get_logger",
                return_value=mock_logger,
            ),
            patch(
                "GDCOpticalSensors.core.base.mavlink.time.sleep",
                side_effect=RuntimeError("boom"),
            ),
        ):
            ProcessLoopEntry._process_loop(start_event, stop_event, mailbox)

        assert not start_event.is_set()
        mock_logger.fatal.assert_called_once()
        mock_logger.exception.assert_called_once()


class TestCallbackDecorator:
    def test_callback_decorator_disabled_returns_same_function(self):
        def fn():
            return 1

        wrapped = MavLinkEntry.callback(perf_enabled=False)(fn)
        assert wrapped is fn

    def test_callback_decorator_enabled_logs_after_period(self):
        class Obj:
            def __init__(self):
                self.logger = Mock()

        obj = Obj()

        def fn(self):
            return "ok"

        wrapped = MavLinkEntry.callback(
            perf_period_s=0.01,
            perf_enabled=True,
        )(fn)

        with patch(
            "GDCOpticalSensors.core.base.mavlink.time.time",
            side_effect=[0.0, 0.02],
        ):
            assert wrapped(obj) == "ok"
            assert wrapped(obj) == "ok"

        obj.logger.info.assert_called_once()

    def test_callback_decorator_enabled_no_log_before_period(self):
        class Obj:
            def __init__(self):
                self.logger = Mock()

        obj = Obj()

        def fn(self):
            return "ok"

        wrapped = MavLinkEntry.callback(
            perf_period_s=0.1,
            perf_enabled=True,
        )(fn)

        with patch(
            "GDCOpticalSensors.core.base.mavlink.time.time",
            side_effect=[0.0, 0.01],
        ):
            wrapped(obj)
            wrapped(obj)

        obj.logger.info.assert_not_called()

    def test_callback_decorator_enabled_without_logger_arg(self):
        wrapped = MavLinkEntry.callback(
            perf_period_s=0.01,
            perf_enabled=True,
        )(lambda: 123)

        with patch(
            "GDCOpticalSensors.core.base.mavlink.time.time",
            side_effect=[0.0, 0.02],
        ):
            assert wrapped() == 123
            assert wrapped() == 123


class TestCallbackLoopErrorPath:
    def test_callback_loop_logs_callback_exception(self):
        entry = ProcessLoopEntry()
        entry.logger = Mock()
        entry._callback_freq_hz = 10.0
        entry._stop_event = Mock()
        entry._stop_event.is_set = Mock(side_effect=[False, False, True])
        entry._callback["boom"] = MavLinkEntry.CallbackDescription(
            callback=Mock(side_effect=RuntimeError("cb error")),
            rate_hz=10,
        )

        with patch.object(
            entry, "_sleeper_freq_hz", return_value=iter([0, 0])
        ):
            entry._callback_loop()

        entry.logger.error.assert_called()
