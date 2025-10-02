"""
Tests for MavLinkEntry module with dependency injection in child classes.
"""

import multiprocessing as mp
import threading
import time
from typing import Callable, Optional, Tuple
from unittest.mock import Mock, patch

import pytest

from GDCOpticalSensors.core.base.mail import MailBox
from GDCOpticalSensors.core.base.mavlink import (
    MavLinkEntry,
    ThreadingMavLinkEntry,
)
from GDCOpticalSensors.platforms.mav.pymavlink import PyMavLinkEntry


class TestMavLinkEntry(MavLinkEntry):
    """Test implementation with mocked dependencies - only threading, no
    pymavlink.
    """

    def __init__(
        self,
        name: str,
        mav_reader_freq_hz: int = 100,
        callback_freq_hz: int = 300,
        heartbeat_wait: bool = False,
        # Test-specific parameters
        connection_factory: Optional[Callable] = None,
        exception_handler: Optional[Callable] = None,
        mavlink_constants: Optional[object] = None,
    ):
        """Initialize test MavLinkEntry."""
        # Store test parameters
        self._connection_factory = connection_factory or Mock()
        self._exception_handler = exception_handler or Mock()
        self._mavlink_constants = mavlink_constants or Mock()

        # Call parent constructor
        super().__init__(
            name=name,
            mav_reader_freq_hz=mav_reader_freq_hz,
            callback_freq_hz=callback_freq_hz,
            heartbeat_wait=heartbeat_wait,
        )

    @classmethod
    def get_config(cls):
        """Configuration for tests."""
        return {
            "name": "test_drone",
            "url": "udp:localhost:14550",
            "mav_reader_freq_hz": 50,
            "callback_freq_hz": 100,
            "heartbeat_wait": False,
        }

    def _create_connection_impl(self, con_str: str, baudrate: int, **kwargs):
        """Create mock connection for tests."""
        return self._connection_factory(con_str, baudrate, **kwargs)

    def _handle_connection_exception(self, exception: Exception):
        """Handle connection exceptions for tests."""
        return self._exception_handler(exception)

    def _get_mavlink_constants(self):
        """Get mock MAVLink constants for tests."""
        return self._mavlink_constants

    def _create_thread(self, target, name, daemon=True):
        """Create mock thread for tests."""
        return Mock()

    def _is_connected(self) -> bool:
        """Mock connection status."""
        return self._conn is not None

    def _start_entry_impl(self, mailbox: MailBox, stop_event: mp.Event):
        """Mock start entry."""
        pass

    def _wait_heartbeat_impl(self, timeout: float = 2.0):
        """Mock wait heartbeat."""
        return True

    def _receive_mav_message_impl(self, blocking: bool, timeout: float):
        """Mock receive MAV message."""
        return None, None

    def _request_mav_message_impl(self, message_id: int, rate_hz: int):
        """Mock request MAV message."""
        return None, None


class TestPyMavLinkEntry(PyMavLinkEntry, ThreadingMavLinkEntry):
    """Test implementation with mocked pymavlink dependencies and real
    threading.
    """

    def __init__(
        self,
        name: str,
        url: Optional[str] = None,
        device: Optional[Tuple[str, int]] = None,
        mav_reader_freq_hz: int = 100,
        callback_freq_hz: int = 300,
        heartbeat_wait: bool = False,
        # Test-specific parameters
        connection_factory: Optional[Callable] = None,
        exception_handler: Optional[Callable] = None,
        mavlink_constants: Optional[object] = None,
    ):
        # Store test parameters
        self._connection_factory = connection_factory or Mock()
        self._exception_handler = exception_handler or Mock()
        self._mavlink_constants = mavlink_constants or Mock()

        # Call parent constructor
        super().__init__(
            name=name,
            url=url,
            device=device,
            mav_reader_freq_hz=mav_reader_freq_hz,
            callback_freq_hz=callback_freq_hz,
            heartbeat_wait=heartbeat_wait,
        )

    @classmethod
    def get_config(cls):
        """Configuration for tests."""
        return {
            "name": "test_pymavlink_drone",
            "url": "udp:localhost:14550",
            "mav_reader_freq_hz": 50,
            "callback_freq_hz": 100,
            "heartbeat_wait": False,
        }

    def _create_connection_impl(self, con_str: str, baudrate: int, **kwargs):
        """Create mock connection for tests."""
        return self._connection_factory(con_str, baudrate, **kwargs)

    def _handle_connection_exception(self, exception: Exception):
        """Handle connection exceptions for tests."""
        return self._exception_handler(exception)

    def _get_mavlink_constants(self):
        """Get mock MAVLink constants for tests."""
        return self._mavlink_constants

    def _receive_mav_message_impl(self, blocking: bool, timeout: float):
        """Mock receive MAV message."""
        return None, None


class ProductionMavLinkEntry(PyMavLinkEntry, ThreadingMavLinkEntry):
    """Production implementation with real connections."""

    @classmethod
    def get_config(cls):
        """Production configuration."""
        return {
            "name": "production_drone",
            "url": "udp:localhost:14550",
            "mav_reader_freq_hz": 100,
            "callback_freq_hz": 300,
            "heartbeat_wait": True,
        }


# ============================================================================
# Test Cases for MavLinkEntry
# ============================================================================


class TestMavLinkEntryInitialization:
    """Test MavLinkEntry initialization and basic properties."""

    def test_initialization_with_defaults(self):
        """Test initialization with default parameters."""
        entry = TestMavLinkEntry(name="test_drone")

        assert entry.name == "test_drone"
        assert entry._heartbeat_wait is False
        assert entry._mav_reader_freq_hz == 100
        assert entry._callback_freq_hz == 300
        assert entry._conn is None
        assert entry._mailbox is None
        assert entry._mav_reader_callback == {}
        assert entry._callback == {}
        assert entry._stop_event is None
        assert entry._reader_thread is None
        assert entry._callback_thread is None

    def test_initialization_with_custom_params(self):
        """Test initialization with custom parameters."""
        entry = TestMavLinkEntry(
            name="custom_drone",
            heartbeat_wait=True,
            mav_reader_freq_hz=50,
            callback_freq_hz=150,
        )

        assert entry.name == "custom_drone"
        assert entry._heartbeat_wait is True
        assert entry._mav_reader_freq_hz == 50
        assert entry._callback_freq_hz == 150

    def test_callback_description_dataclass(self):
        """Test CallbackDescription dataclass."""
        callback_func = Mock()
        descr = MavLinkEntry.CallbackDescription(
            callback=callback_func, rate_hz=10, period_tics=5
        )

        assert descr.callback == callback_func
        assert descr.rate_hz == 10
        assert descr.period_tics == 5


class TestMavLinkEntryConnection:
    """Test connection-related methods."""

    def test_is_connected_not_connected(self):
        """Test is_connected when not connected."""
        entry = TestMavLinkEntry(name="test_drone")
        entry._is_connected = Mock(return_value=False)

        assert entry.is_connected() is False
        entry._is_connected.assert_called_once()

    def test_is_connected_connected(self):
        """Test is_connected when connected."""
        entry = TestMavLinkEntry(name="test_drone")
        entry._is_connected = Mock(return_value=True)

        assert entry.is_connected() is True
        entry._is_connected.assert_called_once()

    def test_close_no_connection(self):
        """Test close when no connection exists."""
        entry = TestMavLinkEntry(name="test_drone")
        entry._conn = None
        entry._close_impl = Mock()

        entry.close()

        # Should not call _close_impl when _conn is None
        entry._close_impl.assert_not_called()
        assert entry._conn is None

    def test_close_with_connection(self):
        """Test close when connection exists."""
        entry = TestMavLinkEntry(name="test_drone")
        entry._conn = Mock()
        entry._close_impl = Mock()

        entry.close()

        entry._close_impl.assert_called_once()
        assert entry._conn is None

    def test_open_successful_connection(self):
        """Test successful connection opening."""
        entry = TestMavLinkEntry(name="test_drone")
        entry._con_str = "udp:localhost:14550"
        entry._baudrate = 115200
        entry._create_connection_impl = Mock(return_value=Mock())
        entry._heartbeat_wait = False

        entry.open()

        entry._create_connection_impl.assert_called_once_with(
            "udp:localhost:14550",
            115200,
        )
        assert entry._conn is not None

    def test_open_connection_exception(self):
        """Test connection opening with exception."""
        entry = TestMavLinkEntry(name="test_drone")
        entry._con_str = "udp:localhost:14550"
        entry._baudrate = 115200
        entry._create_connection_impl = Mock(
            side_effect=Exception("Connection failed")
        )

        with pytest.raises(
            ConnectionError,
            match="Error creating connection: Connection failed",
        ):
            entry.open()

        entry._create_connection_impl.assert_called_once()

    def test_open_with_heartbeat_wait_success(self):
        """Test connection opening with heartbeat wait (success)."""
        entry = TestMavLinkEntry(name="test_drone")
        entry._con_str = "udp:localhost:14550"
        entry._baudrate = 115200
        entry._create_connection_impl = Mock(return_value=Mock())
        entry._heartbeat_wait = True
        entry._wait_heartbeat_impl = Mock(return_value=True)

        entry.open()

        entry._wait_heartbeat_impl.assert_called_once_with(2.0)

    def test_open_with_heartbeat_wait_timeout(self):
        """Test connection opening with heartbeat wait (timeout)."""
        entry = TestMavLinkEntry(name="test_drone")
        entry._con_str = "udp:localhost:14550"
        entry._baudrate = 115200
        entry._create_connection_impl = Mock(return_value=Mock())
        entry._wait_heartbeat_impl = Mock()
        entry._heartbeat_wait = True
        entry._wait_heartbeat_impl = Mock(return_value=False)

        with pytest.raises(
            ConnectionError, match="No initial heartbeat received"
        ):
            entry.open()


class TestMavLinkEntryCallbacks:
    """Test callback-related methods."""

    def test_add_callback_not_connected(self):
        """Test adding callback when not connected."""
        entry = TestMavLinkEntry(name="test_drone")
        entry._is_connected = Mock(return_value=False)

        with pytest.raises(
            RuntimeError,
            match="Connection not established",
        ):
            entry.add_callback("test_callback", 10, Mock())

    def test_add_callback_connected(self):
        """Test adding callback when connected."""
        entry = TestMavLinkEntry(name="test_drone")
        entry._is_connected = Mock(return_value=True)
        callback_func = Mock()

        entry.add_callback("test_callback", 10, callback_func)

        assert "test_callback" in entry._callback
        descr = entry._callback["test_callback"]
        assert descr.callback == callback_func
        assert descr.rate_hz == 10

    def test_add_mav_reader_callback_not_connected(self):
        """Test adding MAV reader callback when not connected."""
        entry = TestMavLinkEntry(name="test_drone")
        entry._is_connected = Mock(return_value=False)

        with pytest.raises(RuntimeError, match="Connection not established"):
            entry.add_mav_reader_callback(1, 10, Mock())

    def test_add_mav_reader_callback_connected(self):
        """Test adding MAV reader callback when connected."""
        entry = TestMavLinkEntry(name="test_drone")
        entry._is_connected = Mock(return_value=True)
        entry._request_mav_message_impl = Mock()
        callback_func = Mock()

        entry.add_mav_reader_callback(1, 10, callback_func)

        entry._request_mav_message_impl.assert_called_once_with(1, 10)
        assert 1 in entry._mav_reader_callback
        descr = entry._mav_reader_callback[1]
        assert descr.callback == callback_func
        assert descr.rate_hz == 10


class TestMavLinkEntrySleeper:
    """Test the _sleeper_freq_hz method."""

    def test_sleeper_freq_hz_basic(self):
        """Test basic sleeper functionality."""
        entry = TestMavLinkEntry(name="test_drone")
        entry.logger = Mock()

        sleeper = entry._sleeper_freq_hz("test", 10.0)

        # Get first few sleep times
        sleep_times = [next(sleeper) for _ in range(3)]

        # All sleep times should be reasonable (not negative, not too large)
        for sleep_time in sleep_times:
            assert 0 <= sleep_time <= 0.5

    def test_sleeper_freq_hz_with_stats(self):
        """Test sleeper with statistics reporting."""
        entry = TestMavLinkEntry(name="test_drone")
        entry.logger = Mock()

        sleeper = entry._sleeper_freq_hz("test", 10.0, stats_period_s=0.1)

        # Get enough iterations to trigger stats
        _ = [next(sleeper) for _ in range(2)]

        # Logger should be called for stats
        assert entry.logger.info.called


class TestMavLinkEntryCallbackLoop:
    """Test the _callback_loop method."""

    def test_callback_loop_basic(self):
        """Test basic callback loop functionality."""
        entry = TestMavLinkEntry(name="test_drone")
        entry._callback_freq_hz = 10.0
        entry._stop_event = Mock()
        entry._stop_event.is_set = Mock(
            side_effect=[False, False, False, True]
        )  # Stop after 3 iterations
        entry.logger = Mock()

        # Add a callback
        callback_func = Mock()
        entry._callback["test_callback"] = MavLinkEntry.CallbackDescription(
            callback=callback_func, rate_hz=5
        )

        # Mock the sleeper
        with patch.object(entry, "_sleeper_freq_hz") as mock_sleeper:
            mock_sleeper.return_value = iter([0.1, 0.1, 0.1, 0.1])

            entry._callback_loop()

        # Callback should be called (after tic > 0 and tic % period_tics == 0)
        # With rate_hz=5 and callback_freq_hz=10, period_tics = 10/5 = 2
        # So callback should be called when tic=2, 4, 6, etc.
        assert callback_func.called

    def test_callback_loop_with_exception(self):
        """Test callback loop with exception in callback."""
        entry = TestMavLinkEntry(name="test_drone")
        entry._callback_freq_hz = 10.0
        entry._stop_event = Mock()
        entry._stop_event.is_set = Mock(
            side_effect=[False, True]
        )  # Stop after 1 iteration
        entry.logger = Mock()

        # Add a callback that raises exception
        callback_func = Mock(side_effect=Exception("Callback error"))
        entry._callback["test_callback"] = MavLinkEntry.CallbackDescription(
            callback=callback_func, rate_hz=5
        )

        # Mock the sleeper
        with patch.object(entry, "_sleeper_freq_hz") as mock_sleeper:
            mock_sleeper.return_value = iter([0.1])

            entry._callback_loop()

        # Stop event should be set due to exception
        entry._stop_event.set.assert_called()


class TestMavLinkEntryProcessLoop:
    """Test the _process_loop class method."""

    def test_process_loop_success(self):
        """Test successful process loop execution."""
        start_event = mp.Event()
        stop_event = mp.Event()
        mailbox = MailBox("test_mailbox")

        # Mock the entry class
        with (
            patch.object(TestMavLinkEntry, "get_config") as mock_config,
            patch.object(TestMavLinkEntry, "__init__") as mock_init,
            patch.object(TestMavLinkEntry, "open") as mock_open,
            patch.object(TestMavLinkEntry, "_start_entry_impl") as mock_start,
            patch.object(TestMavLinkEntry, "close") as mock_close,
        ):

            mock_config.return_value = {"name": "test"}
            mock_init.return_value = None

            # Start the process loop in a thread to avoid blocking
            def run_process():
                TestMavLinkEntry._process_loop(
                    start_event, stop_event, mailbox
                )

            thread = threading.Thread(target=run_process)
            thread.start()

            # Wait a bit then stop
            time.sleep(0.1)
            stop_event.set()
            thread.join(timeout=2)

            mock_open.assert_called_once()
            mock_start.assert_called_once_with(mailbox, stop_event)
            mock_close.assert_called_once()

    def test_process_loop_connection_error(self):
        """Test process loop with connection error."""
        start_event = mp.Event()
        stop_event = mp.Event()
        mailbox = MailBox("test_mailbox")

        with (
            patch.object(TestMavLinkEntry, "get_config") as mock_config,
            patch.object(
                TestMavLinkEntry,
                "open",
                side_effect=ConnectionError("Connection failed"),
            ),
        ):

            mock_config.return_value = {"name": "test"}

            TestMavLinkEntry._process_loop(start_event, stop_event, mailbox)

            # Should not set start event on connection error
            assert not start_event.is_set()


class TestThreadingMavLinkEntryImpl(ThreadingMavLinkEntry):
    """Test implementation of ThreadingMavLinkEntry with mocks."""

    def _create_connection_impl(self, con_str: str, baudrate: int, **kwargs):
        """Mock connection creation."""
        return Mock()

    def _create_thread(self, target, name, daemon=True):
        """Mock thread creation."""
        return Mock()

    def _close_impl(self):
        """Mock close implementation - call parent implementation."""
        super()._close_impl()

    @classmethod
    def get_config(cls):
        """Mock config."""
        return {"name": "test"}

    def _get_mavlink_constants(self):
        """Mock MAVLink constants."""
        return Mock()

    def _is_connected(self) -> bool:
        """Mock connection status."""
        return self._conn is not None

    def _handle_connection_exception(self, exception: Exception):
        """Mock exception handling."""
        raise exception

    def _start_entry_impl(self, mailbox: MailBox, stop_event: mp.Event):
        """Mock start entry - call parent implementation."""
        super()._start_entry_impl(mailbox, stop_event)

    def _wait_heartbeat_impl(self, timeout: float = 2.0):
        """Mock wait heartbeat."""
        return True

    def _receive_mav_message_impl(self, blocking: bool, timeout: float):
        """Mock receive MAV message."""
        return None, None

    def _request_mav_message_impl(self, message_id: int, rate_hz: int):
        """Mock request MAV message."""
        return None, None


class TestThreadingMavLinkEntry:
    """Test ThreadingMavLinkEntry functionality."""

    def test_start_entry_impl_no_callbacks(self):
        """Test _start_entry_impl with no callbacks."""
        entry = TestThreadingMavLinkEntryImpl(name="test_drone")
        mailbox = MailBox("test_mailbox")
        stop_event = Mock()

        entry._start_entry_impl(mailbox, stop_event)

        assert entry._mailbox == mailbox
        assert entry._stop_event == stop_event
        # No threads should be created when no callbacks
        assert entry._reader_thread is None
        assert entry._callback_thread is None

    def test_start_entry_impl_with_mav_reader_callback(self):
        """Test _start_entry_impl with MAV reader callback."""
        entry = TestThreadingMavLinkEntryImpl(name="test_drone")
        entry._mav_reader_callback[1] = MavLinkEntry.CallbackDescription(
            callback=Mock(), rate_hz=10
        )
        mailbox = MailBox("test_mailbox")
        stop_event = Mock()

        entry._start_entry_impl(mailbox, stop_event)

        # Reader thread should be created when MAV reader callback exists
        assert entry._reader_thread is not None
        assert entry._callback_thread is None

    def test_start_entry_impl_with_callback(self):
        """Test _start_entry_impl with regular callback."""
        entry = TestThreadingMavLinkEntryImpl(name="test_drone")
        entry._callback["test"] = MavLinkEntry.CallbackDescription(
            callback=Mock(), rate_hz=10
        )
        mailbox = MailBox("test_mailbox")
        stop_event = Mock()

        entry._start_entry_impl(mailbox, stop_event)

        # Callback thread should be created when callback exists
        assert entry._callback_thread is not None
        assert entry._reader_thread is None

    def test_close_impl_with_threads(self):
        """Test _close_impl with active threads."""
        entry = TestThreadingMavLinkEntryImpl(name="test_drone")
        mock_reader_thread = Mock()
        mock_callback_thread = Mock()
        entry._reader_thread = mock_reader_thread
        entry._callback_thread = mock_callback_thread

        # Call the parent implementation directly
        entry._close_impl()

        mock_reader_thread.join.assert_called_once_with(timeout=2)
        mock_callback_thread.join.assert_called_once_with(timeout=2)

    def test_close_impl_no_threads(self):
        """Test _close_impl with no threads."""
        entry = TestThreadingMavLinkEntryImpl(name="test_drone")
        entry._reader_thread = None
        entry._callback_thread = None

        # Should not raise any exceptions when no threads exist
        entry._close_impl()


class TestPyMavLinkEntryIntegration:
    """Test PyMavLinkEntry specific functionality."""

    def test_pymavlink_entry_initialization_url(self):
        """Test PyMavLinkEntry initialization with URL."""
        entry = TestPyMavLinkEntry(
            name="test_drone", url="udp:localhost:14550"
        )

        assert entry._con_str == "udp:localhost:14550"
        assert entry._baudrate == 115200

    def test_pymavlink_entry_initialization_device(self):
        """Test PyMavLinkEntry initialization with device."""
        entry = TestPyMavLinkEntry(
            name="test_drone", device=("/dev/ttyUSB0", 57600)
        )

        assert entry._con_str == "/dev/ttyUSB0"
        assert entry._baudrate == 57600

    def test_pymavlink_entry_initialization_device_default_baudrate(self):
        """Test PyMavLinkEntry initialization with device and default
        baudrate.
        """
        entry = TestPyMavLinkEntry(name="test_drone", device=("/dev/ttyUSB0",))

        assert entry._con_str == "/dev/ttyUSB0"
        assert entry._baudrate == 115200

    def test_pymavlink_entry_initialization_no_params(self):
        """Test PyMavLinkEntry initialization with no connection params."""
        with pytest.raises(
            ValueError, match="Either url or device must be provided"
        ):
            TestPyMavLinkEntry(name="test_drone")

    def test_pymavlink_entry_initialization_both_params(self):
        """Test PyMavLinkEntry initialization with both URL and device."""
        with pytest.raises(
            ValueError, match="Only one of url or device must be provided"
        ):
            TestPyMavLinkEntry(
                name="test_drone",
                url="udp:localhost:14550",
                device=("/dev/ttyUSB0",),
            )

    def test_pymavlink_entry_initialization_invalid_device(self):
        """Test PyMavLinkEntry initialization with invalid device tuple."""
        with pytest.raises(ValueError, match="Device must be a tuple of"):
            TestPyMavLinkEntry(
                name="test_drone", device=("/dev/ttyUSB0", 57600, "extra")
            )

    def test_pymavlink_entry_wait_heartbeat_no_connection(self):
        """Test _wait_heartbeat_impl with no connection."""
        entry = TestPyMavLinkEntry(
            name="test_drone", url="udp:localhost:14550"
        )
        entry._conn = None

        with pytest.raises(RuntimeError, match="Connection not established"):
            entry._wait_heartbeat_impl()

    def test_pymavlink_entry_wait_heartbeat_success(self):
        """Test _wait_heartbeat_impl with successful heartbeat."""
        entry = TestPyMavLinkEntry(
            name="test_drone", url="udp:localhost:14550"
        )
        entry._conn = Mock()
        entry._conn.wait_heartbeat = Mock(return_value=True)
        entry.logger = Mock()

        result = entry._wait_heartbeat_impl(timeout=1.0)

        assert result is True
        entry._conn.wait_heartbeat.assert_called_once_with(timeout=1.0)

    def test_pymavlink_entry_wait_heartbeat_timeout(self):
        """Test _wait_heartbeat_impl with timeout."""
        entry = TestPyMavLinkEntry(
            name="test_drone", url="udp:localhost:14550"
        )
        entry._conn = Mock()
        entry._conn.wait_heartbeat = Mock(return_value=False)
        entry.logger = Mock()

        result = entry._wait_heartbeat_impl(timeout=1.0)

        assert result is False
        entry._conn.wait_heartbeat.assert_called_once_with(timeout=1.0)

    def test_pymavlink_entry_is_connected_true(self):
        """Test _is_connected when connected."""
        entry = TestPyMavLinkEntry(
            name="test_drone", url="udp:localhost:14550"
        )
        entry._conn = Mock()
        entry._conn.mav = Mock()

        assert entry._is_connected() is True

    def test_pymavlink_entry_is_connected_false_no_conn(self):
        """Test _is_connected when no connection."""
        entry = TestPyMavLinkEntry(
            name="test_drone", url="udp:localhost:14550"
        )
        entry._conn = None

        assert entry._is_connected() is False

    def test_pymavlink_entry_is_connected_false_no_mav(self):
        """Test _is_connected when no mav object."""
        entry = TestPyMavLinkEntry(
            name="test_drone", url="udp:localhost:14550"
        )
        entry._conn = Mock()
        entry._conn.mav = None

        assert entry._is_connected() is False

    def test_pymavlink_entry_close_impl(self):
        """Test _close_impl."""
        entry = TestPyMavLinkEntry(
            name="test_drone", url="udp:localhost:14550"
        )
        entry._conn = Mock()

        entry._close_impl()

        entry._conn.close.assert_called_once()

    def test_pymavlink_entry_mav_reader_loop(self):
        """Test _mav_reader_loop."""
        entry = TestPyMavLinkEntry(
            name="test_drone", url="udp:localhost:14550"
        )
        entry._stop_event = Mock()
        entry._stop_event.is_set = Mock(side_effect=[False, False, True])
        entry.logger = Mock()

        # Mock message
        mock_message = Mock()
        entry._receive_mav_message_impl = Mock(
            side_effect=[(mock_message, 1), (None, None), (None, None)]
        )

        # Add callback
        callback_func = Mock()
        entry._mav_reader_callback[1] = MavLinkEntry.CallbackDescription(
            callback=callback_func, rate_hz=10
        )

        entry._mav_reader_loop()

        callback_func.assert_called_once_with(mock_message)
        entry._stop_event.set.assert_called()

    def test_pymavlink_entry_mav_reader_loop_callback_exception(self):
        """Test _mav_reader_loop with callback exception."""
        entry = TestPyMavLinkEntry(
            name="test_drone", url="udp:localhost:14550"
        )
        entry._stop_event = Mock()
        entry._stop_event.is_set = Mock(side_effect=[False, True])
        entry.logger = Mock()

        # Mock message
        mock_message = Mock()
        entry._receive_mav_message_impl = Mock(return_value=(mock_message, 1))

        # Add callback that raises exception
        callback_func = Mock(side_effect=Exception("Callback error"))
        entry._mav_reader_callback[1] = MavLinkEntry.CallbackDescription(
            callback=callback_func, rate_hz=10
        )

        entry._mav_reader_loop()

        entry.logger.fatal.assert_called()
        entry._stop_event.set.assert_called()

    def test_pymavlink_entry_request_mav_message_impl(self):
        """Test _request_mav_message_impl."""
        entry = TestPyMavLinkEntry(
            name="test_drone", url="udp:localhost:14550"
        )
        entry._conn = Mock()
        entry._conn.target_system = 1
        entry._conn.target_component = 1
        entry._conn.mav = Mock()
        entry._conn.mav.command_long_send = Mock(return_value=True)

        with patch(
            "GDCOpticalSensors.platforms.mav.pymavlink.mavutil"
        ) as mock_mavutil:
            mock_mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL = 511

            entry._request_mav_message_impl(1, 10)

            entry._conn.mav.command_long_send.assert_called_once()

    def test_pymavlink_entry_request_mav_message_impl_fallback(self):
        """Test _request_mav_message_impl with fallback to data stream."""
        entry = TestPyMavLinkEntry(
            name="test_drone", url="udp:localhost:14550"
        )
        entry._conn = Mock()
        entry._conn.target_system = 1
        entry._conn.target_component = 1
        entry._conn.mav = Mock()
        entry._conn.mav.command_long_send = Mock(return_value=False)
        entry._conn.mav.request_data_stream_send = Mock()

        with patch(
            "GDCOpticalSensors.platforms.mav.pymavlink.mavutil"
        ) as mock_mavutil:
            mock_mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL = 511
            mock_mavutil.mavlink.MAV_DATA_STREAM_ALL = 0

            entry._request_mav_message_impl(1, 10)

            entry._conn.mav.request_data_stream_send.assert_called_once()
