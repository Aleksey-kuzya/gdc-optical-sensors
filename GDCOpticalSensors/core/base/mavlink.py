"""
MavLinkEntry - Abstract base class for MavLink implementations.
"""

from abc import abstractmethod
from dataclasses import dataclass
import functools
import multiprocessing as mp
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from GDCOpticalSensors.core.base.mail import MailBox
from GDCOpticalSensors.core.logger import get_logger


class MavLinkEntry:
    """Abstract base class for MavLink implementations."""

    @dataclass
    class CallbackDescription:
        callback: Callable
        rate_hz: int = None
        period_tics: int = None
        id: int = None
        name: str = None

    def __init__(
        self,
        name: str,
        heartbeat_wait: bool = False,
        mav_reader_freq_hz: float = 500,
        callback_freq_hz: float = 300,
    ):
        """Initialize base MavLink entry.

        Args:
            name: Name of the MavLink entry
        """
        self.logger = get_logger("MavLinkEntry.{0}".format(name))
        self.name: str = name

        # Basic state
        self._conn: Any = None
        self._mailbox: MailBox = None

        self._heartbeat_wait: bool = heartbeat_wait
        self._mav_reader_freq_hz: float = mav_reader_freq_hz
        self._callback_freq_hz: float = callback_freq_hz

        # Callbacks - will be initialized by subclasses
        self._mav_reader_callback: Dict[
            int, MavLinkEntry.CallbackDescription
        ] = {}
        self._callback: Dict[str, MavLinkEntry.CallbackDescription] = {}

        # Threading objects - will be created by subclasses
        self._stop_event: Any = None
        self._reader_thread: Any = None
        self._callback_thread: Any = None

    def add_callback(
        self,
        name: str,
        rate_hz: int,
        callback: Optional[Callable],
    ):
        """Add callback.

        Args:
            name: Name of the callback
            rate_hz: Rate in Hz
            callback: Callback function

        Raises:
            RuntimeError: If connection is not opened
        """
        if not self.is_connected():
            raise RuntimeError(
                "Connection not established. Call open() first."
            )

        descr = MavLinkEntry.CallbackDescription(
            callback=callback,
            rate_hz=rate_hz,
        )
        self._callback[name] = descr
        self.logger.info(
            "Callback {0} with rate {1} Hz added".format(name, rate_hz),
        )

    def add_mav_reader_callback(
        self,
        message_descr: Tuple[str, int],
        rate_hz: int,
        callback: Optional[Callable],
    ):
        """Add MAV reader callback.

        Args:
            message_id: Message ID
            rate_hz: Rate in Hz
            callback: Callback function

        Raises:
            RuntimeError: If connection is not opened
        """
        if not self.is_connected():
            raise RuntimeError(
                "Connection not established. Call open() first."
            )
        message_name, message_id = message_descr

        # try to set message interval
        self._request_mav_message_impl(
            message_id,
            rate_hz,
        )

        descr = MavLinkEntry.CallbackDescription(
            callback=callback,
            rate_hz=rate_hz,
            id=message_id,
            name=message_name,
        )
        self._mav_reader_callback[message_name] = descr
        self.logger.info(
            "Reader callback for message "
            "with id {0} with rate {1} Hz added".format(
                (message_name, message_id), rate_hz
            ),
        )

    def is_connected(self) -> bool:
        """Check if connection is established and active.

        Returns:
            True if connected, False otherwise
        """
        return self._is_connected()

    def close(self):
        """Close the connection to the drone."""
        if self._conn is not None:
            self._close_impl()
            self._conn = None

    def open(self, timeout: float = 5.0):
        """Open the connection to the drone.

        Args:
            timeout: Timeout in seconds to wait for initial heartbeat

        Raises:
            ConnectionError: If connection cannot be established or heartbeat
            is not received
        """
        try:
            self._conn = self._create_connection_impl(
                self._con_str, self._baudrate
            )
        except Exception as e:
            raise ConnectionError(f"Error creating connection: {e}")
        self.logger.info(
            "Connection opened: {0}".format(self._con_str),
        )

        # Wait for initial heartbeat with very short timeout
        if not self._heartbeat_wait:
            return

        if self._wait_heartbeat_impl(timeout):
            self.logger.info(
                "Initial heartbeat received, connection established"
            )
        else:
            raise ConnectionError(
                "No initial heartbeat received, but connection opened"
            )

    def _sleeper_freq_hz(
        self, name: str, freq_hz: float, stats_period_s: float = None
    ):
        """Sleeper for frequency control.

        Args:
            name: Name of the sleeper
            freq_hz: Frequency in Hz
            stats_period_s: Period in seconds for statistics

        Returns:
            Generator for sleep times
        """
        it = 0
        if stats_period_s is not None:
            it_period_it = int(stats_period_s * freq_hz)

        period_s = 1 / freq_hz
        start_time = time.perf_counter()
        next_time = start_time + period_s

        while True:
            it += 1
            if stats_period_s is not None and it % it_period_it == 0:
                end_time = time.perf_counter()
                self.logger.info(
                    f"{0} freq, hz: {1}".format(
                        name,
                        it_period_it / (end_time - start_time),
                    ),
                )
                start_time = end_time

            current_time = time.perf_counter()
            sleep_time = next_time - current_time - 0.0001
            sleep_time = sleep_time if sleep_time > 0 else 0
            next_time += period_s

            yield sleep_time

    def _callback_loop(self):
        """Callback loop."""
        for name, descr in self._callback.items():
            tics_callback = int(self._callback_freq_hz / descr.rate_hz)
            self._callback[name].period_tics = tics_callback

        tic = 0
        sleeper = self._sleeper_freq_hz(
            name="writer",
            freq_hz=self._callback_freq_hz,
            stats_period_s=10.0,
        )

        while not self._stop_event.is_set():
            for callback_name, descr in self._callback.items():
                if tic % descr.period_tics == 0 and tic > 0:
                    try:
                        descr.callback()
                    except Exception as e:
                        self.logger.error(
                            "Error in callback {0}: {1}".format(
                                callback_name,
                                e,
                            ),
                        )
                        # Не останавливаем цикл из-за ошибки в одном колбэке
                        # self._stop_event.set()
                        # break

            tic += 1
            time.sleep(next(sleeper))

        self._stop_event.set()

    @classmethod
    def _process_loop(
        cls,
        start_event: mp.Event,
        stop_event: mp.Event,
        mailbox: MailBox,
    ):
        """Process loop.

        Args:
            start_event: Start event
            stop_event: Stop event
            mailbox: Mailbox

        Raises:
            ConnectionError: If connection cannot be established
        """
        from GDCOpticalSensors.core.logger import get_logger

        logger = get_logger("PyMavLinkEntry.process")

        config = cls.get_config()
        logger.info(f"Starting PyMavLinkEntry process with config: {config}")
        entry = cls(**dict(config))
        try:
            entry.open()
        except (ConnectionError, IOError) as e:
            logger.error(f"Error opening connection: {e}")
            return

        entry._start_entry_impl(mailbox, stop_event)
        start_event.set()

        try:
            while not stop_event.is_set():
                time.sleep(0.5)
        except KeyboardInterrupt:
            logger.info("Process loop stopping...: KeyboardInterrupt")
        except Exception as e:
            logger.fatal("Process loop stopping...")
            logger.exception(e)

        start_event.clear()

        entry.close()

    def _mav_reader_loop(self):
        """MAVLink reader loop.

        Raises:
            RuntimeError: If connection is not opened
            Exception: If error in mav reader callback
        """
        match_names = []
        for _, descr in self._mav_reader_callback.items():
            print(f"Reader callback: {descr.name}, {descr.id}")
            match_names.append(descr.name)
        try:
            while not self._stop_event.is_set():
                match, id = self._receive_mav_message_impl(
                    blocking=True,
                    timeout=0.5,
                    masks=match_names,
                )
                if match and id is not None:
                    if match.msgname in self._mav_reader_callback:
                        self._mav_reader_callback[match.msgname].callback(
                            match,
                        )
        except Exception as e:
            self.logger.fatal(
                "Error in mav reader loop: {0}".format(e),
            )

        self._stop_event.set()

    @abstractmethod
    def _create_connection_impl(self, con_str: str, baudrate: int, **kwargs):
        """Create MAVLink connection.

        Args:
            con_str: Connection string (URL or device)
            baudrate: Data transmission rate
            **kwargs: Additional connection parameters

        Returns:
            MAVLink connection object
        """
        raise NotImplementedError(
            "Subclasses must implement _create_connection_impl"
        )

    @abstractmethod
    def _close_impl(self):
        """Close the connection to the drone."""
        raise NotImplementedError("Subclasses must implement _close_impl")

    @classmethod
    @abstractmethod
    def get_config(cls):
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def _get_mavlink_constants(self):
        """Get MAVLink constants.

        Returns:
            Object containing MAVLink constants
        """
        raise NotImplementedError(
            "Subclasses must implement _get_mavlink_constants"
        )

    @abstractmethod
    def _is_connected(self) -> bool:
        """Check if connection is established and active.

        Returns:
            True if connected, False otherwise
        """
        raise NotImplementedError("Subclasses must implement is_connected")

    @abstractmethod
    def _start_entry_impl(self, mailbox: MailBox, stop_event: mp.Event):
        """Start the entry.

        Args:
            mailbox: Mailbox
            stop_event: Stop event
        """
        raise NotImplementedError("Subclasses must implement _start_entry")

    def _receive_mav_message_impl(
        self,
        blocking: bool,
        timeout: float,
        masks: Optional[List[str]] = None,
    ) -> Tuple[Any, int]:
        """Receive MAV message.

        Args:
            blocking: Blocking mode
            timeout: Timeout in seconds
            masks: Masks to filter messages

        Returns:
            Tuple[Any, int]: Tuple containing the message and the message id
        """
        raise NotImplementedError(
            "Subclasses must implement _receive_mav_message_impl",
        )

    @abstractmethod
    def _request_mav_message_impl(self, message_id: int, rate_hz: int):
        """Request MAV message.

        Args:
            message_id: Message ID
            rate_hz: Rate in Hz
        """
        raise NotImplementedError(
            "Subclasses must implement _request_mav_message_impl",
        )

    @abstractmethod
    def _wait_heartbeat_impl(self, timeout: float = 2.0):
        """Wait for heartbeat.

        Returns:
            True if heartbeat received, False if timeout
        """
        raise NotImplementedError("Subclasses must implement _wait_heartbeat")

    @staticmethod
    def callback(perf_period_s: float = 10.0, perf_enabled: bool = False):
        """
        Decorator for profiling FPS functions.

        Args:
            name: Profiler name
            period_s: Period in seconds for output statistics
            enabled: Whether profiling is enabled (default: None)
        """

        def decorator(func: Callable) -> Callable:
            # Use global setting if enabled is None
            profiling_enabled = perf_enabled

            # If profiling is disabled, return the original function
            if not profiling_enabled:
                return func

            # Profiler state
            state = {
                "last_time_s": None,
                "it": 0,
                "period_s": perf_period_s,
                "name": func.__name__,
            }

            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                # Update statistics
                time_s = time.time()
                state["it"] += 1

                if state["last_time_s"] is None:
                    state["last_time_s"] = time_s
                    return func(*args, **kwargs)

                dt = time_s - state["last_time_s"]
                if dt < state["period_s"]:
                    return func(*args, **kwargs)

                # Calculate FPS
                fps = state["it"] / dt
                state["last_time_s"] = time_s
                state["it"] = 0

                # Output statistics (try to find logger in self)
                if args and hasattr(args[0], "logger"):
                    args[0].logger.info(
                        "{0}. FPS: {1:.1f}".format(state["name"], fps),
                    )

                return func(*args, **kwargs)

            return wrapper

        return decorator


class ThreadingMavLinkEntry(MavLinkEntry):
    """Base class that implements threading and synchronization primitives."""

    def _start_entry_impl(self, mailbox: MailBox, stop_event):
        """Start the entry.

        Args:
            mailbox: Mailbox
            stop_event: Stop event
        """
        import threading

        self._mailbox = mailbox
        self._stop_event = stop_event

        # Create threads if needed
        if len(self._mav_reader_callback) > 0 and self._reader_thread is None:
            self._reader_thread = threading.Thread(
                target=self._mav_reader_loop,
                name=f"{self.name}-reader",
                daemon=True,
            )
        if len(self._callback) > 0 and self._callback_thread is None:
            self._callback_thread = threading.Thread(
                target=self._callback_loop,
                name=f"{self.name}-writer",
                daemon=True,
            )

        # Start threads
        if self._reader_thread is not None:
            self._reader_thread.start()
        if self._callback_thread is not None:
            self._callback_thread.start()

    def _close_impl(self):
        """Close the connection to the drone."""
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=2)
        if self._callback_thread is not None:
            self._callback_thread.join(timeout=2)
