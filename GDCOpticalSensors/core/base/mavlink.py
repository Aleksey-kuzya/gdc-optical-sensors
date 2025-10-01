from abc import abstractmethod
from dataclasses import dataclass
import multiprocessing as mp
import threading
import time
from typing import Callable, Dict, Optional, Tuple

from pymavlink import mavutil
import serial

from GDCOpticalSensors.core.base.mail import MailBox
from GDCOpticalSensors.core.logger import get_logger


class MavLinkEntry:
    """MavLink Drone."""

    @dataclass
    class CallbackDescription:
        callback: Callable
        rate_hz: int = None
        period_tics: int = None

    def __init__(
        self,
        name: str,
        url: Optional[str] = None,
        device: Optional[Tuple[str, int]] = None,
        mav_reader_freq_hz: int = 100,
        callback_freq_hz: int = 300,
        heartbeat_wait: bool = False,
    ):
        self.logger = get_logger("MavLinkEntry.{0}".format(name))

        self.name: str = name
        self.heartbeat_wait: bool = heartbeat_wait

        # Choose connection method: url or device
        if url is None and device is None:
            raise ValueError("Either url or device must be provided")

        if url is not None and device is not None:
            raise ValueError("Only one of url or device must be provided")

        if url is not None:
            self._con_str: str = url
            self._baudrate: int = 115200
        else:
            if len(device) < 1 or len(device) > 2:
                raise ValueError(
                    "Device must be a tuple of (device) or (device, baudrate)",
                )

            self._con_str: str = device[0]
            if len(device) == 2:
                self._baudrate: int = device[1]
            else:
                self._baudrate: int = 115200

        self._conn = None

        # Callbacks
        self._mav_reader_callback: Dict[
            int,
            MavLinkEntry.CallbackDescription,
        ] = {}
        self._callback: Dict[str, MavLinkEntry.CallbackDescription] = {}

        self._stop_event: mp.Event = None
        # Threads for reader and writer
        self._reader_thread = threading.Thread(
            target=self._mav_reader_loop,
            name=f"{name}-reader",
            daemon=True,
        )
        self._callback_thread = threading.Thread(
            target=self._callback_loop,
            name=f"{name}-writer",
            daemon=True,
        )

        self._mav_reader_freq_hz = mav_reader_freq_hz
        self._callback_freq_hz = callback_freq_hz

        self._mailbox: MailBox = None

    @classmethod
    @abstractmethod
    def get_config(cls):
        raise NotImplementedError("Not implemented")

    def open(self, timeout: float = 2.0):

        try:
            self._conn = mavutil.mavlink_connection(
                self._con_str,
                self._baudrate,
                source_system=1,
                source_component=191,
                autoreconnect=True,
            )
        except serial.serialutil.SerialException:
            raise IOError("Can't open serial device")

        self.logger.info(
            "Connection opened: {0}".format(self._con_str),
        )

        # Wait for initial heartbeat with very short timeout
        if not self.heartbeat_wait:
            return

        if self._wait_heartbeat(timeout):
            self.logger.info(
                "Initial heartbeat received, connection established"
            )
        else:
            raise ConnectionError(
                "No initial heartbeat received, but connection opened"
            )

    def _wait_heartbeat(self, timeout: float = 2.0):
        """Wait for heartbeat from the drone.

        Args:
            timeout: Timeout in seconds to wait for heartbeat

        Returns:
            bool: True if heartbeat received, False if timeout

        Raises:
            RuntimeError: If connection is not established
        """
        if self._conn is None:
            raise RuntimeError(
                "Connection not established. Call open() first."
            )

        self.logger.info(f"Waiting for heartbeat with timeout {timeout}s...")
        ret = self._conn.wait_heartbeat(timeout=timeout)

        if ret:
            return True
        else:
            self.logger.warning(f"Heartbeat timeout after {timeout}s")
            return False

    def _sleeper_freq_hz(
        self, name: str, freq_hz: float, stats_period_s: float = None
    ):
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

    def _mav_reader_loop(self):
        while not self._stop_event.is_set():
            match = self._conn.recv_match(blocking=True, timeout=0.5)
            if match:
                if match.id in self._mav_reader_callback:
                    try:
                        self._mav_reader_callback[match.id].callback(match)
                    except Exception as e:
                        self.logger.fatal(
                            "Error in mav reader callback {0}: {1}".format(
                                match.id,
                                e,
                            ),
                        )
                        break

        self._stop_event.set()

    def _callback_loop(self):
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
            for _, descr in self._callback.items():
                if tic % descr.period_tics == 0 and tic > 0:
                    try:
                        descr.callback()
                    except Exception as e:
                        self.logger.fatal(
                            "Error in callback {0}: {1}".format(
                                name,
                                e,
                            ),
                        )
                        self._stop_event.set()
                        break

            tic += 1
            time.sleep(next(sleeper))

        self._stop_event.set()

    @classmethod
    def process_loop(
        cls,
        start_event: mp.Event,
        stop_event: mp.Event,
        mailbox: MailBox,
    ):
        logger = get_logger("MavLinkEntry.process")

        config = cls.get_config()
        logger.info(f"Starting MavLinkEntry process with config: {config}")
        entry = cls(**dict(config))
        try:
            entry.open()
        except (ConnectionError, IOError) as e:
            logger.error(f"Error opening connection: {e}")
            return

        entry._start_entry(mailbox, stop_event)
        start_event.set()

        while not stop_event.is_set():
            time.sleep(0.5)

        start_event.clear()

        entry.close()

    def _start_entry(self, mailbox: MailBox, stop_event: mp.Event):
        self._mailbox = mailbox
        self._stop_event = stop_event

        if len(self._mav_reader_callback) > 0:
            self._reader_thread.start()
        if len(self._callback) > 0:
            self._callback_thread.start()

    def close(self):
        if len(self._mav_reader_callback) > 0:
            self._reader_thread.join(timeout=2)
        if len(self._callback) > 0:
            self._callback_thread.join(timeout=2)

        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def is_connected(self) -> bool:
        """Check if connection is established and active.

        Returns:
            bool: True if connected, False otherwise
        """
        return (
            self._conn is not None
            and hasattr(self._conn, "mav")
            and self._conn.mav is not None
        )

    def add_mav_reader_callback(
        self,
        message_id: int,
        rate_hz: int,
        callback: Optional[Callable],
    ):
        if not self.is_connected():
            raise RuntimeError(
                "Connection not established. Call open() first."
            )

        period_us = int((1 / rate_hz) * 1e6)

        # try to set message interval
        if not self._conn.mav.command_long_send(
            self._conn.target_system,
            self._conn.target_component,
            mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
            0,
            message_id,
            period_us,
            0,
            0,
            0,
            0,
            0,
        ):
            # fallback to data stream
            self._conn.mav.request_data_stream_send(
                self._conn.target_system,
                self._conn.target_component,
                mavutil.mavlink.MAV_DATA_STREAM_ALL,
                rate_hz,
                1,
            )

        descr = MavLinkEntry.CallbackDescription(
            callback=callback,
            rate_hz=rate_hz,
        )
        self._mav_reader_callback[message_id] = descr
        self.logger.info(
            "Reader callback for message "
            "with id {0} with rate {1} Hz added".format(message_id, rate_hz),
        )

    def add_callback(
        self,
        name: str,
        rate_hz: int,
        callback: Optional[Callable],
    ):
        descr = MavLinkEntry.CallbackDescription(
            callback=callback,
            rate_hz=rate_hz,
        )
        self._callback[name] = descr
        self.logger.info(
            "Callback {0} with rate {1} Hz added".format(name, rate_hz),
        )
