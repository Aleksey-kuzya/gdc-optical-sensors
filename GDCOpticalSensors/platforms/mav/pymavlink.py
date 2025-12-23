"""
PyMavLinkEntry - MAVLink-specific implementation with pymavlink library.
"""

from typing import Any, List, Optional, Tuple

from pymavlink import mavutil

from GDCOpticalSensors.core.base.mavlink import MavLinkEntry


class PyMavLinkEntry(MavLinkEntry):
    """Base class that implements pymavlink-specific functionality."""

    def __init__(
        self,
        url: Optional[str] = None,
        device: Optional[Tuple[str, int]] = None,
        *args,
        **kwargs,
    ):
        """Initialize PyMavLinkEntry.
        Args:
            url: URL of the connection
            device: Device of the connection
            *args: Additional arguments
            **kwargs: Additional keyword arguments
        """
        super().__init__(*args, **kwargs)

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

    def _close_impl(self):
        """Close the connection to the drone."""
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception as e:
                self.logger.warning(f"Error closing connection: {e}")

    def reconnect(self) -> bool:
        """Переподключение к MAVLink.

        Закрывает текущее соединение и создаёт новое.

        Returns:
            bool: True если переподключение успешно, False в случае ошибки.
        """
        self.logger.info(
            f"Attempting to reconnect to {self._con_str}..."
        )

        # Закрываем текущее соединение
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception as e:
                self.logger.warning(f"Error closing connection: {e}")
            self._conn = None

        # Создаём новое соединение
        try:
            self._conn = self._create_connection_impl(
                self._con_str, self._baudrate
            )
            self.logger.info(
                f"Reconnection successful to {self._con_str}"
            )
            return True
        except Exception as e:
            self.logger.error(f"Reconnection failed: {e}")
            return False

    def _create_connection_impl(self, con_str: str, baudrate: int):
        """Create real MAVLink connection using pymavlink."""
        connection = mavutil.mavlink_connection(
            con_str,
            baudrate,
            source_system=1,
            source_component=191,
            autoreconnect=True,
        )

        return connection

    def _get_mavlink_constants(self):
        """Get real MAVLink constants from pymavlink."""
        return mavutil.mavlink

    def _wait_heartbeat_impl(self, timeout: float = 2.0):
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

    def _is_connected(self) -> bool:
        """Check if connection is established and active.

        Returns:
            bool: True if connected, False otherwise
        """
        return (
            self._conn is not None
            and hasattr(self._conn, "mav")
            and self._conn.mav is not None
        )

    def _receive_mav_message_impl(
        self,
        blocking: bool,
        timeout: float,
        masks: Optional[List[str]] = None,
    ) -> Tuple[Any, str]:
        """Receive MAV message.

        Args:
            blocking: Blocking mode
            timeout: Timeout in seconds
        """
        msg = self._conn.recv_match(
            type=masks, blocking=blocking, timeout=timeout
        )
        return (msg, msg.msgname) if msg else (None, None)

    def _request_mav_message_impl(self, message_id: int, rate_hz: int):
        """Request MAV message.

        Args:
            message_id: Message ID
            period_us: Period in microseconds
        """
        period_us = int((1 / rate_hz) * 1e6)
        self._conn.mav.command_long_send(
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
        )
