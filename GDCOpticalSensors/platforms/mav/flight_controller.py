"""
MavLinkFlightController - MAVLink implementation for flight controller.
"""

import time
from typing import Any, Dict

from pymavlink import mavutil

from GDCOpticalSensors.config.optical_flow import OpticalFlowSyncConfigManager
from GDCOpticalSensors.core.base.mavlink import ThreadingMavLinkEntry
from GDCOpticalSensors.core.base.message import Message
from GDCOpticalSensors.platforms.mav.pymavlink import PyMavLinkEntry
from GDCOpticalSensors.platforms.types.data import CommandType


class MavLinkFlightController(PyMavLinkEntry, ThreadingMavLinkEntry):
    """MavLink flight controller."""

    def __init__(
        self,
        *args,
        **kwargs,
    ):
        """Initialize MavLinkFlightController.
        Args:
            *args: Additional arguments
            **kwargs: Additional keyword arguments
        """
        super().__init__(*args, **kwargs, heartbeat_wait=True)
        self._fc_online_last_time_s: float = None
        self._fc_online: bool = True
        self._heartbeat_timeout_s: float = 5.0
        self._previous_armed: bool = False
        self._armed: bool = False

    def open(self):
        """Open the connection to the flight controller."""
        super().open()

        # Base callbacks
        self.add_callback(
            "heartbeat",
            1,
            self._send_heartbeat_callback,
        )
        self.add_mav_reader_callback(
            mavutil.mavlink.MAVLINK_MSG_ID_HEARTBEAT,
            10,
            self._handler_heartbeat_callback,
        )
        self.add_callback(
            "mailbox",
            200,
            self._mailbox_callback,
        )
        self.add_callback(
            "check_fc_online",
            1,
            self._check_fc_online,
        )
        self.add_callback(
            "optical_flow_control",
            2,
            self._optical_flow_control_callback,
        )

    @classmethod
    def get_config(cls) -> Dict[str, Any]:
        """Get configuration for flight controller."""
        return OpticalFlowSyncConfigManager.load().fc

    def _send_heartbeat_callback(self):
        """Send heartbeat to flight controller."""
        self._conn.mav.heartbeat_send(
            mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
            mavutil.mavlink.MAV_AUTOPILOT_INVALID,
            0,
            0,
            mavutil.mavlink.MAV_STATE_ACTIVE,
        )

    def _check_fc_online(self):
        """Check if flight controller is online."""
        is_online = self._fc_online_last_time_s is not None
        if is_online:
            dt = time.time() - self._fc_online_last_time_s
            is_online = dt < self._heartbeat_timeout_s

        if is_online != self._fc_online:
            self._fc_online = is_online
            status = "online" if is_online else "offline"
            self.logger.warning("Flight controller is {0}".format(status))

    def _optical_flow_control_callback(self):
        """Control optical flow."""
        if self._previous_armed != self._armed:
            self._previous_armed = self._armed
            if self._armed:
                cmd_type = CommandType.RESUME
            else:
                cmd_type = CommandType.SUSPEND
            self._mailbox.put_output(
                Message(type="command", data=cmd_type),
            )

    def _handler_heartbeat_callback(self, msg):
        """Handler heartbeat message from flight controller."""
        valid_id = mavutil.mavlink.MAVLINK_MSG_ID_HEARTBEAT
        if hasattr(msg, "id") and msg.id == valid_id:
            self._fc_online_last_time_s = time.time()

            # Check is vehicle is armed or disarmed
            if hasattr(msg, "base_mode"):
                if msg.base_mode == 209:
                    armed = True
                elif msg.base_mode == 81:
                    armed = False
                else:
                    return

                if armed != self._armed:
                    self._armed = armed
                    status = "ARMED" if armed else "DISARMED"
                    self.logger.info(f"Vehicle status changed: {status}")
            return

    def _mailbox_callback(self):
        """Handle mailbox message from flight controller."""
        msg = self._mailbox.get_input_wait()
        if msg is None:
            return
        msg_type = msg.get_type()
        # self.logger.info("input mailbox: {0}".format(msg_type))
        if msg_type == "rangefinder":
            self._conn.mav.send(msg.get_data())
        elif msg_type in ["optical_flow", "optical_flow_camera"]:
            msg_to_mavlink = self._conn.mav.optical_flow_encode(
                time_usec=int(msg.get_timestamp() * 1e3),
                sensor_id=0,
                flow_x=int(msg.get_data().flow_x * 100),
                flow_y=int(msg.get_data().flow_y * 100),
                flow_comp_m_x=0,
                flow_comp_m_y=0,
                ground_distance=0,
                quality=245,
            )
            self._conn.mav.send(msg_to_mavlink)
