from typing import Dict, Tuple

from pymavlink import mavutil

from GDCOpticalSensors.config.optical_flow import OpticalFlowSyncConfigManager
from GDCOpticalSensors.core.base.mavlink import MavLinkEntry


class MavLinkFlightController(MavLinkEntry):
    """MavLink flight controller."""

    def __init__(
        self,
        tx_queue_size: int = 4,
        rx_queue_size: int = 4,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs, heartbeat_wait=True)

        self._gyro: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._optical_flow: Tuple[float, float] = (0.0, 0.0)

        self._prev_time_s: Dict[str, float] = []

        self._perf_period_s = 2

    def open(self):
        """Open the connection to the flight controller."""
        super().open()

        # Base callbacks
        self.add_callback(
            "heartbeat",
            1,
            self._send_heartbeat_callback,
        )
        self.add_callback(
            "mailbox",
            200,
            self._mailbox_callback,
        )

    @classmethod
    def get_config(cls):
        return OpticalFlowSyncConfigManager.load().fc

    def _send_heartbeat_callback(self):
        self._conn.mav.heartbeat_send(
            mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
            mavutil.mavlink.MAV_AUTOPILOT_INVALID,
            0,
            0,
            mavutil.mavlink.MAV_STATE_ACTIVE,
        )

    def _mailbox_callback(self):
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
