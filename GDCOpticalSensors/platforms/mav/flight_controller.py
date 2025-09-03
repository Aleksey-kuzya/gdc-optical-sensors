import time
from typing import Tuple

from pymavlink import mavutil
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
   
    def _send_heartbeat_callback(self):
        self._conn.mav.heartbeat_send(
            mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
            mavutil.mavlink.MAV_AUTOPILOT_INVALID,
            0,
            0,
            mavutil.mavlink.MAV_STATE_ACTIVE,
        )

    def _mailbox_callback(self):
        data, type = self._mailbox.get_input_wait()
        if data is None or type is None:
            return
        if type == "rangefinder":
            self._conn.mav.send(data)
        elif type == "optical_flow":
            self._conn.mav.send(data)
