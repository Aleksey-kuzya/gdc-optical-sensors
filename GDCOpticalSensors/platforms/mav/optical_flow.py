from pymavlink import mavutil
from GDCOpticalSensors.core.base.mavlink import MavLinkEntry


class MavLinkOpticalFlow(MavLinkEntry):
    def __init__(self, tx_queue_size: int = 4, *args, **kwargs):
        super().__init__(*args, **kwargs, heartbeat_wait=False)
    
        self._flow_x: float = 0.0
        self._flow_y: float = 0.0
        self._quality: int = 0
        self._ground_distance: float = 0.0
        self._flow_comp_m_x: float = 0.0
        self._flow_comp_m_y: float = 0.0

    def open(self):
        super().open()
        
        # Mavlink reader callbacks
        self.add_mav_reader_callback(
            mavutil.mavlink.MAVLINK_MSG_ID_OPTICAL_FLOW,
            80,
            self._optical_flow_read_callback,
        )
        self.add_mav_reader_callback(
            0, # Sensor use zero id instead of mavutil.mavlink.MAVLINK_MSG_ID_DISTANCE_SENSOR,
            80,
            self._rangefinder_read_callback,
        )

    def _optical_flow_read_callback(
        self,
        message: mavutil.mavlink.MAVLink_message,
    ):
        self._mailbox.put_output(message, "optical_flow")

    def _rangefinder_read_callback(
        self,
        message: mavutil.mavlink.MAVLink_message,
    ):
        if message.msgname == "DISTANCE_SENSOR":
            self._mailbox.put_output(message, "rangefinder")
