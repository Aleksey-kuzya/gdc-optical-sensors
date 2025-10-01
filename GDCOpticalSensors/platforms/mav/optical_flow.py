from pymavlink import mavutil

from GDCOpticalSensors.config.optical_flow import OpticalFlowSyncConfigManager
from GDCOpticalSensors.core.base.mavlink import MavLinkEntry
from GDCOpticalSensors.core.base.message import Message
from GDCOpticalSensors.platforms.types.data import OpticalFlowData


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
            # Sensor use zero id instead of
            # mavutil.mavlink.MAVLINK_MSG_ID_DISTANCE_SENSOR,
            0,
            80,
            self._rangefinder_read_callback,
        )

    @classmethod
    def get_config(cls):
        return OpticalFlowSyncConfigManager.load().of

    def _optical_flow_read_callback(
        self,
        message: mavutil.mavlink.MAVLink_message,
    ):
        data = OpticalFlowData(
            time_usec=message.time_usec,
            sensor_id=message.sensor_id,
            flow_x=message.flow_x / 100,
            flow_y=message.flow_y / 100,
            flow_comp_m_x=message.flow_comp_m_x,
            flow_comp_m_y=message.flow_comp_m_y,
            ground_distance=message.ground_distance,
            quality=message.quality,
        )
        self._mailbox.put_output(Message(type="optical_flow", data=data))

    def _rangefinder_read_callback(
        self,
        message: mavutil.mavlink.MAVLink_message,
    ):
        if message.msgname == "DISTANCE_SENSOR":
            self._mailbox.put_output(Message("rangefinder", message))
