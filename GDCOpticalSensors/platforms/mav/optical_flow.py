"""
MavLinkOpticalFlow - MAVLink implementation for optical flow sensor.
"""

from typing import Any, Dict
from pymavlink import mavutil

from GDCOpticalSensors.config.optical_flow import OpticalFlowSyncConfigManager
from GDCOpticalSensors.core.base.mavlink import ThreadingMavLinkEntry
from GDCOpticalSensors.core.base.message import Message
from GDCOpticalSensors.platforms.mav.pymavlink import PyMavLinkEntry
from GDCOpticalSensors.platforms.types.data import (
    OpticalFlowData,
    RangefinderData,
)


class MavLinkOpticalFlow(PyMavLinkEntry, ThreadingMavLinkEntry):
    """MavLinkOpticalFlow - MAVLink implementation for optical flow sensor."""

    def __init__(self, *args, **kwargs):
        """Initialize MavLinkOpticalFlow.

        Args:
            *args: Additional arguments
            **kwargs: Additional keyword arguments
        """
        super().__init__(*args, **kwargs, heartbeat_wait=False)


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
    def get_config(cls) -> Dict[str, Any]:
        """Get configuration for optical flow sensor."""
        return OpticalFlowSyncConfigManager.load().of

    def _optical_flow_read_callback(
        self,
        message: mavutil.mavlink.MAVLink_message,
    ):
        """Callback for optical flow message.
        Args:
            message: Message from optical flow sensor
        """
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
        """Callback for rangefinder message.
        Args:
            message: Message from rangefinder sensor
        """
        if message.msgname != "DISTANCE_SENSOR":
            return

        sensor_id = getattr(message, "id", getattr(message, "sensor_id", 0))
        time_usec = getattr(message, "time_usec", None)
        if time_usec is None and hasattr(message, "time_boot_ms"):
            time_usec = int(message.time_boot_ms * 1000)
        if time_usec is None:
            time_usec = 0

        data = RangefinderData(
            time_usec=int(time_usec),
            sensor_id=int(sensor_id),
            distance_cm=int(getattr(message, "current_distance", 0)),
            min_distance_cm=int(getattr(message, "min_distance", 0)),
            max_distance_cm=int(getattr(message, "max_distance", 0)),
            orientation=int(getattr(message, "orientation", 0)),
            covariance=int(getattr(message, "covariance", 0)),
            sensor_type=int(getattr(message, "type", 0)),
            quality=getattr(message, "signal_quality", None),
            source="mav_of",
        )
        # Сохраняем оригинальное MAVLink сообщение для прямой отправки
        # Передаём кортеж (RangefinderData, оригинальное_MAVLink_сообщение)
        self._mailbox.put_output(Message("rangefinder", (data, message)))
