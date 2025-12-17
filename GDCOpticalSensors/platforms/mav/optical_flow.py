"""
MavLinkOpticalFlow - MAVLink implementation for optical flow sensor.
"""

from typing import Any, Dict

from pymavlink import mavutil

from GDCOpticalSensors.config.optical_flow import OpticalFlowSyncConfigManager
from GDCOpticalSensors.core.base.mavlink import (
    MavLinkEntry,
    ThreadingMavLinkEntry,
)
from GDCOpticalSensors.core.base.message import Message
from GDCOpticalSensors.platforms.mav.pymavlink import PyMavLinkEntry
from GDCOpticalSensors.platforms.types.data import (
    OpticalFlowData,
    RangefinderData,
)


try:
    import gpiod

    HAS_GPIOD = True
    # Определяем версию gpiod API
    GPIOD_V2 = hasattr(gpiod, "LineSettings")
except ImportError:
    HAS_GPIOD = False
    GPIOD_V2 = False


class MavLinkOpticalFlow(PyMavLinkEntry, ThreadingMavLinkEntry):
    """MavLinkOpticalFlow - MAVLink implementation for optical flow sensor."""

    def __init__(self, *args, **kwargs):
        """Initialize MavLinkOpticalFlow.

        Args:
            *args: Additional arguments
            **kwargs: Additional keyword arguments
        """
        # Remove 'enabled' from kwargs - it's used by launcher, not by
        # MavLinkEntry
        kwargs.pop("enabled", None)
        super().__init__(*args, **kwargs, heartbeat_wait=False)
        self._gpio_chip = None
        self._gpio_line = None
        self._gpio_enabled = False

    def open(self):
        super().open()

        # GPIO one-shot enable for short-range lidar (OF rangefinder)
        cfg_gpio = OpticalFlowSyncConfigManager.load().rangefinder.mav_gpio
        if cfg_gpio.enabled:
            if not HAS_GPIOD:
                self.logger.warning(
                    "gpiod не установлен, GPIO управление недоступно"
                )
            else:
                try:
                    if GPIOD_V2:
                        # gpiod v2.x API
                        from gpiod.line import Direction, Value

                        chip = gpiod.Chip(cfg_gpio.gpio_chip)
                        line_settings = gpiod.LineSettings(
                            direction=Direction.OUTPUT,
                            output_value=(
                                Value.ACTIVE
                                if cfg_gpio.active_high
                                else Value.INACTIVE
                            ),
                        )
                        line_config = {cfg_gpio.gpio_line: line_settings}
                        self._gpio_line = chip.request_lines(
                            consumer="of_rangefinder",
                            config=line_config,
                        )
                        self._gpio_chip = chip
                        self._gpio_enabled = True
                    else:
                        # gpiod v1.x API
                        self._gpio_chip = gpiod.Chip(cfg_gpio.gpio_chip)
                        self._gpio_line = self._gpio_chip.get_line(
                            cfg_gpio.gpio_line
                        )
                        self._gpio_line.request(
                            consumer="of_rangefinder",
                            type=gpiod.LINE_REQ_DIR_OUT,
                        )
                        # one-shot enable
                        value = 1 if cfg_gpio.active_high else 0
                        self._gpio_line.set_value(value)
                        self._gpio_enabled = True

                    self.logger.info(
                        "OF lidar power GPIO enabled: %s line %d (API v%s)",
                        cfg_gpio.gpio_chip,
                        cfg_gpio.gpio_line,
                        "2.x" if GPIOD_V2 else "1.x",
                    )
                except Exception as e:  # noqa: BLE001
                    self.logger.error("Ошибка открытия/установки GPIO: %s", e)

        # Mavlink reader callbacks
        self.add_mav_reader_callback(
            ("OPTICAL_FLOW", mavutil.mavlink.MAVLINK_MSG_ID_OPTICAL_FLOW),
            80,
            self._optical_flow_read_callback,
        )
        self.add_mav_reader_callback(
            # Sensor use zero id instead of
            # mavutil.mavlink.MAVLINK_MSG_ID_DISTANCE_SENSOR,
            ("DISTANCE_SENSOR", 0),
            80,
            self._rangefinder_read_callback,
        )

    def close(self):
        # Не выключаем GPIO (по требованию), только освобождаем ресурс при
        # остановке процесса.
        try:
            if self._gpio_line is not None:
                try:
                    self._gpio_line.release()
                except Exception:
                    pass
            if self._gpio_chip is not None and GPIOD_V2:
                try:
                    self._gpio_chip.close()
                except Exception:
                    pass
        finally:
            super().close()

    @classmethod
    def get_config(cls) -> Dict[str, Any]:
        """Get configuration for optical flow sensor."""
        return OpticalFlowSyncConfigManager.load().of

    @MavLinkEntry.callback()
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

    @MavLinkEntry.callback()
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
