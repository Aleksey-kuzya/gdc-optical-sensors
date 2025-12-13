"""
GDCOpticalSensors.config.optical_flow

This module contains the configuration for the OpticalFlow.
"""

from typing import Tuple, Type

from pydantic import BaseModel, Field

from GDCOpticalSensors.config.manager import (
    AsyncConfigManager,
    SyncConfigManager,
)


class VideoInputConfig(BaseModel):
    """Video configuration."""

    device: str = "/dev/video0"
    width: int = 640
    height: int = 480
    src_fps: int = 180
    dst_fps: int = 120


class VideoRecordingConfig(BaseModel):
    """Video recording configuration."""

    enabled: bool = False
    output_directory: str = "/media/gdc-optical-sensors/data"
    max_storage_size_mb: int = 8096  # Maximum storage size in MB
    color_format: str = "NV12"


class VideoStreamConfig(BaseModel):
    """Video output configuration."""

    enabled: bool = Field(
        default=False,
        description="Включить процесс видеострима (Sib5xVideoStream) и публикацию потока наружу.",
    )
    mode: str = Field(
        default="rtsp",
        description="Куда выводить видеопоток: 'shm' (shmsink) или 'rtsp' (publish в mediamtx через rtspclientsink)",
    )
    socket_path: str = "/tmp/gst_shm_stream"
    dst_fps: int = 60
    max_lag_s: float = Field(
        default=0.5,
        description="Максимально допустимый лаг кадра (сек) относительно текущего времени; при превышении будет лог и сброс накопившейся очереди.",
    )

    # RTSP publish (mode='rtsp')
    rtsp_url: str = "rtsp://192.168.144.14:8554/optical"
    rtsp_protocols: str = "udp"
    h264_bitrate: int = 250_000  # bits/s
    h264_gop: int = 60


class OpticalFlowKernelConfig(BaseModel):
    """Optical flow kernel configuration."""

    video_output_enable: bool = True

    video_input: VideoInputConfig = Field(default_factory=VideoInputConfig)
    video_output: VideoStreamConfig = Field(default_factory=VideoStreamConfig)
    video_recording: VideoRecordingConfig = Field(
        default_factory=VideoRecordingConfig
    )


class MavLinkFCConfig(BaseModel):
    """MavLink configuration."""

    name: str = "zhuk"
    url: str = "udpin:0.0.0.0:14551"


class MavLinkOFConfig(BaseModel):
    """MavLink configuration."""

    name: str = "of"
    # temporary disable and set random path to serial
    device: Tuple[str, int] = ("/dev/ttyS9", 115200)


class RangefinderSelectorConfig(BaseModel):
    """Алгоритм выбора дальномера."""

    prefer_sensor_ids: list[int] = Field(default_factory=lambda: [10, 0])
    max_age_ms: int = 500
    min_quality: int = 0


class MavLidarGpioConfig(BaseModel):
    """Настройки GPIO для управления MAVLink лидаром."""

    enabled: bool = True
    gpio_chip: str = "/dev/gpiochip4"
    gpio_line: int = 11
    active_high: bool = True  # True = HIGH включает лидар


class Lidar2000Config(BaseModel):
    """Настройки UART лидарного дальномера Lidar2000."""

    enabled: bool = True
    device: str = "/dev/ttyS7"
    baudrate: int = 115200
    timeout: float = 0.5
    validate_checksum: bool = True

    sensor_id: int = 10
    sensor_type: int = 0  # MAV_DISTANCE_SENSOR_UNKNOWN
    min_distance_cm: int = 20
    max_distance_cm: int = 200000
    orientation: int = 25  # MAV_SENSOR_ROTATION_PITCH_270 (смотрит вниз)
    covariance: int = 0
    signal_quality: int = 255
    publish_rate_hz: float = 20.0


class RangefinderSwitchConfig(BaseModel):
    """Настройки автоматического переключения между лидарами."""

    enabled: bool = False
    switch_to_uart_threshold_cm: int = 500  # > 5м -> UART лидар
    switch_to_mav_threshold_cm: int = 500   # < 5м -> MAVLink лидар
    hysteresis_cm: int = 50  # Гистерезис для предотвращения частых переключений
    mav_timeout_ms: int = 1000  # Если MAV лидар не шлёт данные дольше - используем UART


class RangefinderFusionConfig(BaseModel):
    """
    Настройки слияния (fusion) двух дальномеров по высоте.

    Идея:
    - ниже blend_start_cm используем short-range (обычно OF/MAV);
    - в диапазоне [blend_start_cm; blend_end_cm] плавно переходим на long-range (Lidar2000);
    - выше short_range_off_cm short-range полностью игнорируется.
    """

    enabled: bool = True
    blend_start_cm: int = 500
    blend_end_cm: int = 750
    short_range_off_cm: int = 850

    # Таймауты "свежести" по источникам. Если =0, берём selector.max_age_ms.
    # Важно: long-range обычно низкочастотный, поэтому по умолчанию даём ему больший TTL.
    short_max_age_ms: int = 0
    long_max_age_ms: int = 5000

    # В зоне смешивания, если один из источников протух — не смешиваем, берём доступный.
    require_both_for_blend: bool = True

    # Отладочный вывод одной строкой фиксированной длины (обновляется через '\r')
    debug_line_enabled: bool = False
    debug_line_period_ms: int = 200
    debug_line_width: int = 160


class RangefinderConfig(BaseModel):
    """Общий конфиг дальномеров."""

    selector: RangefinderSelectorConfig = Field(
        default_factory=RangefinderSelectorConfig
    )
    lidar2000: Lidar2000Config = Field(default_factory=Lidar2000Config)
    mav_gpio: MavLidarGpioConfig = Field(default_factory=MavLidarGpioConfig)
    switcher: RangefinderSwitchConfig = Field(default_factory=RangefinderSwitchConfig)
    fusion: RangefinderFusionConfig = Field(default_factory=RangefinderFusionConfig)


class Config(BaseModel):
    """Optical flow configuration."""

    kernel: OpticalFlowKernelConfig = Field(
        default_factory=OpticalFlowKernelConfig,
    )
    fc: MavLinkFCConfig = Field(default_factory=MavLinkFCConfig)
    of: MavLinkOFConfig = Field(default_factory=MavLinkOFConfig)
    rangefinder: RangefinderConfig = Field(default_factory=RangefinderConfig)


class OpticalFlowConfigManager(AsyncConfigManager):
    """Optical flow configuration manager (async)."""

    @classmethod
    def get_config_type(cls) -> Type[BaseModel]:
        """Get config type."""
        return Config


class OpticalFlowSyncConfigManager(SyncConfigManager):
    """Optical flow configuration manager (sync)."""

    @classmethod
    def get_config_type(cls) -> Type[BaseModel]:
        """Get config type."""
        return Config
