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
    src_fps: int = 90
    dst_fps: int = 60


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
        description=(
            "Включить процесс видеострима (Sib5xVideoStream) "
            "и публикацию потока в mediamtx."
        ),
    )
    mode: str = Field(
        default="rtsp",
        description=(
            "Куда выводить видеопоток: 'shm' (shmsink) или 'rtsp' (publish в "
            "mediamtx через rtspclientsink)"
        ),
    )
    socket_path: str = "/tmp/gst_shm_stream"
    dst_fps: int = 60
    max_lag_s: float = Field(
        default=0.5,
        description=(
            "Максимально допустимый лаг кадра (сек) относительно текущего "
            "времени; при превышении будет лог и сброс накопившейся очереди."
        ),
    )

    # RTSP publish (mode='rtsp')
    rtsp_url: str = "rtsp://127.0.0.1:8554/optical"
    rtsp_protocols: str = "udp"
    h264_bitrate: int = 250_000  # bits/s
    h264_gop: int = 60


class IlluminationQualityConfig(BaseModel):
    """Параметры оценки освещённости (illum_quality) по NV12 Y-плоскости."""

    roi_frac: float = Field(
        default=0.7,
        ge=0.1,
        le=1.0,
        description="Доля центра кадра (0..1) для анализа освещённости.",
    )
    subsample: int = Field(
        default=2,
        ge=1,
        le=16,
        description=(
            "Субдискретизация по пикселям (1=без, 2=каждый 2-й и т.д.)."
        ),
    )

    # Пороги клиппинга в видеодиапазоне (часто после декодера: 16..235)
    t_dark: int = Field(
        default=20,
        ge=0,
        le=255,
        description=(
            "Порог тёмных пикселей (Y<=t_dark считается тенью/клиппингом)."
        ),
    )
    t_bright: int = Field(
        default=231,
        ge=0,
        le=255,
        description=(
            "Порог ярких пикселей (Y>=t_bright считается светом/клиппингом)."
        ),
    )

    # Целевой уровень яркости (медиана) и допуск
    mid_target: int = Field(
        default=126,
        ge=0,
        le=255,
        description=(
            "Целевая медиана яркости (P50) для нормальной освещённости."
        ),
    )
    mid_tol: int = Field(
        default=90,
        ge=1,
        le=255,
        description=(
            "Допуск отклонения медианы от mid_target (чем больше, тем мягче)."
        ),
    )

    # Допустимые доли клиппинга
    dark_tol: float = Field(
        default=0.20,
        ge=0.0,
        le=1.0,
        description=(
            "Максимально допустимая доля тёмных пикселей "
            "(иначе quality падает)."
        ),
    )
    bright_tol: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description=(
            "Максимально допустимая доля ярких пикселей "
            "(иначе quality падает)."
        ),
    )


class QualityConfig(BaseModel):
    """Настройки качества (поле quality), публикуемого в FC."""

    enabled: bool = Field(
        default=False,
        description="Включить динамический расчёт quality по освещённости.",
    )
    static_value: int = Field(
        default=245,
        ge=0,
        le=255,
        description=(
            "Константный quality, если enabled=false (и для режима suspend)."
        ),
    )

    ema_alpha: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Коэффициент EMA для сглаживания illum_quality.",
    )
    ema_initial: float = Field(
        default=245.0,
        description=(
            "Начальное значение EMA для illum_quality при старте процесса."
        ),
    )

    illumination: IlluminationQualityConfig = Field(
        default_factory=IlluminationQualityConfig
    )


class OpticalFlowKernelConfig(BaseModel):
    """Optical flow kernel configuration."""

    video_output_enable: bool = False
    debugger_enable: bool = False

    video_input: VideoInputConfig = Field(default_factory=VideoInputConfig)
    video_output: VideoStreamConfig = Field(default_factory=VideoStreamConfig)
    video_recording: VideoRecordingConfig = Field(
        default_factory=VideoRecordingConfig
    )
    quality: QualityConfig = Field(default_factory=QualityConfig)


class MavLinkFCConfig(BaseModel):
    """MavLink configuration."""

    name: str = "zhuk"
    url: str = "udpin:127.0.0.1:14551"

    # Параметры переподключения
    reconnect_enabled: bool = Field(
        default=True,
        description=(
            "Включить автоматическое переподключение при потере соединения."
        ),
    )
    reconnect_timeout_s: float = Field(
        default=3.0,
        ge=1.0,
        description=(
            "Время в секундах без heartbeat, после которого происходит "
            "переподключение."
        ),
    )
    reconnect_delay_s: float = Field(
        default=2.0,
        ge=0.5,
        description="Задержка между попытками переподключения.",
    )


class MavLinkOFConfig(BaseModel):
    """
    Настройки MAVLink OF (внешний UART-датчик optical flow / rangefinder).
    """

    enabled: bool = Field(
        default=True,
        description=(
            "Включить процесс of-upixel-process (чтение OPTICAL_FLOW / "
            "DISTANCE_SENSOR по UART). При false процесс не стартует."
        ),
    )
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
    switch_to_mav_threshold_cm: int = 500  # < 5м -> MAVLink лидар
    hysteresis_cm: int = (
        50  # Гистерезис для предотвращения частых переключений
    )
    mav_timeout_ms: int = (
        1000  # Если MAV лидар не шлёт данные дольше - используем UART
    )


class RangefinderFusionConfig(BaseModel):
    """
    Настройки слияния (fusion) двух дальномеров по высоте.

    Идея:
    - ниже blend_start_cm используем short-range (обычно OF/MAV);
    - в диапазоне [blend_start_cm; blend_end_cm] плавно переходим на long-range
      (Lidar2000);
    - выше short_range_off_cm short-range полностью игнорируется.
    """

    enabled: bool = True
    blend_start_cm: int = 500
    blend_end_cm: int = 750
    short_range_off_cm: int = 850

    # Таймауты "свежести" по источникам. Если =0, берём selector.max_age_ms.
    # Важно: long-range обычно низкочастотный, поэтому по умолчанию даём ему
    # больший TTL.
    short_max_age_ms: int = 0
    long_max_age_ms: int = 5000

    # В зоне смешивания, если один из источников протух — не смешиваем, берём
    # доступный.
    require_both_for_blend: bool = True

    # Минимальная дистанция для long-range (см), ниже которой показания
    # игнорируются как недостоверные (шум, отражения).
    long_min_valid_cm: int = 300

    # Отладочный вывод одной строкой фиксированной длины (обновляется через
    # '\r')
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
    switcher: RangefinderSwitchConfig = Field(
        default_factory=RangefinderSwitchConfig
    )
    fusion: RangefinderFusionConfig = Field(
        default_factory=RangefinderFusionConfig
    )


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
