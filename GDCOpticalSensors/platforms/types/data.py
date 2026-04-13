import dataclasses
from enum import Enum
from typing import Optional

import numpy as np


class CommandType(Enum):
    SUSPEND = 1
    RESUME = 2


@dataclasses.dataclass
class CommandData:
    time_usec: int
    command: str


@dataclasses.dataclass
class OpticalFlowData:
    time_usec: int
    sensor_id: int
    flow_x: int
    flow_y: int
    flow_comp_m_x: int
    flow_comp_m_y: int
    ground_distance: float
    quality: int
    # Системное время (time.time_ns()) по окончании обработки кадра в launcher
    # (для CSV по этапам)
    processing_finished_time_ns: Optional[int] = None


@dataclasses.dataclass
class OpticalFlowStreamData:
    # timestamp в наносекундах (perf_counter_ns) для измерения лага/PTS
    timestamp_ns: int
    frame: np.ndarray
    roll_vector: float
    pitch_vector: float
    flow_points: np.ndarray
    flow_vectors_x: np.ndarray
    flow_vectors_y: np.ndarray
    divergence: float = 0.0
    dt_s: float = 0.0
    quality: int = 0
    mode: str = "unknown"
    armed: bool = False


@dataclasses.dataclass
class OpticalFlowMetricsData:
    time_usec: int
    roll_vector: float
    pitch_vector: float
    flow_points: np.ndarray
    flow_vectors_x: np.ndarray
    flow_vectors_y: np.ndarray
    dt_s: float = 0.0
    quality: int = 0
    mode: str = "unknown"
    tracked_features_count: int = 0
    consecutive_failures: int = 0
    divergence: float = 0.0  # Vertical flow estimate (expansion/contraction)
    model_type: str = "legacy_mean"
    model_a_x: float = 0.0
    model_a_y: float = 0.0
    model_s: float = 0.0
    model_omega: float = 0.0
    model_foe_x: Optional[float] = None
    model_foe_y: Optional[float] = None
    model_fit_rmse: float = 0.0
    model_fit_inlier_ratio: float = 0.0


@dataclasses.dataclass
class LedControlInputData:
    """Internal payload for LED controller integration."""

    time_usec: int
    q_illum: Optional[float] = None  # normalized illumination quality, 0..1
    brightness_norm: Optional[float] = None  # normalized Y-median brightness
    quality: Optional[int] = None  # quality byte, 0..255
    hagl_m: Optional[float] = None
    is_landing: Optional[bool] = None


@dataclasses.dataclass
class RangefinderData:
    time_usec: int
    sensor_id: int
    distance_cm: int
    min_distance_cm: int
    max_distance_cm: int
    orientation: int
    covariance: int
    sensor_type: int = 0
    quality: Optional[int] = None
    source: Optional[str] = None


@dataclasses.dataclass
class IMUData:
    time_usec: int
    sensor_id: int
    accel_x: float
    accel_y: float
    accel_z: float
    gyro_x: float
    gyro_y: float
    gyro_z: float
    mag_x: float
    mag_y: float
    mag_z: float
    temperature: float


@dataclasses.dataclass
class GPSData:
    time_usec: int
    sensor_id: int
    lat: float
    lon: float
    alt: float
    satellites_visible: int
    fix_type: int
    eph: float


@dataclasses.dataclass
class PressureData:
    time_usec: int
    sensor_id: int
    press_abs: float
    press_diff: float
    temperature: float
