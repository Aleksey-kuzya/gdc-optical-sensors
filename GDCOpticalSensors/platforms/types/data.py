import dataclasses
from enum import Enum
from typing import Optional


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
