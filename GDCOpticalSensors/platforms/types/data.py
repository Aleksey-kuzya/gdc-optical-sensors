import dataclasses
from enum import Enum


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
    distance: float
    quality: int
