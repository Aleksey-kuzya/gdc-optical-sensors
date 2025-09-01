from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np


@dataclass
class Profile:
    """Profile of video."""

    width: int
    height: int
    fps: int


class VideoInterface(ABC):
    """Video interface."""

    @abstractmethod
    def open(self):
        """Open video."""
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def is_opened(self) -> bool:
        """Check if video is opened."""
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def close(self):
        """Close video."""
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def get_frame(self) -> np.ndarray:
        """Get frame."""
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def get_shape(self) -> Tuple[int, int]:
        """Get shape of video."""
        raise NotImplementedError("Not implemented")
