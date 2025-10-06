from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class Profile:
    """Profile of video."""

    width: int
    height: int
    fps: int


class VideoInterface(ABC):
    """Base interface for video backend operations."""

    @abstractmethod
    def open(self):
        """Open video backend."""
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def is_opened(self) -> bool:
        """Check if video backend is opened."""
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def close(self):
        """Close video backend."""
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def get_shape(self) -> Tuple[int, int, int]:
        """Get shape of video."""
        raise NotImplementedError("Not implemented")


class VideoInputInterface(VideoInterface):
    """Interface for video input operations."""

    @abstractmethod
    def get_frame(self) -> np.ndarray:
        """Get frame from video input."""
        raise NotImplementedError("Not implemented")


class VideoOutputInterface(VideoInterface):
    """Interface for video output operations."""

    @abstractmethod
    def put_frame(self, frame: np.ndarray):
        """Put frame to video output."""
        raise NotImplementedError("Not implemented")
