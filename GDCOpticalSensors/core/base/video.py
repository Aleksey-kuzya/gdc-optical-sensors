from abc import abstractmethod
from typing import Tuple

import numpy as np

from GDCOpticalSensors.core.interface.video import (
    VideoInputInterface,
    VideoInterface,
    VideoOutputInterface,
)
from GDCOpticalSensors.core.logger import get_logger


class VideoBase(VideoInterface):
    """Base class for video backend with common opening/closing logic."""

    def __init__(self, name: str = "VideoBase"):
        """Initialize VideoBase.

        Args:
            name: Name for logger
        """
        self.logger = get_logger(name)
        self._opened: bool = False
        self._shape: Tuple[int, int, int] = None

    def is_opened(self) -> bool:
        """Check if video is opened."""
        self._opened = self._is_opened_impl()
        return self._opened

    def open(self):
        """Open video."""
        if self.is_opened():
            return

        self._open_impl()
        self._opened = True
        self.logger.info("Video opened")

    def close(self):
        """Close video."""
        if self.is_opened():
            self._close_impl()
            self._opened = False
            self.logger.info("Video closed")

    def get_shape(self) -> Tuple[int, int, int]:
        """Get shape of video."""
        if not self.is_opened():
            raise RuntimeError("Video is not opened")

        if self._shape is None:
            self._shape = self._get_shape_impl()
        return self._shape

    @abstractmethod
    def _open_impl(self):
        """Open video backend implementation."""
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def _close_impl(self):
        """Close video backend implementation."""
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def _get_shape_impl(self) -> Tuple[int, int, int]:
        """Get shape of video implementation."""
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def _is_opened_impl(self) -> bool:
        """Check if video is opened implementation."""
        raise NotImplementedError("Not implemented")


class VideoInputBase(VideoBase, VideoInputInterface):
    """Base class for video input with common frame reading logic."""

    def __init__(self, name: str = "VideoInput"):
        """Initialize VideoInputBase.

        Args:
            name: Name for logger
        """
        super().__init__(name)

    def get_frame(self) -> np.ndarray:
        """Get frame of video."""
        if not self.is_opened():
            raise RuntimeError("Video is not opened")

        return self._get_frame_impl()

    @abstractmethod
    def _get_frame_impl(self) -> np.ndarray:
        """Get frame of video implementation."""
        raise NotImplementedError("Not implemented")


class VideoOutputBase(VideoBase, VideoOutputInterface):
    """Base class for video output with common frame writing logic."""

    def __init__(self, name: str = "VideoOutput"):
        """Initialize VideoOutputBase.

        Args:
            name: Name for logger
        """
        super().__init__(name)

    def put_frame(self, frame: np.ndarray):
        """Put frame to video."""
        if not self.is_opened():
            raise RuntimeError("Video is not opened")

        self._put_frame_impl(frame)

    @abstractmethod
    def _put_frame_impl(self, frame: np.ndarray):
        """Put frame to video implementation."""
        raise NotImplementedError("Not implemented")
