from abc import abstractmethod
from typing import Any, Tuple

from GDCOpticalSensors.core.interface.video import VideoInterface
from GDCOpticalSensors.core.logger import get_logger


class VideoBase(VideoInterface):
    def __init__(self):
        """Initialize VideoBase."""
        self.logger = get_logger("VideoBase")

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

    def close(self):
        """Close video."""
        if self.is_opened():
            self._close_impl()
            self._opened = False

    def get_frame(self) -> Any:
        """Get frame of video."""
        if not self.is_opened():
            raise RuntimeError("Video is not opened")

        return self._get_frame_impl()

    def get_shape(self) -> Tuple[int, int, int]:
        """Get shape of video."""
        if not self.is_opened():
            raise RuntimeError("Video is not opened")

        if self._shape is None:
            self._shape = self._get_shape_impl()
        return self._shape

    @abstractmethod
    def _open_impl(self):
        """Open video."""
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def _close_impl(self):
        """Close video."""
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def _get_frame_impl(self) -> Any:
        """Get frame of video."""
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def _get_shape_impl(self) -> Tuple[int, int, int]:
        """Get shape of video."""
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def _is_opened_impl(self):
        """Check if video is opened."""
        raise NotImplementedError("Not implemented")
