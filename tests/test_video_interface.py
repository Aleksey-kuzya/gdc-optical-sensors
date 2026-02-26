"""Tests for abstract video interfaces."""

import pytest

from GDCOpticalSensors.core.interface.video import (
    VideoInputInterface,
    VideoInterface,
    VideoOutputInterface,
)


class ProbeVideoBase(VideoInterface):
    def open(self):
        return super().open()

    def is_opened(self) -> bool:
        return super().is_opened()

    def close(self):
        return super().close()

    def get_shape(self):
        return super().get_shape()


class ProbeVideoInput(VideoInputInterface):
    def open(self):
        return super().open()

    def is_opened(self) -> bool:
        return super().is_opened()

    def close(self):
        return super().close()

    def get_shape(self):
        return super().get_shape()

    def get_frame(self):
        return super().get_frame()


class ProbeVideoOutput(VideoOutputInterface):
    def open(self):
        return super().open()

    def is_opened(self) -> bool:
        return super().is_opened()

    def close(self):
        return super().close()

    def get_shape(self):
        return super().get_shape()

    def put_frame(self, frame):
        _ = frame
        return super().put_frame(frame)


class TestVideoInterfaceAbstract:
    def test_video_interface_methods_raise_not_implemented(self):
        probe = ProbeVideoBase()
        with pytest.raises(NotImplementedError):
            probe.open()
        with pytest.raises(NotImplementedError):
            probe.is_opened()
        with pytest.raises(NotImplementedError):
            probe.close()
        with pytest.raises(NotImplementedError):
            probe.get_shape()

    def test_video_input_interface_get_frame_raises_not_implemented(self):
        probe = ProbeVideoInput()
        with pytest.raises(NotImplementedError):
            probe.get_frame()

    def test_video_output_interface_put_frame_raises_not_implemented(self):
        probe = ProbeVideoOutput()
        with pytest.raises(NotImplementedError):
            probe.put_frame(frame=None)
