"""Additional tests for abstract methods in VideoBase hierarchy."""

import pytest

from GDCOpticalSensors.core.base.video import (
    VideoBase,
    VideoInputBase,
    VideoOutputBase,
)


class ProbeVideoBase(VideoBase):
    def _open_impl(self):
        return super()._open_impl()

    def _close_impl(self):
        return super()._close_impl()

    def _get_shape_impl(self):
        return super()._get_shape_impl()

    def _is_opened_impl(self):
        return super()._is_opened_impl()


class ProbeVideoInput(VideoInputBase):
    def _open_impl(self):
        return None

    def _close_impl(self):
        return None

    def _get_shape_impl(self):
        return (1, 1, 3)

    def _is_opened_impl(self):
        return True

    def _get_frame_impl(self):
        return super()._get_frame_impl()


class ProbeVideoOutput(VideoOutputBase):
    def _open_impl(self):
        return None

    def _close_impl(self):
        return None

    def _get_shape_impl(self):
        return (1, 1, 3)

    def _is_opened_impl(self):
        return True

    def _put_frame_impl(self, frame):
        _ = frame
        return super()._put_frame_impl(frame)


class TestVideoBaseAbstractMethods:
    def test_video_base_abstract_methods_raise(self):
        v = ProbeVideoBase()
        with pytest.raises(NotImplementedError):
            v._open_impl()
        with pytest.raises(NotImplementedError):
            v._close_impl()
        with pytest.raises(NotImplementedError):
            v._get_shape_impl()
        with pytest.raises(NotImplementedError):
            v._is_opened_impl()

    def test_video_input_base_abstract_frame_method_raises(self):
        v = ProbeVideoInput()
        with pytest.raises(NotImplementedError):
            v._get_frame_impl()

    def test_video_output_base_abstract_put_method_raises(self):
        v = ProbeVideoOutput()
        with pytest.raises(NotImplementedError):
            v._put_frame_impl(frame=None)
