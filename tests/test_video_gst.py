"""Tests for GStreamer video adapters with mocked backends."""

import ctypes as C
import importlib
import sys
import types
from unittest.mock import Mock, patch

import numpy as np
import pytest


cv2_mod = sys.modules.get("cv2")
if cv2_mod is None:
    cv2_mod = types.SimpleNamespace()
    sys.modules["cv2"] = cv2_mod

if not hasattr(cv2_mod, "CAP_GSTREAMER"):
    cv2_mod.CAP_GSTREAMER = 1800
if not hasattr(cv2_mod, "VideoCapture"):
    cv2_mod.VideoCapture = Mock()
if not hasattr(cv2_mod, "VideoWriter"):
    cv2_mod.VideoWriter = Mock()

gst_module = importlib.import_module("GDCOpticalSensors.platforms.video.gst")
CvGstVideoInputV4l2 = gst_module.CvGstVideoInputV4l2
CvGstVideoOutputRtsp = gst_module.CvGstVideoOutputRtsp
CvGstVideoOutputShmem = gst_module.CvGstVideoOutputShmem
GstVideoOutputRecorder = gst_module.GstVideoOutputRecorder
_find_libgstwrapper = gst_module._find_libgstwrapper
create_video_recorder = gst_module.create_video_recorder


class TestFindLibWrapper:
    def test_find_libgstwrapper_returns_existing_candidate(self):
        with patch(
            "GDCOpticalSensors.platforms.video.gst.os.path.exists",
            side_effect=lambda p: "build/libgstwrappers.so" in p,
        ):
            out = _find_libgstwrapper()
        assert out.endswith("build/libgstwrappers.so")

    def test_find_libgstwrapper_fallback_path(self):
        with patch(
            "GDCOpticalSensors.platforms.video.gst.os.path.exists",
            return_value=False,
        ):
            out = _find_libgstwrapper()
        assert out.endswith("lib/libgstwrappers.so")


class TestCvGstVideoInputV4l2:
    def test_shape_with_scale_and_crop(self):
        v = CvGstVideoInputV4l2("/dev/video0", 640, 480, 30, 20)
        v.add_scale(320, 240)
        v.add_crop(10, 10, 5, 5)
        assert v._get_shape_impl() == (230, 300, 3)

    def test_open_impl_builds_pipeline_and_raises_on_closed_capture(self):
        v = CvGstVideoInputV4l2("/dev/video0", 640, 480, 30, 20)
        fake_cap = Mock()
        fake_cap.isOpened.return_value = False
        with patch(
            "GDCOpticalSensors.platforms.video.gst.cv2.VideoCapture",
            return_value=fake_cap,
        ):
            with pytest.raises(RuntimeError, match="Failed to open video"):
                v._open_impl()

    def test_open_close_read_and_is_opened(self):
        v = CvGstVideoInputV4l2("/dev/video0", 640, 480, 30, 20)
        fake_cap = Mock()
        fake_cap.isOpened.return_value = True
        fake_cap.read.return_value = (
            True,
            np.zeros((4, 4, 3), dtype=np.uint8),
        )
        with patch(
            "GDCOpticalSensors.platforms.video.gst.cv2.VideoCapture",
            return_value=fake_cap,
        ):
            v._open_impl()
        assert v._is_opened_impl() is True
        frame = v._get_frame_impl()
        assert frame.shape == (4, 4, 3)
        v._close_impl()
        assert v._cap is None

    def test_get_frame_raises_when_read_fails(self):
        v = CvGstVideoInputV4l2("/dev/video0", 640, 480, 30, 20)
        v._cap = Mock()
        v._cap.read.return_value = (False, None)
        with pytest.raises(RuntimeError, match="Failed to get frame"):
            v._get_frame_impl()


class TestCvGstVideoOutputShmem:
    def test_init_validates_color_format(self):
        with pytest.raises(ValueError):
            CvGstVideoOutputShmem(
                640, 480, 20, "/tmp/sock", color_format="BGR"
            )

    def test_open_put_shape_and_close(self):
        v = CvGstVideoOutputShmem(640, 480, 20, "/tmp/sock", "NV12")
        fake_writer = Mock()
        fake_writer.isOpened.return_value = True
        with patch(
            "GDCOpticalSensors.platforms.video.gst.cv2.VideoWriter",
            return_value=fake_writer,
        ):
            v._open_impl()
        assert v._get_shape_impl() == (640, 480, 3)
        v._put_frame_impl(np.zeros((10, 10), dtype=np.uint8))
        fake_writer.write.assert_called_once()
        v._close_impl()
        fake_writer.release.assert_called_once()

    def test_open_raises_if_writer_not_opened(self):
        v = CvGstVideoOutputShmem(640, 480, 20, "/tmp/sock", "NV12")
        fake_writer = Mock()
        fake_writer.isOpened.return_value = False
        with patch(
            "GDCOpticalSensors.platforms.video.gst.cv2.VideoWriter",
            return_value=fake_writer,
        ):
            with pytest.raises(RuntimeError, match="Failed to open video"):
                v._open_impl()


class TestCvGstVideoOutputRtsp:
    def test_init_validates_color_format(self):
        with pytest.raises(ValueError):
            CvGstVideoOutputRtsp(
                width=640,
                height=480,
                dst_fps=20,
                rtsp_url="rtsp://localhost/live",
                color_format="NV12",
            )

    def test_open_put_shape_close(self):
        v = CvGstVideoOutputRtsp(
            width=640,
            height=480,
            dst_fps=20,
            rtsp_url="rtsp://localhost/live",
        )
        fake_writer = Mock()
        fake_writer.isOpened.return_value = True
        with patch(
            "GDCOpticalSensors.platforms.video.gst.cv2.VideoWriter",
            return_value=fake_writer,
        ):
            v._open_impl()
        assert v._get_shape_impl() == (640, 480, 3)
        v._put_frame_impl(np.zeros((10, 10, 3), dtype=np.uint8))
        fake_writer.write.assert_called_once()
        v._close_impl()
        assert v._cap is None

    def test_open_raises_on_unopened_writer(self):
        v = CvGstVideoOutputRtsp(
            width=640,
            height=480,
            dst_fps=20,
            rtsp_url="rtsp://localhost/live",
        )
        fake_writer = Mock()
        fake_writer.isOpened.return_value = False
        with patch(
            "GDCOpticalSensors.platforms.video.gst.cv2.VideoWriter",
            return_value=fake_writer,
        ):
            with pytest.raises(RuntimeError, match="Failed to open RTSP"):
                v._open_impl()


class TestGstVideoOutputRecorder:
    def test_open_impl_initializes_backend_with_provided_path(self):
        rec = GstVideoOutputRecorder(
            width=640,
            height=480,
            dst_fps=20,
            output_file_path="/tmp/out.mp4",
        )
        fake_lib = Mock()
        fake_lib.gstshim_init.return_value = 0
        fake_lib.gstshim_finalize.return_value = 0
        fake_lib.gstshim_push_frame.return_value = 0

        with (
            patch(
                "GDCOpticalSensors.platforms.video.gst._find_libgstwrapper",
                return_value="/tmp/libgstwrappers.so",
            ),
            patch(
                "GDCOpticalSensors.platforms.video.gst.C.CDLL",
                return_value=fake_lib,
            ),
        ):
            rec._open_impl()

        assert rec._is_opened_impl() is True
        assert rec.get_current_file_path() == "/tmp/out.mp4"
        fake_lib.gstshim_init.assert_called_once()

    def test_open_impl_uses_default_file_and_raises_on_init_error(self):
        rec = GstVideoOutputRecorder(width=320, height=240, dst_fps=20)
        fake_lib = Mock()
        fake_lib.gstshim_init.return_value = 1
        with (
            patch(
                "GDCOpticalSensors.platforms.video.gst._find_libgstwrapper",
                return_value="/tmp/libgstwrappers.so",
            ),
            patch(
                "GDCOpticalSensors.platforms.video.gst.C.CDLL",
                return_value=fake_lib,
            ),
        ):
            with pytest.raises(RuntimeError, match="Failed to initialize"):
                rec._open_impl()

        assert rec.get_current_file_path() == "test-record.mp4"

    def test_put_frame_close_shape_and_factory(self):
        rec = create_video_recorder(width=320, height=240, dst_fps=15)
        rec._lib = Mock()
        frame = (np.zeros((4, 4), dtype=np.uint8), 123)

        rec._put_frame_impl(frame)
        rec._close_impl()

        rec._lib.gstshim_push_frame.assert_called_once()
        rec._lib.gstshim_finalize.assert_called_once()
        assert rec._get_shape_impl() == (320, 240, 3)
        assert isinstance(
            frame[0].ctypes.data_as(C.POINTER(C.c_uint8)), C.POINTER(C.c_uint8)
        )
