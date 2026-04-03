"""
CvGstVideo - Legacy GStreamer implementation for video capture.
This class is kept for backward compatibility.
Use GStreamerVideoInput for new implementations.
"""

import ctypes as C
import os
import sys
from typing import Optional, Tuple

import cv2
import numpy as np

from GDCOpticalSensors.core.base.video import VideoInputBase, VideoOutputBase


def _find_libgstwrapper():
    """Find libgstwrappers.so library in various locations."""
    # Possible locations for the library
    search_paths = [
        # In venv site-packages (where pip installs packages)
        os.path.join(
            sys.prefix,
            "lib",
            "python{}.{}".format(*sys.version_info[:2]),
            "site-packages",
            "libgstwrappers.so",
        ),
        # In venv site-packages with package name
        os.path.join(
            sys.prefix,
            "lib",
            "python{}.{}".format(*sys.version_info[:2]),
            "site-packages",
            "gdc_optical_sensors_cbind",
            "libgstwrappers.so",
        ),
        # In venv lib directory
        os.path.join(sys.prefix, "lib", "libgstwrappers.so"),
        # Relative to current file
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "..",
            "lib",
            "libgstwrappers.so",
        ),
        # In current working directory
        os.path.join(os.getcwd(), "lib", "libgstwrappers.so"),
        # In build directory
        os.path.join(os.getcwd(), "build", "libgstwrappers.so"),
        # System library path
        "libgstwrappers.so",
    ]

    for path in search_paths:
        if os.path.exists(path):
            return os.path.abspath(path)

    # If not found, return the original path for backward compatibility
    return os.path.abspath("lib/libgstwrappers.so")


class CvGstVideoInputV4l2(VideoInputBase):
    """CV GStreamer video.
    Args:
        device: Device of the video
        width: Width of the video
        height: Height of the video
        src_fps: Source fps of the video
        dst_fps: Destination fps of the video
        color_format: Color format of the video
    """

    def __init__(
        self,
        device: str,
        width: int,
        height: int,
        src_fps: int,
        dst_fps: int,
        color_format: str = "NV12",
    ):
        """CV GStreamer video.
        Args:
            device: Device of the video
            width: Width of the video
            height: Height of the video
            src_fps: Source fps of the video
            dst_fps: Destination fps of the video
            color_format: Color format of the video
        """
        super().__init__()
        self._device = device
        self._original_shape = (height, width)
        self._src_fps = src_fps
        self._dst_fps = dst_fps
        self._color_format = color_format

        self._cap = None

        self._scale = None
        self._crop = None

        self._modifiers = []

    def add_scale(self, width: int, height: int):
        """Apply scale to video.
        Args:
            width: Width of the video
            height: Height of the video
        """
        self._modifiers.append(
            {
                "scale": (height, width),
            },
        )

    def add_crop(self, left: int, right: int, top: int, bottom: int):
        """Apply crop to video.
        Args:
            left: Left of the video
            right: Right of the video
            top: Top of the video
            bottom: Bottom of the video
        """
        self._modifiers.append(
            {
                "crop": (left, right, top, bottom),
            },
        )

    def _open_impl(self):
        """Open video.
        Raises:
            RuntimeError: If failed to open video
        """
        pipeline = (
            "v4l2src device={0} io-mode=2 ! "
            "image/jpeg,width={1},height={2},framerate={3}/1 ! "
            "mppjpegdec ! "
            "queue max-size-buffers=1 leaky=downstream ! ".format(
                self._device,
                self._original_shape[1],
                self._original_shape[0],
                self._src_fps,
            )
        )

        for modifier in self._modifiers:
            if "scale" in modifier:
                pipeline += (
                    "videoscale ! "
                    "video/x-raw,width={0},height={1} ! ".format(
                        modifier["scale"][1],
                        modifier["scale"][0],
                    )
                )
            if "crop" in modifier:
                pipeline += (
                    f"videocrop top={modifier['crop'][2]} "
                    f"bottom={modifier['crop'][3]} "
                    f"left={modifier['crop'][0]} "
                    f"right={modifier['crop'][1]} ! "
                )
        pipeline += "videoconvert ! "
        pipeline += "videorate drop-only=true ! "
        pipeline += "video/x-raw,format={0},framerate={1}/1 ! ".format(
            self._color_format,
            self._dst_fps,
        )
        pipeline += "appsink drop=true max-buffers=1 sync=false"
        self._pipeline = pipeline

        self.logger.info(f"Pipeline: {pipeline}")
        self._cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

        if not self._cap.isOpened():
            raise RuntimeError("Failed to open video")

    def _close_impl(self):
        """Close video."""
        self._cap.release()
        self._cap = None

    def _is_opened_impl(self) -> bool:
        """Check if video is opened.
        Returns:
            bool: True if video is opened, False otherwise
        """
        if not self._cap:
            return False

        return self._cap.isOpened()

    def _get_frame_impl(self):
        """Get frame of video.

        Returns:
            np.ndarray: Frame of video
        Raises:
            RuntimeError: If failed to get frame
        """
        ret, frame = self._cap.read()
        if not ret:
            raise RuntimeError("Failed to get frame")
        return frame

    def _get_shape_impl(self) -> Tuple[int, int, int]:
        """Get shape of video.

        Returns:
            Tuple[int, int, int]: Shape of video
        """
        # Calculate final shape after all modifiers
        shape = list(self._original_shape)

        for modifier in self._modifiers:
            if "scale" in modifier:
                shape[0], shape[1] = modifier["scale"]
            if "crop" in modifier:
                left, right, top, bottom = modifier["crop"]
                shape[1] -= left + right  # width
                shape[0] -= top + bottom  # height

        # Add channels dimension if not present
        if len(shape) == 2:
            shape.append(3)  # Assuming 3 channels for RGB/BGR

        return tuple(shape)


class CvGstVideoOutputShmem(VideoOutputBase):
    def __init__(
        self,
        width: int,
        height: int,
        dst_fps: int,
        socket_path: str,
        color_format: str = "NV12",
    ):
        super().__init__(name="CvGstVideoOutputShmem")

        self._width = width
        self._height = height
        self._dst_fps = dst_fps

        self._socket_path = socket_path
        if color_format == "NV12":
            self._shmem_size = width * height * 3 // 2 * 2
        else:
            raise ValueError(f"Unsupported color format: {color_format}")

        self._cap: cv2.VideoWriter = None

    def _is_opened_impl(self) -> bool:
        """Check if video is opened.
        Returns:
            bool: True if video is opened, False otherwise
        """
        if not self._cap:
            return False

        return self._cap.isOpened()

    def _open_impl(self):
        pipeline = (
            "appsrc "
            "name=appsrc "
            "is-live=false "
            "format=time do-timestamp=false "
        )
        pipeline += (
            "caps=video/x-raw,"
            "format=NV12,width={0},height={1},framerate={2}/1 !"
        ).format(self._width, self._height, self._dst_fps)
        pipeline += (
            "shmsink socket-path={0} "
            "sync=false "
            "wait-for-connection=false shm-size={1}"
        ).format(self._socket_path, self._shmem_size)

        self.logger.info(f"Pipeline: {pipeline}")
        # NV12 в OpenCV представляется как одно-канальная матрица высотой H*3/2.
        # Поэтому для VideoWriter frameSize должен совпадать с реальной матрицей:
        # (width, height * 3 / 2), иначе OpenCV/GStreamer может ругаться на push буферов.
        out_h = self._height * 3 // 2
        self._cap = cv2.VideoWriter(
            pipeline,
            cv2.CAP_GSTREAMER,
            0,
            self._dst_fps,
            (self._width, out_h),
            False,
        )
        if not self._cap.isOpened():
            raise RuntimeError("Failed to open video")

    def _close_impl(self):
        """Close video."""
        self._cap.release()

    def _get_shape_impl(self) -> Tuple[int, int, int]:
        """Get shape of video."""
        return self._width, self._height, 3

    def _put_frame_impl(self, frame: np.ndarray):
        """Put frame to video."""
        self._cap.write(frame)


class CvGstVideoOutputRtsp(VideoOutputBase):
    """
    Вывод видеопотока напрямую в RTSP сервер (например, mediamtx) через rtspclientsink.

    На вход подаются кадры BGR (uint8, HxWx3) — так проще совместить OpenCV VideoWriter
    с GStreamer appsrc без конфликтов caps.

    Внутри выполняется videoconvert -> NV12 -> H.264 и публикация по RTSP RECORD.
    """

    def __init__(
        self,
        width: int,
        height: int,
        dst_fps: int,
        rtsp_url: str,
        rtsp_protocols: str = "tcp",
        h264_bitrate: int = 1_000_000,
        h264_gop: int = 60,
        color_format: str = "BGR",
    ):
        super().__init__(name="CvGstVideoOutputRtsp")

        self._width = width
        self._height = height
        self._dst_fps = dst_fps
        self._rtsp_url = rtsp_url
        self._rtsp_protocols = rtsp_protocols

        self._h264_bitrate = h264_bitrate
        self._h264_gop = h264_gop

        if color_format != "BGR":
            raise ValueError(f"Unsupported color format: {color_format}")

        self._cap: cv2.VideoWriter = None

    def _is_opened_impl(self) -> bool:
        if not self._cap:
            return False
        return self._cap.isOpened()

    def _open_impl(self):
        # appsrc time-stamps are important for live streaming
        pipeline = (
            "appsrc name=appsrc is-live=true format=time do-timestamp=true "
        )
        pipeline += (
            "caps=video/x-raw,format=BGR,width={0},height={1},framerate={2}/1 ! "
        ).format(self._width, self._height, self._dst_fps)
        pipeline += (
            # Ограничиваем очередь по времени, чтобы:
            # - не накапливать задержку (как при max-size-*=0)
            # - не получать "дерганье" из-за слишком маленького числа буферов
            # 200мс обычно хватает, чтобы сгладить джиттер и удержать low-latency.
            "queue max-size-buffers=0 max-size-bytes=0 max-size-time=200000000 leaky=downstream ! "
        )
        pipeline += "videoconvert ! video/x-raw,format=NV12 ! "
        pipeline += (
            "mpph264enc rc-mode=cbr "
            "bps={0} bps-min={0} bps-max={0} "
            "gop={1} profile=baseline header-mode=each-idr ! "
        ).format(self._h264_bitrate, self._h264_gop)
        pipeline += "h264parse ! "
        pipeline += "video/x-h264,stream-format=byte-stream,alignment=au ! "
        pipeline += (
            "rtspclientsink location={0} protocols={1}"
        ).format(self._rtsp_url, self._rtsp_protocols)

        self.logger.info(f"Pipeline: {pipeline}")
        self._cap = cv2.VideoWriter(
            pipeline,
            cv2.CAP_GSTREAMER,
            0,
            self._dst_fps,
            (self._width, self._height),
            True,
        )
        if not self._cap.isOpened():
            raise RuntimeError("Failed to open RTSP video output")

    def _close_impl(self):
        self._cap.release()
        self._cap = None

    def _get_shape_impl(self) -> Tuple[int, int, int]:
        return self._width, self._height, 3

    def _put_frame_impl(self, frame: np.ndarray):
        self._cap.write(frame)


class GstVideoOutputRecorder(VideoOutputBase):
    def __init__(
        self,
        width: int,
        height: int,
        dst_fps: int,
        color_format: str = "NV12",
        output_file_path: Optional[str] = None,
        debug_logging: bool = False,
    ):
        super().__init__(name="GstVideoOutputRecorder")
        self._width = width
        self._height = height
        self._dst_fps = dst_fps
        self._color_format = color_format
        self._output_file_path = output_file_path
        self._debug_logging = bool(debug_logging)

        self._lib = None
        self._current_file_path: Optional[str] = None
        self._last_push_return_code: int = 0

    def _open_impl(self):
        lib_path = _find_libgstwrapper()
        self.logger.info(f"Loading libgstshim from: {lib_path}")
        self._lib = C.CDLL(lib_path)
        self._lib.gstshim_init.argtypes = [
            C.c_char_p,
            C.c_int,
            C.c_int,
            C.c_char_p,
        ]
        self._lib.gstshim_init.restype = C.c_int
        self._lib.gstshim_push_frame.argtypes = [
            C.POINTER(C.c_uint8),
            C.c_uint32,
            C.c_uint64,
            C.c_uint64,
        ]
        self._lib.gstshim_push_frame.restype = C.c_int
        self._lib.gstshim_finalize.argtypes = []
        self._lib.gstshim_finalize.restype = C.c_int

        self.logger.info("GstVideoOutputRecorder backend initialized")

        # Determine output file path
        if self._output_file_path:
            self._current_file_path = self._output_file_path
            self.logger.info(
                f"Using provided output file path: {self._current_file_path}"
            )
        else:
            self._current_file_path = "test-record.mp4"
            self.logger.info(
                "No output file path provided. Using test file {0}".format(
                    self._current_file_path,
                ),
            )

        # Initialize the pipeline
        rc = self._lib.gstshim_init(
            self._current_file_path.encode("utf-8"),
            self._width,
            self._height,
            self._color_format.encode("utf-8"),
        )
        if rc != 0:
            raise RuntimeError("Failed to initialize the pipeline")

    def _close_impl(self):
        self._lib.gstshim_finalize()

    def _get_shape_impl(self) -> Tuple[int, int, int]:
        return self._width, self._height, 3

    def _put_frame_impl(self, frame: np.ndarray):
        frame_ptr = frame[0].ctypes.data_as(C.POINTER(C.c_uint8))
        rc = int(
            self._lib.gstshim_push_frame(
                frame_ptr,
                C.c_uint32(frame[0].size),
                C.c_uint64(frame[1]),
                C.c_uint64(frame[1]),
            )
        )
        self._last_push_return_code = rc
        if rc != 0:
            self.logger.warning(
                "gstshim_push_frame returned non-zero rc=%s", rc
            )
        elif self._debug_logging:
            self.logger.debug("gstshim_push_frame rc=%s", rc)

    def get_last_push_return_code(self) -> int:
        return int(self._last_push_return_code)

    def _is_opened_impl(self) -> bool:
        return self._lib is not None

    def get_current_file_path(self) -> Optional[str]:
        """Get the current recording file path.

        Returns:
            Optional[str]: Current file path or None if not recording
        """
        return self._current_file_path


def create_video_recorder(
    width: int,
    height: int,
    dst_fps: int,
    color_format: str = "NV12",
    output_file_path: Optional[str] = None,
    debug_logging: bool = False,
) -> GstVideoOutputRecorder:
    """Create a video recorder.

    Args:
        width: Video width
        height: Video height
        dst_fps: Destination FPS
        color_format: Color format (default: "NV12")
        output_file_path: Path to output video file (optional)

    Returns:
        GstVideoOutputRecorder: Configured video recorder
    """
    return GstVideoOutputRecorder(
        width=width,
        height=height,
        dst_fps=dst_fps,
        color_format=color_format,
        output_file_path=output_file_path,
        debug_logging=debug_logging,
    )
