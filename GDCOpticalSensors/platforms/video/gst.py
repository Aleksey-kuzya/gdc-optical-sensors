"""
CvGstVideo - Legacy GStreamer implementation for video capture.
This class is kept for backward compatibility.
Use GStreamerVideoInput for new implementations.
"""

import ctypes as C
import os
from typing import Optional, Tuple
import sys

import cv2
import numpy as np

from GDCOpticalSensors.core.base.video import VideoInputBase, VideoOutputBase
from GDCOpticalSensors.platforms.video.recording_manager import (
    VideoRecordingManager,
)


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
        self._cap = cv2.VideoWriter(
            pipeline,
            cv2.CAP_GSTREAMER,
            0,
            self._dst_fps,
            (self._width, self._height),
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


class GstVideoOutputRecorder(VideoOutputBase):
    def __init__(
        self,
        width: int,
        height: int,
        dst_fps: int,
        color_format: str = "NV12",
        recording_manager: Optional[VideoRecordingManager] = None,
    ):
        super().__init__(name="GstVideoOutputRecorder")
        self._width = width
        self._height = height
        self._dst_fps = dst_fps
        self._color_format = color_format
        self._recording_manager = recording_manager

        self._lib = None
        self._current_file_path: Optional[str] = None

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
        if self._recording_manager:
            self.logger.info(
                "Using video recording manager. Preparing new recording file"
            )
            self._current_file_path = (
                self._recording_manager.prepare_new_recording()
            )
        else:
            self._current_file_path = "test-record.mp4"
            self.logger.info(
                "No video recording manager. Using test file {0}".format(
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
        self._lib.gstshim_push_frame(
            frame_ptr,
            C.c_uint32(frame[0].size),
            C.c_uint64(frame[1]),
            C.c_uint64(frame[1]),
        )

    def _is_opened_impl(self) -> bool:
        return self._lib is not None

    def get_current_file_path(self) -> Optional[str]:
        """Get the current recording file path.

        Returns:
            Optional[str]: Current file path or None if not recording
        """
        return self._current_file_path

    def get_storage_info(self) -> Optional[dict]:
        """Get storage information if recording manager is available.

        Returns:
            Optional[dict]: Storage information or None if no recording manager
        """
        if self._recording_manager:
            return self._recording_manager.get_storage_info()
        return None

    def start_new_recording_session(self) -> str:
        """Start a new recording session with a new file.

        Returns:
            str: Path to the new recording file

        Raises:
            RuntimeError: If recording manager is not available or failed to
            create new file
        """
        if not self._recording_manager:
            raise RuntimeError("Recording manager not available")

        # Finalize current recording if any
        if self._lib is not None:
            self._lib.gstshim_finalize()

        # Prepare new recording file
        new_file_path = self._recording_manager.prepare_new_recording()
        self._current_file_path = new_file_path

        # Initialize new pipeline
        rc = self._lib.gstshim_init(
            self._current_file_path.encode("utf-8"),
            self._width,
            self._height,
            self._color_format.encode("utf-8"),
        )
        if rc != 0:
            raise RuntimeError("Failed to initialize new recording pipeline")

        self.logger.info(f"Started new recording session: {new_file_path}")
        return new_file_path


def create_video_recorder(
    width: int,
    height: int,
    dst_fps: int,
    color_format: str = "NV12",
    recording_config: Optional[dict] = None,
) -> GstVideoOutputRecorder:
    """Create a video recorder with optional circular recording support.

    Args:
        width: Video width
        height: Video height
        dst_fps: Destination FPS
        color_format: Color format (default: "NV12")
        recording_config: Recording configuration dict with keys:
            - enabled: bool - Enable recording
            - output_directory: str - Output directory
            - max_storage_size_mb: int - Max storage size in MB
            - file_name_prefix: str - File name prefix

    Returns:
        GstVideoOutputRecorder: Configured video recorder
    """
    recording_manager = None

    if recording_config and recording_config.get("enabled", False):
        recording_manager = VideoRecordingManager(
            output_directory=recording_config.get(
                "output_directory", "/var/lib/gdc-optical-sensors/recordings"
            ),
            max_storage_size_mb=recording_config.get(
                "max_storage_size_mb", 1024
            ),
            file_name_prefix=recording_config.get(
                "file_name_prefix", "recording"
            ),
        )

    return GstVideoOutputRecorder(
        width=width,
        height=height,
        dst_fps=dst_fps,
        color_format=color_format,
        recording_manager=recording_manager,
    )
