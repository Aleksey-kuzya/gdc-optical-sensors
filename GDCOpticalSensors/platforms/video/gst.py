"""
CvGstVideo - Legacy GStreamer implementation for video capture.
This class is kept for backward compatibility.
Use GStreamerVideoInput for new implementations.
"""

from typing import Tuple

import cv2
import numpy as np

from GDCOpticalSensors.core.base.video import VideoInputBase, VideoOutputBase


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

        self.logger.info("Video opened")

    def _close_impl(self):
        """Close video."""
        self._cap.release()
        self.logger.info("Video closed")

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
        self.logger.info("Video opened")

    def _close_impl(self):
        """Close video."""
        self._cap.release()
        self.logger.info("Video closed")

    def _get_shape_impl(self) -> Tuple[int, int, int]:
        """Get shape of video."""
        return self._width, self._height, 3

    def _put_frame_impl(self, frame: np.ndarray):
        """Put frame to video."""
        self._cap.write(frame)
