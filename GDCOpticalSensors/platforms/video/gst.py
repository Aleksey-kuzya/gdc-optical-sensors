import subprocess

import cv2

from GDCOpticalSensors.core.base.video import VideoBase


class CvGstVideo(VideoBase):
    def __init__(
        self,
        device: str,
        width: int,
        height: int,
        fps: int,
        color_format: str = "NV12",
    ):
        """CV GStreamer video."""
        super().__init__()
        self._device = device
        self._original_shape = (height, width)
        self._fps = fps
        self._color_format = color_format

        self._cap = None

        self._scale = None
        self._crop = None

        self._modifiers = []

    def add_scale(self, width: int, height: int):
        """Apply scale to video."""
        self._modifiers.append(
            {
                "scale": (height, width),
            },
        )

    def add_crop(self, left: int, right: int, top: int, bottom: int):
        """Apply crop to video."""
        self._modifiers.append(
            {
                "crop": (left, right, top, bottom),
            },
        )

    def _open_impl(self):
        pipeline = (
            f"v4l2src device={self._device} io-mode=2 ! "
            f"image/jpeg,width={self._original_shape[1]},height={self._original_shape[0]},framerate={self._fps}/1 ! "
            "mppjpegdec ! "
            "queue max-size-buffers=1 leaky=downstream ! "
        )

        for modifier in self._modifiers:
            if "scale" in modifier:
                pipeline += f"videoscale ! video/x-raw,width={modifier['scale'][1]},height={modifier['scale'][0]} ! "
            if "crop" in modifier:
                pipeline += (
                    f"videocrop top={modifier['crop'][2]} "
                    f"bottom={modifier['crop'][3]} "
                    f"left={modifier['crop'][0]} "
                    f"right={modifier['crop'][1]} ! "
                )
        pipeline += "videoconvert ! "
        pipeline += f"video/x-raw,format={self._color_format} ! "
        pipeline += "appsink drop=true max-buffers=1 sync=false"
        self._pipeline = pipeline

        self.logger.info(f"Pipeline: {pipeline}")
        self._cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

        if not self._cap.isOpened():
            raise RuntimeError("Failed to open video")

        self.logger.info("Video opened")

    def _close_impl(self):
        self._cap.release()
        self.logger.info("Video closed")

    def _is_opened_impl(self):
        if not self._cap:
            return False

        return self._cap.isOpened()

    def _get_frame_impl(self):
        ret, frame = self._cap.read()
        if not ret:
            raise RuntimeError("Failed to get frame")
        return frame

    def _get_shape_impl(self):
        # Calculate final shape after all modifiers
        shape = list(self._original_shape)
        
        for modifier in self._modifiers:
            if "scale" in modifier:
                shape[0], shape[1] = modifier["scale"]
            if "crop" in modifier:
                left, right, top, bottom = modifier["crop"]
                shape[1] -= (left + right)  # width
                shape[0] -= (top + bottom)  # height
        
        # Add channels dimension if not present
        if len(shape) == 2:
            shape.append(3)  # Assuming 3 channels for RGB/BGR
            
        return tuple(shape)
