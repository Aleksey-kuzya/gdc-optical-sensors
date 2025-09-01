"""
This module contains the code for the OpticalFlowLauncher class.
"""


import sys
import time

from GDCOpticalSensors.core.logger import get_logger
from GDCOpticalSensors.platforms.video.gst import CvGstVideo
from GDCOpticalSensors.core.interface.video import VideoInterface


class OpticalFlowLoop:
    """Optical Flow Loop."""

    def __init__(self, video: VideoInterface):
        """
        Initialize Optical Flow Loop.

        Args:
            video (VideoInterface): Video interface.
        """

        self.logger = get_logger("OpticalFlowLoop")
        self.video = video


    def run(self):
        if not self.video.is_opened():
            raise RuntimeError("Video is not opened")

        self.logger.info("Optical Flow Loop started")

        it = 0
        it_period = 100
        start_time = time.perf_counter()
        while True:
            frame = self.video.get_frame()
            it += 1
            if it % it_period == 0:
                end_time = time.perf_counter()
                self.logger.info(f"FPS: {it_period / (end_time - start_time)}")
                start_time = end_time


class Sib5xOpticalFlowLauncher:

    @classmethod
    def main(cls):
        logger = get_logger("Launcher")

        logger.info("Starting Optical Flow service")

        # TODO Add ths variables to config:
        DEVICE: str = "/dev/video0"
        W: int = 320
        H: int = 240
        FPS: int = 60

        video = CvGstVideo(
            device=DEVICE,
            width=W,
            height=H,
            fps=FPS,
        )
        video.open()

        loop = OpticalFlowLoop(video)
        loop.run()

        return 0


if __name__ == "__main__":
    sys.exit(Sib5xOpticalFlowLauncher.main())
