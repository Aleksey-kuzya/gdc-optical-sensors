"""
This module contains the code for the OpticalFlowLauncher class.
"""

import asyncio
import multiprocessing as mp
import sys
import time
from typing import Optional

import cv2

from GDCOpticalSensors.config.optical_flow import OpticalFlowConfigManager
from GDCOpticalSensors.core.base.mail import MailServiceThread
from GDCOpticalSensors.core.logger import get_logger
from GDCOpticalSensors.kernel.optical_flow import OpticalFlow
from GDCOpticalSensors.platforms.mav.flight_controller import (
    MavLinkFlightController,
)
from GDCOpticalSensors.platforms.mav.optical_flow import MavLinkOpticalFlow
from GDCOpticalSensors.platforms.video.gst import CvGstVideo


def optical_flow_loop(stop_event: mp.Event, mailbox):
    logger = get_logger("OpticalFlowLoop")
    config = asyncio.run(OpticalFlowConfigManager.load())

    # Open video
    video = CvGstVideo(**dict(config.video))
    video.open()

    width = config.video.width
    height = config.video.height
    fps = config.video.fps

    # Open optical flow
    of = OpticalFlow()

    logger.info("Optical Flow Loop started")

    it = 0
    it_period = 100
    start_time = time.perf_counter()

    while not stop_event.is_set():
        frame = video.get_frame()
        gray = cv2.cvtColor(frame, cv2.COLOR_YUV2GRAY_NV12)
        optical_flow_received_timestamp = time.perf_counter()

        gray = of.pre_process(gray)

        of.process(gray, optical_flow_received_timestamp)

        roll_vector = of.get_roll_vector() * fps / (width / 2)
        pitch_vector = of.get_pitch_vector() * fps / (height / 2)

        data = (
            "{0};{1};{2}".format(
                optical_flow_received_timestamp,
                roll_vector,
                pitch_vector,
            ),
        )
        mailbox.put_output(data, "optical_flow")
        it += 1
        if it % it_period == 0:
            end_time = time.perf_counter()
            logger.info(
                f"Roll vector: {roll_vector}, Pitch vector: {pitch_vector}",
            )
            logger.info(f"FPS: {it_period / (end_time - start_time)}")
            start_time = end_time

        if stop_event.is_set():
            logger.info("Optical Flow Loop stopped")
            break


class OpticalFlowProcess:
    """Optical Flow Loop."""

    def __init__(self):
        """
        Initialize Optical Flow Loop.

        Args:
            video (VideoInterface): Video interface.
        """

        self.logger = get_logger("OpticalFlowProcess")

        self._stop_event: mp.Event = mp.Event()
        self._proc: Optional[mp.Process] = None

    def start(self, mailbox):
        self._proc = mp.Process(
            target=optical_flow_loop,
            args=(self._stop_event, mailbox),
            name="of-loop-process",
            daemon=True,
        )
        self._proc.start()
        self.logger.info("Process started")

    def close(self, timeout: float = 3.0):
        self._stop_event.set()
        if self._proc and self._proc.is_alive():
            self._proc.join(timeout=timeout)
            if self._proc.is_alive():
                self._proc.kill()


class Sib5xOpticalFlowLauncher:
    """Optical Flow Launcher."""

    @classmethod
    async def main(cls):
        config = await OpticalFlowConfigManager.load()
        logger = get_logger("Launcher")

        # Create workers for optical flow
        descr_fc = MavLinkFlightController.start_process(dict(config.fc))
        if not descr_fc.start_event.wait(timeout=3.0):
            logger.fatal("Flight controller process not started")
            return 3

        descr_of = MavLinkOpticalFlow.start_process(dict(config.of))
        if not descr_of.start_event.wait(timeout=3.0):
            logger.fatal("Mavlink optical flow process not started")
            return 3
        of_process = OpticalFlowProcess()

        # Create mail service thread, it will be user for IPC
        mail = MailServiceThread()

        # Configure mail service
        mail.register_mailbox(descr_fc.mailbox)
        mail.register_mailbox(descr_of.mailbox)
        mail.subscribe(descr_fc.mailbox, "rangefinder")
        mail.subscribe(descr_fc.mailbox, "optical_flow")
        mail.start()

        time.sleep(1)

        logger.info("Starting optical flow service")
        of_process.start(descr_of.mailbox)
        logger.info("Starting optical flow service - success")

        while True:
            await asyncio.sleep(1)

        of_process.close()

        await asyncio.sleep(11)

        descr_fc.stop_event.set()
        descr_of.stop_event.set()

        await asyncio.sleep(1)
        logger.info("Optical Flow service closed")

        return 0

    @classmethod
    def start(cls):
        return asyncio.run(cls.main())


if __name__ == "__main__":
    sys.exit(Sib5xOpticalFlowLauncher.start())
