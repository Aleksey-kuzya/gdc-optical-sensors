"""
This module contains the code for the OpticalFlowLauncher class.
"""


import asyncio
import sys
import time
import multiprocessing as mp
from typing import Optional


from GDCOpticalSensors.config.optical_flow import OpticalFlowConfigManager
from GDCOpticalSensors.core.logger import get_logger
from GDCOpticalSensors.platforms.video.gst import CvGstVideo

def optical_flow_loop(stop_event: mp.Event):
    logger = get_logger("OpticalFlowLoop")
    config = asyncio.run(OpticalFlowConfigManager.load())
    video = CvGstVideo(**dict(config.video))
    video.open()
    logger.info("Optical Flow Loop started")

    it = 0
    it_period = 100
    start_time = time.perf_counter()

    while not stop_event.is_set():
        frame = video.get_frame()
        it += 1
        if it % it_period == 0:
            end_time = time.perf_counter()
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

    def start(self):
        self._proc = mp.Process(
            target=optical_flow_loop,
            args=(self._stop_event,),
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
    @classmethod
    async def main(cls):
        config = await OpticalFlowConfigManager.load()
        logger = get_logger("Launcher")


        process = OpticalFlowProcess()

        logger.info("Starting optical flow service")
        process.start()
        logger.info("Starting optical flow service - success")

        await asyncio.sleep(100)

        process.close()
        await asyncio.sleep(10)
        logger.info("Optical Flow service closed")

        return 0

    @classmethod
    def start(cls):
        asyncio.run(cls.main())


if __name__ == "__main__":
    sys.exit(Sib5xOpticalFlowLauncher.start())
