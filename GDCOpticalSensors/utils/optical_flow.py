"""
This module contains the code for the OpticalFlowLauncher class.
"""

import asyncio
import multiprocessing as mp
import sys
import time

import cv2

from GDCOpticalSensors.config.optical_flow import OpticalFlowSyncConfigManager
from GDCOpticalSensors.core.base.mail import MailBox, MailServiceThread
from GDCOpticalSensors.core.base.message import Message
from GDCOpticalSensors.core.base.process import Process
from GDCOpticalSensors.core.logger import get_logger
from GDCOpticalSensors.kernel.optical_flow import OpticalFlow
from GDCOpticalSensors.platforms.mav.flight_controller import (
    MavLinkFlightController,
)
from GDCOpticalSensors.platforms.mav.optical_flow import MavLinkOpticalFlow
from GDCOpticalSensors.platforms.lidar.lidar2000 import lidar2000_loop
from GDCOpticalSensors.platforms.types.data import CommandType, OpticalFlowData
from GDCOpticalSensors.platforms.video.gst import CvGstVideo


def optical_flow_loop(
    start_event: mp.Event,
    stop_event: mp.Event,
    mailbox: MailBox,
):
    """Optical flow loop.
    Args:
        start_event: Start event
        stop_event: Stop event
        mailbox: Mailbox
    """
    logger = get_logger("OpticalFlowLoop")
    config = OpticalFlowSyncConfigManager.load().kernel

    # Open video
    video = CvGstVideo(**dict(config.video))
    video.open()

    width = config.video.width
    height = config.video.height
    fps = config.video.dst_fps

    # Open optical flow
    of = OpticalFlow()

    start_event.set()

    logger.info("Optical Flow Loop started")

    it = 0
    debug_period_s = 2
    start_time = time.perf_counter()

    suspended = True

    while not stop_event.is_set():
        frame = video.get_frame()

        # wait commands from FC
        msg = mailbox.get_input()
        if msg:
            msg_type = msg.get_type()
            if msg_type == "command":
                command = msg.get_data()
                if command == CommandType.SUSPEND:
                    logger.info("Optical flow suspended")
                    suspended = True
                    of.reset_state()
                elif command == CommandType.RESUME:
                    logger.info("Optical flow resumed")
                    suspended = False

        optical_flow_received_timestamp = time.perf_counter()

        # if process is not suspended, process the frame
        if not suspended:
            gray = cv2.cvtColor(frame, cv2.COLOR_YUV2GRAY_NV12)
            gray = of.pre_process(gray)
            of.process(gray, optical_flow_received_timestamp)

        # Prepare OF packet
        roll_vector = of.get_roll_vector() * fps / (width / 2)
        pitch_vector = of.get_pitch_vector() * fps / (height / 2)

        data = OpticalFlowData(
            time_usec=0,
            sensor_id=0,
            flow_x=roll_vector,
            flow_y=pitch_vector,
            flow_comp_m_x=0,
            flow_comp_m_y=0,
            ground_distance=0,
            quality=245,
        )
        msg = Message(
            "optical_flow_camera", data, optical_flow_received_timestamp
        )
        mailbox.put_output(msg)

        it += 1
        end_time = time.perf_counter()
        if end_time - start_time > debug_period_s:
            logger.info(
                "FPS: {0:4.1f}; "
                "Roll vector: {1:+4.3f}; "
                "Pitch vector: {2:+4.3f}".format(
                    it / (end_time - start_time),
                    roll_vector,
                    pitch_vector,
                ),
            )
            start_time = end_time
            it = 0

        if stop_event.is_set():
            start_event.clear()
            logger.info("Optical Flow Loop stopped")
            break


class Sib5xOpticalFlowLauncher:
    """Optical Flow Launcher."""

    @classmethod
    async def main(cls):
        config = OpticalFlowSyncConfigManager.load()
        logger = get_logger("Launcher")
        logger.info("Optical Flow service starting...")

        # Create workers for optical flow
        # Start Flight controller process
        process_fc = Process(
            MavLinkFlightController._process_loop,
            "fc-process",
            config.fc,
        )
        process_fc.start()
        if not process_fc.wait_is_started():
            logger.fatal("Flight controller process not started")
            return 3

        # Start UPixel optical flow process
        process_of_upixel = Process(
            MavLinkOpticalFlow._process_loop,
            "of-upixel-process",
        )
        process_of_upixel.start()
        if not process_of_upixel.wait_is_started():
            logger.fatal("IPixel optical flow process not started")
            return 3

        process_lidar = None
        if config.rangefinder.lidar2000.enabled:
            process_lidar = Process(
                lidar2000_loop,
                "lidar2000-process",
            )
            process_lidar.start()
            if not process_lidar.wait_is_started():
                logger.fatal("Lidar2000 process not started")
                return 3

        # Start camera optical flow process
        process_of_cam = Process(
            optical_flow_loop,
            "of-camera-process",
        )
        process_of_cam.start()
        if not process_of_cam.wait_is_started():
            logger.fatal("Optical flow camera process not started")
            return 3

        # Create mail service thread, it will be user for IPC
        mail = MailServiceThread()

        # Configure and start mail service
        mail.register_mailbox(process_fc.get_mailbox())
        mail.register_mailbox(process_of_cam.get_mailbox())
        mail.register_mailbox(process_of_upixel.get_mailbox())
        if process_lidar:
            mail.register_mailbox(process_lidar.get_mailbox())

        mail.subscribe(process_of_cam.get_mailbox(), "command")
        mail.subscribe(process_fc.get_mailbox(), "rangefinder")
        mail.subscribe(process_fc.get_mailbox(), "optical_flow_camera")
        mail.start()

        logger.info("Optical Flow service started")

        should_run = True
        while should_run:
            should_run &= process_of_cam.is_started()
            should_run &= process_fc.is_started()
            should_run &= process_of_upixel.is_started()
            if process_lidar:
                should_run &= process_lidar.is_started()
            await asyncio.sleep(1)
        else:
            logger.fatal(
                "OpticalFlow sensor service stopping... "
                "Reason: internal error",
            )

        # Stop optical flow camera process
        process_of_cam.stop()
        if process_of_cam.is_alive():
            process_of_cam.join()

        # Stop UPixel optical flow process
        process_of_upixel.stop()
        if process_of_upixel.is_alive():
            process_of_upixel.join()

        # Stop Lidar2000 process
        if process_lidar:
            process_lidar.stop()
            if process_lidar.is_alive():
                process_lidar.join()

        # Stop flight controller process
        process_fc.stop()
        if process_fc.is_alive():
            process_fc.join()

        logger.info("OpticalFlow sensor service stopped")

        return 0

    @classmethod
    def start(cls):
        return asyncio.run(cls.main())


if __name__ == "__main__":
    sys.exit(Sib5xOpticalFlowLauncher.start())
