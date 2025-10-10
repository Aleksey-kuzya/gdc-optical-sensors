import multiprocessing as mp
import time

import cv2
import numpy as np

from GDCOpticalSensors.config.optical_flow import OpticalFlowSyncConfigManager
from GDCOpticalSensors.core.base.mail import MailBox
from GDCOpticalSensors.core.logger import get_logger
from GDCOpticalSensors.platforms.types.data import (
    GPSData,
    IMUData,
    OpticalFlowData,
    OpticalFlowMetricsData,
    PressureData,
)
from GDCOpticalSensors.platforms.video.gst import create_video_recorder
from GDCOpticalSensors.platforms.video.gst import (
    CvGstVideoOutputShmem as VideoOutput,
)
from GDCOpticalSensors.utils.dlogger_writer import MessagePackDataWriter
from GDCOpticalSensors.utils.session_manager import SessionDirectoryManager


def draw_optical_flow_vectors(
    frame,
    roll_vector,
    pitch_vector,
    width,
    height,
    flow_points=None,
    flow_vectors_x=None,
    flow_vectors_y=None,
):
    """
    Draw optical flow vectors and points on the frame.

    Args:
        frame: Input frame (NV12 format)
        roll_vector: Roll vector (horizontal movement)
        pitch_vector: Pitch vector (vertical movement)
        width: Width of the frame
        height: Height of the frame
        flow_points: Array of optical flow points (N, 1, 2)
        flow_vectors_x: X components of the movement vectors
        flow_vectors_y: Y components of the movement vectors

    Returns:
        Frame with drawn vectors and points
    """
    bgr_frame = cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_NV12)

    center_x = width // 2
    center_y = height // 2

    # Scale vectors for visualization
    scale_factor = 1  # Increase for better visibility
    roll_scaled = int(roll_vector * scale_factor)
    pitch_scaled = int(pitch_vector * scale_factor)

    # Limit the length of the vectors to prevent them from going outside the
    # frame
    max_length = min(width, height) // 4
    roll_scaled = max(-max_length, min(max_length, roll_scaled))
    pitch_scaled = max(-max_length, min(max_length, pitch_scaled))

    # End coordinates of the vector
    end_x = center_x + roll_scaled
    end_y = center_y + pitch_scaled

    # Draw the main vector (white)
    cv2.arrowedLine(
        bgr_frame,
        (center_x, center_y),
        (end_x, end_y),
        (255, 255, 255),  # Белый цвет
        3,  # Толщина линии
        tipLength=0.1,
    )

    # Draw the optical flow points, if they are available
    if flow_points is not None and len(flow_points) > 0:
        points = flow_points.reshape(-1, 2).astype(np.int32)

        for i, (x, y) in enumerate(points):
            if 0 <= x < width and 0 <= y < height:
                # Draw the point (green circle)
                cv2.circle(bgr_frame, (x, y), 3, (0, 255, 0), -1)

                if (
                    flow_vectors_x is not None
                    and flow_vectors_y is not None
                    and i < len(flow_vectors_x)
                ):
                    vector_scale = 1
                    end_x_point = int(x + flow_vectors_x[i] * vector_scale)
                    end_y_point = int(y + flow_vectors_y[i] * vector_scale)

                    cv2.arrowedLine(
                        bgr_frame,
                        (x, y),
                        (end_x_point, end_y_point),
                        (0, 255, 255),  # Yellow color for individual vectors
                        1,  # Thin line
                        tipLength=0.2,
                    )

    # Convert back to NV12
    yuv_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2YUV)

    # Convert YUV to NV12 format
    height, width = yuv_frame.shape[:2]
    y_plane = yuv_frame[:, :, 0]  # Y канал
    u_plane = yuv_frame[:, :, 1]  # U канал
    v_plane = yuv_frame[:, :, 2]  # V канал

    # Decimation of U and V channels (each pixel UV covers 2x2 blocks Y)
    u_downsampled = u_plane[::2, ::2]
    v_downsampled = v_plane[::2, ::2]

    # Interleave U and V to create UV plane
    uv_plane = np.empty((height // 2, width), dtype=np.uint8)
    uv_plane[:, 0::2] = u_downsampled
    uv_plane[:, 1::2] = v_downsampled

    # Combine Y and UV planes
    nv12_frame = np.vstack([y_plane, uv_plane])

    return nv12_frame


class Sib5xVideoStream:
    """Video stream."""

    @classmethod
    def loop(
        cls,
        start_event: mp.Event,
        stop_event: mp.Event,
        mailbox: MailBox,
    ):
        """Loop for debugger."""
        logger = get_logger("Sib5xVideoStreamLoop")

        logger.info("Sib5xVideoStream started")

        config = OpticalFlowSyncConfigManager.load()
        width = config.kernel.video_input.width
        height = config.kernel.video_input.height
        fps = config.kernel.video_input.dst_fps

        # Open video output
        if config.kernel.video_output_enable:
            video_output = VideoOutput(
                width=width,
                height=height,
                **dict(config.kernel.video_output),
            )
            video_output.open()

        start_event.set()

        last_stream_time = time.perf_counter()
        prev_frame = None
        try:
            while not stop_event.is_set():
                if not config.kernel.video_output_enable:
                    time.sleep(10)
                    continue

                msg = mailbox.get_input_wait(timeout=1 / fps / 10)

                now_time = time.perf_counter()
                dt = now_time - last_stream_time
                should_send = dt > 1.0 / fps

                if msg is None:
                    frame = prev_frame
                elif msg.get_type() == "optical_flow_stream":
                    data = msg.get_data()
                    frame = draw_optical_flow_vectors(
                        data.frame,
                        data.roll_vector,
                        data.pitch_vector,
                        width,
                        height,
                        data.flow_points,
                        data.flow_vectors_x,
                        data.flow_vectors_y,
                    )
                    prev_frame = frame

                if should_send and frame is not None:
                    video_output.put_frame(frame)
                    last_stream_time = now_time

        except KeyboardInterrupt:
            logger.info("Sib5xVideoStream stopping...: KeyboardInterrupt")
        except Exception as e:
            logger.fatal("Sib5xVideoStream stopping...")
            logger.exception(e)

        stop_event.set()
        start_event.clear()

        video_output.close()

        logger.info("Sib5xVideoStream stopped")


class Sib5xVideoRecorder:
    """Video recorder."""

    @classmethod
    def loop(
        cls,
        start_event: mp.Event,
        stop_event: mp.Event,
        mailbox: MailBox,
    ):
        """Loop for debugger."""
        logger = get_logger("Sib5xVideoRecorder")
        logger.info("Sib5xVideoRecorder started")

        config = OpticalFlowSyncConfigManager.load()
        width = config.kernel.video_input.width
        height = config.kernel.video_input.height
        fps = config.kernel.video_input.dst_fps

        # Try to get video file path from session info
        session_info = SessionDirectoryManager.get_current_session_info(
            config.kernel.video_recording.output_directory
        )
        video_file_path = session_info.get("video_path")

        video_recorder = create_video_recorder(
            width=width,
            height=height,
            dst_fps=fps,
            color_format=config.kernel.video_recording.color_format,
            output_file_path=video_file_path,
        )
        video_recorder.open()

        start_event.set()
        start_timestamp = None

        try:
            while not stop_event.is_set():
                msg = mailbox.get_input_wait()
                if msg is None:
                    logger.error("Data is None")
                    continue
                if msg.get_type() == "optical_flow_stream":
                    data = msg.get_data()
                    if start_timestamp is None:
                        start_timestamp = data.timestamp
                    pts = data.timestamp - start_timestamp

                    video_recorder.put_frame((data.frame, pts))
        except KeyboardInterrupt:
            logger.info("Sib5xVideoRecorder stopping...: KeyboardInterrupt")
        except Exception as e:
            logger.error("Sib5xVideoRecorder stopping...: {0}".format(e))

        stop_event.set()
        start_event.clear()

        video_recorder.close()

        logger.info("Sib5xVideoRecorder stopped")


class Sib5xStatsMiner:
    """Stats miner with binary data recording."""

    @classmethod
    def loop(
        cls,
        start_event: mp.Event,
        stop_event: mp.Event,
        mailbox: MailBox,
    ):
        """Loop for debugger with binary data recording.

        Args:
            start_event: Start event.
            stop_event: Stop event.
            mailbox: Mailbox for receiving data.
        """
        logger = get_logger("Sib5xStatsMiner")
        logger.info("Sib5xStatsMiner started")

        # Try to get log file path from session info
        config = OpticalFlowSyncConfigManager.load()
        session_info = SessionDirectoryManager.get_current_session_info(
            config.kernel.video_recording.output_directory
        )
        output_file = session_info.get("log_path", "sensor_data.msgpack")
        # Initialize MessagePack data writer if output file is specified
        data_writer = None
        if output_file:
            try:
                data_writer = MessagePackDataWriter(
                    output_file=output_file,
                    buffer_size=1000,
                    sync_tolerance_ms=50,
                    write_interval_s=1.0,
                )
                data_writer.start()
                logger.info(f"MessagePack data writer started: {output_file}")
            except Exception as e:
                logger.error(f"Failed to start MessagePack data writer: {e}")
                data_writer = None

        start_event.set()

        try:
            while not stop_event.is_set():
                msg = mailbox.get_input_wait()
                if msg is None:
                    logger.error("Data is None")
                    continue

                data = msg.get_data()
                msg_type = msg.get_type()

                # Process data and send to MessagePack writer
                if data_writer:
                    try:
                        if msg_type == "imu_raw" and isinstance(data, IMUData):
                            data_writer.add_imu_data(data)
                        elif msg_type == "gps_raw" and isinstance(
                            data, GPSData
                        ):
                            data_writer.add_gps_data(data)
                        elif msg_type == "pressure_raw" and isinstance(
                            data, PressureData
                        ):
                            data_writer.add_pressure_data(data)
                        elif msg_type == "optical_flow_metrics" and isinstance(
                            data, OpticalFlowMetricsData
                        ):
                            data_writer.add_optical_flow_data(data)
                        elif msg_type == "optical_flow" and isinstance(
                            data, OpticalFlowData
                        ):
                            data_writer.add_optical_flow_data_upixel(data)
                    except Exception as e:
                        logger.error(
                            f"Error adding data to MessagePack writer: {e}"
                        )
        except KeyboardInterrupt:
            logger.info("Sib5xStatsMiner stopping...: KeyboardInterrupt")
        except Exception as e:
            logger.error(f"Sib5xStatsMiner stopping...: {e}")

        # Stop MessagePack writer
        if data_writer:
            try:
                data_writer.stop()
                stats = data_writer.get_statistics()
                logger.info(
                    f"MessagePack data writer stopped. Statistics: {stats}"
                )
            except Exception as e:
                logger.error(f"Error stopping MessagePack data writer: {e}")

        stop_event.set()
        start_event.clear()

        logger.info("Sib5xStatsMiner stopped")
