import multiprocessing as mp
from datetime import datetime
import json
from pathlib import Path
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
from GDCOpticalSensors.platforms.video.gst import (
    create_video_recorder,
    CvGstVideoOutputRtsp,
    CvGstVideoOutputShmem,
)
from GDCOpticalSensors.utils.csv_logs import (
    get_csv_logs_session_dir,
    set_active_csv_chunk_dir,
)
from GDCOpticalSensors.utils.dlogger_writer import MessagePackDataWriter
from GDCOpticalSensors.utils.session_manager import SessionDirectoryManager


def draw_optical_flow_vectors(
    frame,
    roll_vector,
    pitch_vector,
    divergence,
    width,
    height,
    flow_points=None,
    flow_vectors_x=None,
    flow_vectors_y=None,
    output_format: str = "NV12",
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

    # Numeric HUD for quick visual debugging in stream/simulator.
    cv2.putText(
        bgr_frame,
        f"Shift vec: [{roll_vector:+.4f}, {pitch_vector:+.4f}]",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        bgr_frame,
        f"Divergence: {divergence:+.4f}",
        (16, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if output_format.upper() == "BGR":
        return bgr_frame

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
        # Важно: частота выдачи видеострима должна соответствовать
        # video_output.dst_fps, иначе мы можем генерировать кадров больше,
        # чем способен принять энкодер/сеть,
        # и это приводит к накоплению задержки/дропам.
        vo_cfg = config.kernel.video_output
        fps = getattr(vo_cfg, "dst_fps", config.kernel.video_input.dst_fps)
        mode = getattr(vo_cfg, "mode", "shm")
        window_name = "GDC Optical Flow Stream"
        video_output = None

        # Open video output
        if config.kernel.video_output_enable and getattr(
            vo_cfg, "enabled", True
        ):
            if mode == "rtsp":
                video_output = CvGstVideoOutputRtsp(
                    width=width,
                    height=height,
                    dst_fps=vo_cfg.dst_fps,
                    rtsp_url=vo_cfg.rtsp_url,
                    rtsp_protocols=getattr(vo_cfg, "rtsp_protocols", "tcp"),
                    h264_bitrate=getattr(vo_cfg, "h264_bitrate", 1_000_000),
                    h264_gop=getattr(vo_cfg, "h264_gop", 60),
                )
                video_output.open()
            elif mode == "shm":
                video_output = CvGstVideoOutputShmem(
                    width=width,
                    height=height,
                    dst_fps=vo_cfg.dst_fps,
                    socket_path=vo_cfg.socket_path,
                )
                video_output.open()
            elif mode == "window":
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                logger.info("Video stream in local window mode")
            else:
                logger.warning(
                    "Unknown video output mode '%s', fallback to shm", mode
                )
                mode = "shm"
                video_output = CvGstVideoOutputShmem(
                    width=width,
                    height=height,
                    dst_fps=vo_cfg.dst_fps,
                    socket_path=vo_cfg.socket_path,
                )
                video_output.open()

        start_event.set()

        last_stream_time = time.perf_counter()
        prev_frame = None
        try:
            while not stop_event.is_set():
                if not config.kernel.video_output_enable or not getattr(
                    vo_cfg, "enabled", True
                ):
                    time.sleep(10)
                    continue

                msg = mailbox.get_input_wait(timeout=1 / fps / 10)

                # Защита от накопления задержки: дропаем очередь,
                # оставляя самый свежий кадр.
                # Это гарантирует, что мы не будем "догонять хвост"
                # при просадках.
                if msg is not None and msg.get_type() == "optical_flow_stream":
                    latest = msg
                    while True:
                        nxt = mailbox.get_input()
                        if nxt is None:
                            break
                        if nxt.get_type() == "optical_flow_stream":
                            latest = nxt
                    msg = latest

                now_time = time.perf_counter()
                dt = now_time - last_stream_time
                should_send = dt > 1.0 / fps

                if msg is None:
                    frame = prev_frame
                elif msg.get_type() == "optical_flow_stream":
                    data = msg.get_data()
                    # Проверяем лаг относительно момента получения кадра
                    # на входе (perf_counter_ns).
                    # timestamp создаётся в optical_flow_loop:
                    # time.perf_counter_ns()
                    if hasattr(data, "timestamp_ns") and data.timestamp_ns:
                        lag_s = (
                            time.perf_counter_ns() - data.timestamp_ns
                        ) / 1e9
                        max_lag_s = getattr(vo_cfg, "max_lag_s", 0.5)
                        if lag_s > max_lag_s:
                            logger.warning(
                                (
                                    "Video stream lag too high: %.3fs > "
                                    "%.3fs. Dropping queued frames."
                                ),
                                lag_s,
                                max_lag_s,
                            )

                    out_fmt = "BGR" if mode in ("rtsp", "window") else "NV12"
                    frame = draw_optical_flow_vectors(
                        data.frame,
                        data.roll_vector,
                        data.pitch_vector,
                        data.divergence,
                        width,
                        height,
                        data.flow_points,
                        data.flow_vectors_x,
                        data.flow_vectors_y,
                        output_format=out_fmt,
                    )
                    prev_frame = frame

                if should_send and frame is not None:
                    if mode == "window":
                        cv2.imshow(window_name, frame)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (27, ord("q"), ord("Q")):
                            logger.info("Video window closed by user")
                            stop_event.set()
                            break
                    elif video_output is not None:
                        video_output.put_frame(frame)
                    last_stream_time = now_time

        except KeyboardInterrupt:
            logger.info("Sib5xVideoStream stopping...: KeyboardInterrupt")
        except Exception as e:
            logger.fatal("Sib5xVideoStream stopping...")
            logger.exception(e)

        stop_event.set()
        start_event.clear()

        if video_output is not None:
            video_output.close()
        if mode == "window":
            cv2.destroyAllWindows()

        logger.info("Sib5xVideoStream stopped")


class Sib5xVideoRecorder:
    """Video recorder."""

    @staticmethod
    def _format_ts(ts_ns: int) -> str:
        return datetime.fromtimestamp(ts_ns / 1e9).strftime("%Y%m%d-%H%M%S")

    @classmethod
    def _build_chunk_path(
        cls, session_dir: Path, chunk_start_ns: int, chunk_duration_ns: int
    ) -> tuple[Path, str, int]:
        chunk_end_ns = chunk_start_ns + chunk_duration_ns
        start_s = cls._format_ts(chunk_start_ns)
        end_s = cls._format_ts(chunk_end_ns)
        chunk_dir = session_dir / f"{start_s}__{end_s}"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        file_path = chunk_dir / "video.mp4"
        return chunk_dir, str(file_path), int(chunk_end_ns)

    @staticmethod
    def _update_current_session_video_path(
        base_directory: str, active_video_path: str
    ) -> None:
        """Keep current_session.json pointing to the active chunk file."""
        session_info_path = Path(base_directory) / "current_session.json"
        if not session_info_path.exists():
            return
        with open(session_info_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        payload["video_path"] = active_video_path
        with open(session_info_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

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
        chunk_rotation_enabled = bool(
            getattr(config.kernel.video_recording, "chunk_rotation_enabled", True)
        )
        chunked_logs_with_video = bool(
            getattr(config.csv_logs, "chunk_with_video_enabled", False)
        )
        chunk_duration_s = int(
            getattr(config.kernel.video_recording, "chunk_duration_s", 30)
        )
        chunk_duration_ns = int(chunk_duration_s * 1_000_000_000)
        max_storage_size_mb = int(
            getattr(config.kernel.video_recording, "max_storage_size_mb", 8096)
        )
        recorder_debug_logging = bool(
            getattr(config.kernel.video_recording, "debug_logging", False)
        )
        if chunked_logs_with_video and not chunk_rotation_enabled:
            logger.warning(
                "csv_logs.chunk_with_video_enabled requires chunk rotation; "
                "enabling chunk_rotation_enabled"
            )
            chunk_rotation_enabled = True
        record_only_when_armed = bool(
            getattr(config.kernel.video_recording, "only_when_armed", False)
        )

        # Try to get video file path from session info
        session_info = SessionDirectoryManager.get_current_session_info(
            config.kernel.video_recording.output_directory
        )
        video_file_path = session_info.get("video_path")
        csv_session_dir = get_csv_logs_session_dir()
        if chunked_logs_with_video and csv_session_dir is not None:
            session_dir = csv_session_dir
        else:
            session_dir = (
                Path(video_file_path).parent
                if video_file_path
                else Path(config.kernel.video_recording.output_directory)
            )
        session_dir.mkdir(parents=True, exist_ok=True)
        cleanup_base_directory = str(session_dir.parent)

        active_chunk_end_ns = 0
        active_video_path = video_file_path

        if chunk_rotation_enabled:
            chunk_dir, active_video_path, active_chunk_end_ns = cls._build_chunk_path(
                session_dir=session_dir,
                chunk_start_ns=time.time_ns(),
                chunk_duration_ns=chunk_duration_ns,
            )
            if chunked_logs_with_video:
                set_active_csv_chunk_dir(config, chunk_dir)
            cleanup_stats = SessionDirectoryManager.cleanup_storage(
                base_directory=cleanup_base_directory,
                max_storage_size_mb=max_storage_size_mb,
                exclude_dirs=[str(session_dir)],
            )
            cls._update_current_session_video_path(
                config.kernel.video_recording.output_directory,
                active_video_path,
            )
            if recorder_debug_logging:
                logger.info(
                    (
                        "Online cleanup before first chunk: removed=%s "
                        "total_size=%s max_size=%s"
                    ),
                    cleanup_stats.get("removed_count", 0),
                    cleanup_stats.get("total_size_bytes", 0),
                    cleanup_stats.get("max_size_bytes", 0),
                )

        video_recorder = create_video_recorder(
            width=width,
            height=height,
            dst_fps=fps,
            color_format=config.kernel.video_recording.color_format,
            output_file_path=active_video_path,
            debug_logging=recorder_debug_logging,
        )
        video_recorder.open()
        if recorder_debug_logging:
            logger.info(
                (
                    "Video recorder debug enabled: output=%s fps=%s "
                    "chunk_rotation=%s chunk_duration_s=%s"
                ),
                active_video_path,
                fps,
                chunk_rotation_enabled,
                chunk_duration_s,
            )

        start_event.set()
        start_timestamp = None
        frames_received = 0
        last_push_ret = 0

        try:
            while not stop_event.is_set():
                msg = mailbox.get_input_wait()
                if msg is None:
                    # Mailbox returns None on timeout;
                    # this is normal when stream
                    # messages are temporarily absent. Do not spam error logs.
                    continue
                if msg.get_type() == "optical_flow_stream":
                    data = msg.get_data()
                    if record_only_when_armed and not bool(
                        getattr(data, "armed", False)
                    ):
                        continue
                    if start_timestamp is None:
                        start_timestamp = data.timestamp_ns
                    pts = data.timestamp_ns - start_timestamp

                    if (
                        chunk_rotation_enabled
                        and active_chunk_end_ns > 0
                        and data.timestamp_ns >= active_chunk_end_ns
                    ):
                        video_recorder.close()
                        (
                            chunk_dir,
                            active_video_path,
                            active_chunk_end_ns,
                        ) = cls._build_chunk_path(
                            session_dir=session_dir,
                            chunk_start_ns=active_chunk_end_ns,
                            chunk_duration_ns=chunk_duration_ns,
                        )
                        if chunked_logs_with_video:
                            set_active_csv_chunk_dir(config, chunk_dir)
                        cleanup_stats = SessionDirectoryManager.cleanup_storage(
                            base_directory=cleanup_base_directory,
                            max_storage_size_mb=max_storage_size_mb,
                            exclude_dirs=[str(session_dir)],
                        )
                        cls._update_current_session_video_path(
                            config.kernel.video_recording.output_directory,
                            active_video_path,
                        )
                        video_recorder = create_video_recorder(
                            width=width,
                            height=height,
                            dst_fps=fps,
                            color_format=config.kernel.video_recording.color_format,
                            output_file_path=active_video_path,
                            debug_logging=recorder_debug_logging,
                        )
                        video_recorder.open()
                        if recorder_debug_logging:
                            logger.info(
                                (
                                    "Video recorder rotated: output=%s "
                                    "cleanup_removed=%s"
                                ),
                                active_video_path,
                                cleanup_stats.get("removed_count", 0),
                            )

                    video_recorder.put_frame((data.frame, pts))
                    frames_received += 1
                    last_push_ret = video_recorder.get_last_push_return_code()
                    if last_push_ret != 0:
                        logger.warning(
                            (
                                "gstshim_push_frame non-zero rc=%s "
                                "frame_count=%s pts_ns=%s"
                            ),
                            last_push_ret,
                            frames_received,
                            pts,
                        )
                    elif recorder_debug_logging and (
                        frames_received == 1 or frames_received % 120 == 0
                    ):
                        logger.info(
                            (
                                "video_recorder progress: frames=%s "
                                "last_push_ret=%s"
                            ),
                            frames_received,
                            last_push_ret,
                        )
        except KeyboardInterrupt:
            logger.info("Sib5xVideoRecorder stopping...: KeyboardInterrupt")
        except Exception as e:
            logger.error("Sib5xVideoRecorder stopping...: {0}".format(e))

        stop_event.set()
        start_event.clear()

        video_recorder.close()
        if recorder_debug_logging:
            logger.info(
                "Video recorder stop: frames=%s last_push_ret=%s",
                frames_received,
                last_push_ret,
            )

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
