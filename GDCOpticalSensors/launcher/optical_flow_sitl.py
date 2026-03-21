"""
SITL-specific launcher for optical flow service.
"""

import sys
import time

from GDCOpticalSensors.config.optical_flow import OpticalFlowSyncConfigManager
from GDCOpticalSensors.core.base.mail import MailServiceThread
from GDCOpticalSensors.core.base.process import Process
from GDCOpticalSensors.core.logger import get_logger
from GDCOpticalSensors.launcher.optical_flow_sitl_loop import optical_flow_loop
from GDCOpticalSensors.platforms.lidar.lidar2000 import lidar2000_loop
from GDCOpticalSensors.platforms.mav.flight_controller import (
    MavLinkFlightController,
)
from GDCOpticalSensors.platforms.mav.optical_flow import MavLinkOpticalFlow
from GDCOpticalSensors.platforms.sim.controller import (
    simulation_controller_loop,
)
from GDCOpticalSensors.utils.csv_logs import prepare_csv_logs_session
from GDCOpticalSensors.utils.debugger import (
    Sib5xStatsMiner,
    Sib5xVideoRecorder,
    Sib5xVideoStream,
)
from GDCOpticalSensors.utils.session_manager import SessionDirectoryManager


class Sib5xOpticalFlowSITLLauncher:
    """Optical flow launcher for SITL/simulation mode."""

    @classmethod
    def main(cls):
        logger = get_logger("LauncherSITL")
        logger.info("Optical Flow SITL service starting...")

        config_full = OpticalFlowSyncConfigManager.load()
        config = config_full.kernel

        csv_logs_session_dir = None
        try:
            csv_logs_session_dir = prepare_csv_logs_session(config_full)
        except Exception as e:
            logger.warning("Failed to initialize CSV logs session: %s", e)
        if csv_logs_session_dir:
            logger.info("CSV logs session directory: %s", csv_logs_session_dir)

        sim_enabled = getattr(config_full.simulation, "enabled", False)
        of_upixel_enabled = getattr(config_full.of, "enabled", True)
        lidar2000_enabled = config_full.rangefinder.lidar2000.enabled
        debugger_enabled = getattr(config, "debugger_enable", False)

        if sim_enabled:
            logger.info("SIMULATION MODE ENABLED")
            of_upixel_enabled = False
            lidar2000_enabled = False
        else:
            logger.warning(
                "SITL launcher started with simulation.disabled; "
                "running as regular launcher."
            )

        logger.info(
            "Feature flags: sim=%s, of_upixel=%s, lidar2000=%s",
            sim_enabled,
            of_upixel_enabled,
            lidar2000_enabled,
        )

        session_manager = None
        if config.video_recording.enabled:
            session_manager = SessionDirectoryManager(
                base_directory=config.video_recording.output_directory,
                max_storage_size_mb=config.video_recording.max_storage_size_mb,
            )
            logger.info(
                "Session directory created: %s",
                session_manager.get_session_info(),
            )

        process_stats_miner = None
        if debugger_enabled:
            process_stats_miner = Process(
                Sib5xStatsMiner.loop,
                "stats-miner-process",
                mailbox_timeout=1.0,
            )
            process_stats_miner.start()
            if not process_stats_miner.wait_is_started():
                logger.warning("Stats miner process not started")
                process_stats_miner = None
        else:
            logger.info("Stats miner process disabled by config")

        process_video_stream = None
        if config.video_output_enable and getattr(
            config.video_output, "enabled", True
        ):
            process_video_stream = Process(
                Sib5xVideoStream.loop,
                "video-stream-process",
                mailbox_timeout=1.0,
            )
            process_video_stream.start()
            if not process_video_stream.wait_is_started():
                logger.warning("Debugger process not started")
                process_video_stream = None

        process_video_record = None
        if config.video_recording.enabled:
            process_video_record = Process(
                Sib5xVideoRecorder.loop,
                "video-record-process",
                mailbox_timeout=1.0,
            )
            process_video_record.start()
            if not process_video_record.wait_is_started():
                logger.warning("Video record process not started")
                process_video_record = None
        else:
            logger.info("Video record process disabled by config")

        process_fc = Process(
            MavLinkFlightController._process_loop,
            "fc-process",
        )
        process_fc.start()
        if not process_fc.wait_is_started():
            logger.fatal("Flight controller process not started")
            return 3

        process_of_upixel = None
        if of_upixel_enabled:
            process_of_upixel = Process(
                MavLinkOpticalFlow._process_loop,
                "of-upixel-process",
            )
            process_of_upixel.start()
            if not process_of_upixel.wait_is_started():
                logger.fatal("UPixel optical flow process not started")
                return 3
        else:
            logger.info("UPixel optical flow process disabled by config")

        process_lidar2000 = None
        if lidar2000_enabled:
            process_lidar2000 = Process(
                lidar2000_loop,
                "lidar2000-process",
            )
            process_lidar2000.start()
            if not process_lidar2000.wait_is_started():
                logger.fatal("Lidar2000 process not started")
                return 3
        else:
            logger.info("Lidar2000 process disabled by config")

        process_sim_controller = None
        if sim_enabled:
            process_sim_controller = Process(
                simulation_controller_loop,
                "sim-controller-process",
                mailbox_timeout=1.0,
            )
            process_sim_controller.start()
            if not process_sim_controller.wait_is_started():
                logger.fatal(
                    "Simulation controller process not started "
                    "(required in simulation mode)"
                )
                return 3
            logger.info("Simulation controller process started")

        process_of_cam = Process(
            optical_flow_loop,
            "of-camera-process",
        )
        process_of_cam.start()
        if not process_of_cam.wait_is_started():
            logger.fatal("Optical flow camera process not started")
            return 3

        mail = MailServiceThread()

        if process_stats_miner is not None:
            mail.register_mailbox(process_stats_miner.get_mailbox())
        if process_video_stream is not None:
            mail.register_mailbox(process_video_stream.get_mailbox())
        if process_video_record is not None:
            mail.register_mailbox(process_video_record.get_mailbox())
        mail.register_mailbox(process_fc.get_mailbox())
        mail.register_mailbox(process_of_cam.get_mailbox())
        if process_of_upixel is not None:
            mail.register_mailbox(process_of_upixel.get_mailbox())
        if process_lidar2000 is not None:
            mail.register_mailbox(process_lidar2000.get_mailbox())
        if process_sim_controller is not None:
            mail.register_mailbox(process_sim_controller.get_mailbox())

        if process_stats_miner is not None:
            mail.subscribe(process_stats_miner.get_mailbox(), "imu_raw")
            mail.subscribe(process_stats_miner.get_mailbox(), "gps_raw")
            mail.subscribe(process_stats_miner.get_mailbox(), "pressure_raw")
            mail.subscribe(
                process_stats_miner.get_mailbox(),
                "optical_flow_metrics",
            )
            mail.subscribe(process_stats_miner.get_mailbox(), "optical_flow")
        if process_video_stream is not None:
            mail.subscribe(
                process_video_stream.get_mailbox(),
                "optical_flow_stream",
            )
        if process_video_record is not None:
            mail.subscribe(
                process_video_record.get_mailbox(),
                "optical_flow_stream",
            )
        mail.subscribe(process_of_cam.get_mailbox(), "command")
        mail.subscribe(process_of_cam.get_mailbox(), "sim_state")
        mail.subscribe(process_fc.get_mailbox(), "rangefinder")
        mail.subscribe(process_fc.get_mailbox(), "optical_flow_camera")
        mail.start()

        logger.info("Optical Flow SITL service started")

        should_run = True
        try:
            while should_run:
                should_run &= process_of_cam.is_started()
                should_run &= process_fc.is_started()
                if process_of_upixel is not None:
                    should_run &= process_of_upixel.is_started()
                if process_lidar2000 is not None:
                    should_run &= process_lidar2000.is_started()
                if process_sim_controller is not None:
                    should_run &= process_sim_controller.is_started()
                time.sleep(1)
            else:
                logger.fatal(
                    "OpticalFlow SITL service stopping... "
                    "Reason: internal error",
                )
        except KeyboardInterrupt:
            logger.info("Optical Flow SITL service stopping...")

        try:
            mail.close()
        except Exception:
            pass

        for p in (
            process_of_cam,
            process_of_upixel,
            process_lidar2000,
            process_sim_controller,
            process_fc,
            process_video_record,
            process_video_stream,
            process_stats_miner,
        ):
            if p is None:
                continue
            try:
                p.get_mailbox().close()
            except Exception:
                pass

        def _stop_proc(p: Process, name: str, timeout: float = 1.0):
            if p is None:
                return
            logger.info("Stopping %s", name)
            try:
                ok = p.stop_and_join(timeout=timeout, force=True)
                if not ok and p.is_alive():
                    logger.error("%s is still alive after force stop", name)
            except Exception as e:
                logger.exception("Failed to stop %s: %s", name, e)

        _stop_proc(process_of_cam, "optical flow camera process", timeout=1.0)
        _stop_proc(
            process_of_upixel, "upixel optical flow process", timeout=1.0
        )
        _stop_proc(process_lidar2000, "lidar2000 process", timeout=1.0)
        _stop_proc(
            process_sim_controller,
            "simulation controller process",
            timeout=1.0,
        )
        _stop_proc(process_fc, "flight controller process", timeout=1.0)

        if process_video_record is not None:
            _stop_proc(
                process_video_record, "video record process", timeout=1.0
            )

        if process_video_stream is not None:
            _stop_proc(
                process_video_stream, "video stream process", timeout=1.0
            )

        if process_stats_miner is not None:
            _stop_proc(process_stats_miner, "stats miner process", timeout=1.0)

        logger.info("OpticalFlow SITL service stopped")
        return 0

    @classmethod
    def start(cls):
        return cls.main()


if __name__ == "__main__":
    sys.exit(Sib5xOpticalFlowSITLLauncher.start())
