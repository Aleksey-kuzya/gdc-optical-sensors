"""
Simulation controller process for SITL integration.

Manages the simulation state, receives commands from SITL via MAVLink,
and publishes synthetic sensor data to the mailbox system.
"""

import multiprocessing as mp
import time
from typing import Optional

from pymavlink import mavutil

from GDCOpticalSensors.config.optical_flow import (
    Config,
    OpticalFlowSyncConfigManager,
)
from GDCOpticalSensors.core.base.mail import MailBox
from GDCOpticalSensors.core.base.message import Message
from GDCOpticalSensors.core.logger import get_logger
from GDCOpticalSensors.platforms.sim.sensors import (
    create_sensor_synthesizer_from_config,
)
from GDCOpticalSensors.platforms.video.sim import SimulationState


class SimulationController:
    """
    Controls the simulation state and sensor generation.

    Receives telemetry from ArduPilot SITL to update camera/drone state,
    generates synthetic sensor data, and publishes it to the mailbox.
    """

    def __init__(
        self,
        mailbox: MailBox,
        mavlink_url: str = "udpin:127.0.0.1:14550",
        shared_state: Optional[SimulationState] = None,
    ):
        self.logger = get_logger("SimController")

        self._mailbox = mailbox
        self._mavlink_url = mavlink_url
        self._state = shared_state or SimulationState()
        self._conn = None

        try:
            self._config = OpticalFlowSyncConfigManager.load()
        except PermissionError:
            self.logger.warning(
                "No access to system config path, using in-memory defaults"
            )
            self._config = Config()
        self._sensor_synth = create_sensor_synthesizer_from_config(
            self._config
        )
        self._sensor_synth.set_state(self._state)

        self._boot_time_s = time.monotonic()
        self._last_heartbeat_time_s = 0.0
        self._heartbeat_interval_s = 1.0
        self._seen_local_pos = False
        self._seen_attitude = False
        self._seen_global_pos = False
        self._state_dirty = False
        self._attitude_zero_set = False
        self._roll_zero = 0.0
        self._pitch_zero = 0.0
        self._attitude_zero_samples_target = 30
        self._attitude_zero_samples_count = 0
        self._roll_zero_acc = 0.0
        self._pitch_zero_acc = 0.0

    def get_state(self) -> SimulationState:
        """Get shared simulation state."""
        return self._state

    def connect(self):
        """Connect to SITL MAVLink."""
        self.logger.info(f"Connecting to SITL at {self._mavlink_url}")
        self._conn = mavutil.mavlink_connection(
            self._mavlink_url,
            source_system=1,
            source_component=191,
        )

        self.logger.info("Waiting for SITL heartbeat...")
        self._conn.wait_heartbeat(timeout=30)
        self.logger.info(
            f"Connected to SITL: system={self._conn.target_system}, "
            f"component={self._conn.target_component}"
        )
        self._request_telemetry_streams()

    def _request_telemetry_streams(self):
        """Request telemetry message rates from SITL."""
        try:
            # Request generic position stream as fallback (older stacks).
            self._conn.mav.request_data_stream_send(
                self._conn.target_system,
                self._conn.target_component,
                mavutil.mavlink.MAV_DATA_STREAM_POSITION,
                20,
                1,
            )
        except Exception as e:
            self.logger.warning(f"request_data_stream_send failed: {e}")

        # Request explicit message intervals.
        msg_ids = (
            mavutil.mavlink.MAVLINK_MSG_ID_LOCAL_POSITION_NED,
            mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE,
            mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT,
        )
        interval_us = int(1e6 / 30.0)  # 30 Hz
        for msg_id in msg_ids:
            try:
                self._conn.mav.command_long_send(
                    self._conn.target_system,
                    self._conn.target_component,
                    mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
                    0,
                    float(msg_id),
                    float(interval_us),
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                )
            except Exception as e:
                self.logger.warning(
                    "Failed requesting msg interval for id=%s: %s",
                    msg_id,
                    e,
                )

    def disconnect(self):
        """Disconnect from SITL."""
        if self._conn:
            self._conn.close()
            self._conn = None

    def _send_heartbeat(self):
        """Send heartbeat to SITL."""
        current_time = time.monotonic()
        if (
            current_time - self._last_heartbeat_time_s
            >= self._heartbeat_interval_s
        ):
            self._last_heartbeat_time_s = current_time
            self._conn.mav.heartbeat_send(
                mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
                mavutil.mavlink.MAV_AUTOPILOT_INVALID,
                0,
                0,
                mavutil.mavlink.MAV_STATE_ACTIVE,
            )

    def _process_mavlink_message(self, msg):
        """Process incoming MAVLink message and update state."""
        if msg is None:
            return

        msg_type = msg.get_type()

        if msg_type == "LOCAL_POSITION_NED":
            self._state.camera.x = msg.x
            self._state.camera.y = msg.y
            self._state.camera.altitude = -msg.z
            self._state.camera.vx = msg.vx
            self._state.camera.vy = msg.vy
            self._state.camera.vz = -msg.vz
            self._state_dirty = True
            if not self._seen_local_pos:
                self._seen_local_pos = True
                self.logger.info("Received LOCAL_POSITION_NED from SITL")

        elif msg_type == "ATTITUDE":
            if not self._attitude_zero_set:
                # Calibrate startup horizon using averaged roll/pitch to avoid
                # transient bias from the very first ATTITUDE sample.
                self._roll_zero_acc += float(msg.roll)
                self._pitch_zero_acc += float(msg.pitch)
                self._attitude_zero_samples_count += 1
                if (
                    self._attitude_zero_samples_count
                    >= self._attitude_zero_samples_target
                ):
                    n = float(self._attitude_zero_samples_count)
                    self._roll_zero = self._roll_zero_acc / n
                    self._pitch_zero = self._pitch_zero_acc / n
                    self._attitude_zero_set = True
                    self.logger.info(
                        (
                            "ATTITUDE zero calibrated: roll=%+.4f rad, "
                            "pitch=%+.4f rad"
                        ),
                        self._roll_zero,
                        self._pitch_zero,
                    )

            if self._attitude_zero_set:
                self._state.camera.roll_rad = float(msg.roll) - self._roll_zero
                self._state.camera.pitch_rad = (
                    float(msg.pitch) - self._pitch_zero
                )
            else:
                # Keep camera nadir while zero is being calibrated.
                self._state.camera.roll_rad = 0.0
                self._state.camera.pitch_rad = 0.0
            self._state.camera.yaw_rad = msg.yaw
            self._state.camera.roll_rate = msg.rollspeed
            self._state.camera.pitch_rate = msg.pitchspeed
            self._state.camera.yaw_rate = msg.yawspeed
            self._state_dirty = True
            if not self._seen_attitude:
                self._seen_attitude = True
                self.logger.info("Received ATTITUDE from SITL")

        elif msg_type == "GLOBAL_POSITION_INT":
            if not self._seen_local_pos:
                self._state.camera.altitude = msg.relative_alt / 1000.0
                self._state_dirty = True
            if not self._seen_global_pos:
                self._seen_global_pos = True
                self.logger.info("Received GLOBAL_POSITION_INT from SITL")

    def _publish_rangefinder(self):
        """Generate and publish rangefinder data."""
        current_time = time.monotonic() - self._boot_time_s
        rf_data = self._sensor_synth.get_rangefinder_data(current_time)

        if rf_data:
            msg = Message(
                type="rangefinder",
                data=rf_data,
                timestamp=time.time_ns(),
            )
            self._mailbox.put_output(msg)

    def _publish_sim_state(self):
        """Publish latest simulated camera state for video renderer."""
        msg = Message(
            type="sim_state",
            data=self._state.camera,
            timestamp=time.time_ns(),
        )
        self._mailbox.put_output(msg)

    def run_once(self):
        """Run one iteration of the simulation controller."""
        self._send_heartbeat()

        while True:
            msg = self._conn.recv_match(blocking=False)
            if msg is None:
                break
            self._process_mavlink_message(msg)

        current_time = time.monotonic() - self._boot_time_s
        self._state.time_s = current_time

        if self._state_dirty:
            self._publish_sim_state()
            self._publish_rangefinder()
            self._state_dirty = False


def simulation_controller_loop(
    start_event: mp.Event,
    stop_event: mp.Event,
    mailbox: MailBox,
):
    """
    Main loop for simulation controller process.

    Args:
        start_event: Event to signal process has started
        stop_event: Event to signal process should stop
        mailbox: Mailbox for IPC
    """
    logger = get_logger("SimControllerLoop")
    logger.info("Simulation controller starting...")

    config = OpticalFlowSyncConfigManager.load()
    sim_cfg = config.simulation
    sitl_cfg = sim_cfg.sitl

    mavlink_url = "udpin:127.0.0.1:{0}".format(sitl_cfg.mavlink_port_out)

    controller = SimulationController(
        mailbox=mailbox,
        mavlink_url=mavlink_url,
    )

    try:
        controller.connect()
        start_event.set()
        logger.info("Simulation controller started")

        update_interval_s = 1.0 / 100.0

        while not stop_event.is_set():
            loop_start = time.perf_counter()

            controller.run_once()

            elapsed = time.perf_counter() - loop_start
            sleep_time = update_interval_s - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        logger.info("Simulation controller stopping (keyboard interrupt)")
    except Exception as e:
        logger.exception(f"Simulation controller error: {e}")
    finally:
        controller.disconnect()
        start_event.clear()
        logger.info("Simulation controller stopped")


class ManualSimulationController:
    """
    Simple manual simulation controller without SITL.

    Allows programmatic control of camera state for testing.
    """

    def __init__(
        self,
        mailbox: Optional[MailBox] = None,
        shared_state: Optional[SimulationState] = None,
    ):
        self.logger = get_logger("ManualSimController")

        self._mailbox = mailbox
        self._state = shared_state or SimulationState()
        try:
            self._config = OpticalFlowSyncConfigManager.load()
        except PermissionError:
            self.logger.warning(
                "No access to system config path, using in-memory defaults"
            )
            self._config = Config()
        self._sensor_synth = create_sensor_synthesizer_from_config(
            self._config
        )
        self._sensor_synth.set_state(self._state)

        self._boot_time_s = time.monotonic()

    def get_state(self) -> SimulationState:
        """Get simulation state for external control."""
        return self._state

    def set_position(self, x: float, y: float, altitude: float):
        """Set camera position."""
        self._state.camera.x = x
        self._state.camera.y = y
        self._state.camera.altitude = altitude

    def set_velocity(self, vx: float, vy: float, vz: float = 0.0):
        """Set camera velocity."""
        self._state.camera.vx = vx
        self._state.camera.vy = vy
        self._state.camera.vz = vz

    def set_orientation(
        self,
        yaw_rad: float = 0.0,
        pitch_rad: float = 0.0,
        roll_rad: float = 0.0,
    ):
        """Set camera orientation."""
        self._state.camera.yaw_rad = yaw_rad
        self._state.camera.pitch_rad = pitch_rad
        self._state.camera.roll_rad = roll_rad

    def update(self, dt: float = 0.01):
        """Update simulation state and generate sensor data."""
        self._state.time_s += dt

        cam = self._state.camera
        cam.x += cam.vx * dt
        cam.y += cam.vy * dt
        cam.altitude = max(0.5, cam.altitude + cam.vz * dt)
        cam.yaw_rad += cam.yaw_rate * dt

        current_time = time.monotonic() - self._boot_time_s

        rf_data = self._sensor_synth.get_rangefinder_data(current_time)
        if rf_data and self._mailbox:
            msg = Message(
                type="rangefinder",
                data=rf_data,
                timestamp=time.time_ns(),
            )
            self._mailbox.put_output(msg)

        return rf_data
