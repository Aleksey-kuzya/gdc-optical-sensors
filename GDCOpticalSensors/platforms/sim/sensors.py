"""
Synthetic sensor data generation for SITL simulation.

Generates rangefinder and IMU data based on simulation state,
with configurable noise and delays.
"""

from collections import deque
from dataclasses import dataclass
import math
import random
from typing import Callable, Optional

from GDCOpticalSensors.core.logger import get_logger
from GDCOpticalSensors.platforms.types.data import IMUData, RangefinderData
from GDCOpticalSensors.platforms.video.sim import SimulationState


@dataclass
class DelayedSample:
    """Sample with delay information for simulating sensor latency."""

    data: any
    ready_time_s: float


class DelayBuffer:
    """Buffer for simulating sensor delays."""

    def __init__(self, delay_s: float):
        self._delay_s = delay_s
        self._buffer: deque = deque()

    def push(self, data, current_time_s: float):
        """Add new sample to delay buffer."""
        ready_time = current_time_s + self._delay_s
        self._buffer.append(DelayedSample(data=data, ready_time_s=ready_time))

    def pop_ready(self, current_time_s: float) -> list:
        """Get all samples that have passed their delay."""
        ready = []
        eps = 1e-9
        while (
            self._buffer
            and self._buffer[0].ready_time_s <= current_time_s + eps
        ):
            ready.append(self._buffer.popleft().data)
        return ready

    def clear(self):
        """Clear all pending samples."""
        self._buffer.clear()


class SimulatedRangefinder:
    """
    Simulates a downward-facing rangefinder sensor.

    Generates distance measurements based on camera altitude,
    with configurable noise, min/max range, and update rate.
    """

    def __init__(
        self,
        sensor_id: int = 0,
        min_distance_cm: int = 20,
        max_distance_cm: int = 4000,
        noise_stddev_cm: float = 2.0,
        delay_ms: float = 10.0,
        update_rate_hz: float = 50.0,
        orientation: int = 25,
    ):
        self.logger = get_logger("SimRangefinder")

        self._sensor_id = sensor_id
        self._min_distance_cm = min_distance_cm
        self._max_distance_cm = max_distance_cm
        self._noise_stddev_cm = noise_stddev_cm
        self._delay_buffer = DelayBuffer(delay_ms / 1000.0)
        self._update_interval_s = 1.0 / update_rate_hz
        self._orientation = orientation

        self._last_update_time_s: float = -self._update_interval_s

    def update(
        self,
        state: SimulationState,
        current_time_s: float,
    ) -> Optional[RangefinderData]:
        """
        Update rangefinder state and return data if ready.

        Args:
            state: Current simulation state
            current_time_s: Current simulation time

        Returns:
            RangefinderData if new measurement ready, None otherwise
        """
        if (
            current_time_s - self._last_update_time_s
            >= self._update_interval_s
        ):
            self._last_update_time_s = current_time_s

            # Rangefinder is rigidly mounted to the vehicle body.
            # When roll/pitch are non-zero the beam is tilted, so the measured
            # distance to the ground plane is longer than vertical altitude.
            cos_tilt = math.cos(state.camera.roll_rad) * math.cos(
                state.camera.pitch_rad
            )
            if cos_tilt <= 1e-3:
                true_distance_cm = float(self._max_distance_cm)
            else:
                true_distance_cm = (state.camera.altitude / cos_tilt) * 100.0

            if self._noise_stddev_cm > 0:
                noise = random.gauss(0, self._noise_stddev_cm)
                measured_distance_cm = true_distance_cm + noise
            else:
                measured_distance_cm = true_distance_cm

            measured_distance_cm = max(
                self._min_distance_cm,
                min(self._max_distance_cm, measured_distance_cm),
            )

            # current_time_s already comes as
            # "time since sim/controller start".
            time_boot_ms = int(max(0.0, current_time_s) * 1000.0)
            time_usec = time_boot_ms * 1000

            data = RangefinderData(
                time_usec=time_usec,
                sensor_id=self._sensor_id,
                distance_cm=int(measured_distance_cm),
                min_distance_cm=self._min_distance_cm,
                max_distance_cm=self._max_distance_cm,
                orientation=self._orientation,
                covariance=int(self._noise_stddev_cm),
                sensor_type=0,
                quality=255,
                source="sim",
            )

            self._delay_buffer.push(data, current_time_s)

        ready = self._delay_buffer.pop_ready(current_time_s)
        return ready[-1] if ready else None


class SimulatedIMU:
    """
    Simulates an IMU sensor.

    Generates accelerometer and gyroscope data based on camera state,
    with configurable noise and update rate.
    """

    def __init__(
        self,
        sensor_id: int = 0,
        accel_noise: float = 0.01,
        gyro_noise: float = 0.001,
        delay_ms: float = 5.0,
        update_rate_hz: float = 200.0,
        gravity: float = 9.81,
    ):
        self.logger = get_logger("SimIMU")

        self._sensor_id = sensor_id
        self._accel_noise = accel_noise
        self._gyro_noise = gyro_noise
        self._delay_buffer = DelayBuffer(delay_ms / 1000.0)
        self._update_interval_s = 1.0 / update_rate_hz
        self._gravity = gravity

        self._last_update_time_s: float = -self._update_interval_s

        self._prev_vx: float = 0.0
        self._prev_vy: float = 0.0
        self._prev_vz: float = 0.0
        self._prev_time_s: float = 0.0

    def update(
        self,
        state: SimulationState,
        current_time_s: float,
    ) -> Optional[IMUData]:
        """
        Update IMU state and return data if ready.

        Args:
            state: Current simulation state
            current_time_s: Current simulation time

        Returns:
            IMUData if new measurement ready, None otherwise
        """
        if (
            current_time_s - self._last_update_time_s
            >= self._update_interval_s
        ):
            self._last_update_time_s = current_time_s

            dt = (
                current_time_s - self._prev_time_s
                if self._prev_time_s > 0
                else 0.01
            )

            if dt > 0:
                ax = (state.camera.vx - self._prev_vx) / dt
                ay = (state.camera.vy - self._prev_vy) / dt
                az = (state.camera.vz - self._prev_vz) / dt + self._gravity
            else:
                ax, ay, az = 0.0, 0.0, self._gravity

            self._prev_vx = state.camera.vx
            self._prev_vy = state.camera.vy
            self._prev_vz = state.camera.vz
            self._prev_time_s = current_time_s

            gx = state.camera.roll_rate
            gy = state.camera.pitch_rate
            gz = state.camera.yaw_rate

            if self._accel_noise > 0:
                ax += random.gauss(0, self._accel_noise)
                ay += random.gauss(0, self._accel_noise)
                az += random.gauss(0, self._accel_noise)

            if self._gyro_noise > 0:
                gx += random.gauss(0, self._gyro_noise)
                gy += random.gauss(0, self._gyro_noise)
                gz += random.gauss(0, self._gyro_noise)

            # current_time_s is simulation uptime (seconds from start).
            time_usec = int(max(0.0, current_time_s) * 1e6)

            data = IMUData(
                time_usec=time_usec,
                sensor_id=self._sensor_id,
                accel_x=ax,
                accel_y=ay,
                accel_z=az,
                gyro_x=gx,
                gyro_y=gy,
                gyro_z=gz,
                mag_x=0.0,
                mag_y=0.0,
                mag_z=0.0,
                temperature=25.0,
            )

            self._delay_buffer.push(data, current_time_s)

        ready = self._delay_buffer.pop_ready(current_time_s)
        return ready[-1] if ready else None


class SensorSynthesizer:
    """
    Coordinates all simulated sensors.

    Manages timing, updates, and provides a unified interface
    for getting sensor data from simulation state.
    """

    def __init__(
        self,
        rangefinder_config: Optional[dict] = None,
        imu_config: Optional[dict] = None,
        shared_state: Optional[SimulationState] = None,
    ):
        self.logger = get_logger("SensorSynthesizer")

        self._state = shared_state or SimulationState()

        rf_cfg = rangefinder_config or {}
        self._rangefinder = SimulatedRangefinder(
            sensor_id=rf_cfg.get("sensor_id", 0),
            min_distance_cm=rf_cfg.get("min_distance_cm", 20),
            max_distance_cm=rf_cfg.get("max_distance_cm", 4000),
            noise_stddev_cm=rf_cfg.get("noise_cm", 2.0),
            delay_ms=rf_cfg.get("delay_ms", 10.0),
            update_rate_hz=rf_cfg.get("rate_hz", 50.0),
        )

        imu_cfg = imu_config or {}
        self._imu = SimulatedIMU(
            sensor_id=imu_cfg.get("sensor_id", 0),
            accel_noise=imu_cfg.get("accel_noise", 0.01),
            gyro_noise=imu_cfg.get("gyro_noise", 0.001),
            delay_ms=imu_cfg.get("delay_ms", 5.0),
            update_rate_hz=imu_cfg.get("rate_hz", 200.0),
        )

        self._rangefinder_callback: Optional[Callable] = None
        self._imu_callback: Optional[Callable] = None

    def get_state(self) -> SimulationState:
        """Get current simulation state."""
        return self._state

    def set_state(self, state: SimulationState):
        """Set shared simulation state reference."""
        self._state = state

    def set_rangefinder_callback(
        self, callback: Callable[[RangefinderData], None]
    ):
        """Set callback for rangefinder data."""
        self._rangefinder_callback = callback

    def set_imu_callback(self, callback: Callable[[IMUData], None]):
        """Set callback for IMU data."""
        self._imu_callback = callback

    def update(self, current_time_s: Optional[float] = None):
        """
        Update all sensors and trigger callbacks if data is ready.

        Args:
            current_time_s: Current time (uses state.time_s if not provided)
        """
        t = (
            current_time_s
            if current_time_s is not None
            else self._state.time_s
        )

        rf_data = self._rangefinder.update(self._state, t)
        if rf_data and self._rangefinder_callback:
            self._rangefinder_callback(rf_data)

        imu_data = self._imu.update(self._state, t)
        if imu_data and self._imu_callback:
            self._imu_callback(imu_data)

    def get_rangefinder_data(
        self,
        current_time_s: Optional[float] = None,
    ) -> Optional[RangefinderData]:
        """Get rangefinder data if available."""
        t = (
            current_time_s
            if current_time_s is not None
            else self._state.time_s
        )
        return self._rangefinder.update(self._state, t)

    def get_imu_data(
        self,
        current_time_s: Optional[float] = None,
    ) -> Optional[IMUData]:
        """Get IMU data if available."""
        t = (
            current_time_s
            if current_time_s is not None
            else self._state.time_s
        )
        return self._imu.update(self._state, t)


def create_sensor_synthesizer_from_config(config) -> SensorSynthesizer:
    """Create SensorSynthesizer from simulation config."""
    sim_cfg = config.simulation
    sensors_cfg = sim_cfg.sensors

    rf_config = {
        "noise_cm": sensors_cfg.rangefinder_noise_cm,
        "delay_ms": sensors_cfg.rangefinder_delay_ms,
        "rate_hz": 50.0,
    }

    imu_config = {
        "accel_noise": sensors_cfg.imu_accel_noise,
        "gyro_noise": sensors_cfg.imu_gyro_noise,
        "delay_ms": sensors_cfg.imu_delay_ms,
        "rate_hz": 200.0,
    }

    return SensorSynthesizer(
        rangefinder_config=rf_config,
        imu_config=imu_config,
    )
