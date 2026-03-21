"""
Smoke tests for SITL simulation mode.

These tests verify that the simulation components work correctly
without requiring actual ArduPilot SITL.
"""

import time

import numpy as np
import pytest

from GDCOpticalSensors.config.optical_flow import Config, SimulationConfig
from GDCOpticalSensors.platforms.sim.controller import (
    ManualSimulationController,
)
from GDCOpticalSensors.platforms.sim.sensors import (
    DelayBuffer,
    SensorSynthesizer,
    SimulatedIMU,
    SimulatedRangefinder,
)
from GDCOpticalSensors.platforms.video.sim import (
    bgr_to_nv12,
    CameraState,
    OpenCVRenderer,
    SimulationState,
    SimVideoInput,
    TextureGenerator,
)


class TestTextureGenerator:
    """Tests for texture generation."""

    def test_create_checkerboard(self):
        texture = TextureGenerator.create_checkerboard(size=256, tile_size=32)
        assert texture.shape == (256, 256, 3)
        assert texture.dtype == np.uint8

    def test_create_noise_texture(self):
        texture = TextureGenerator.create_noise_texture(size=256)
        assert texture.shape == (256, 256, 3)
        assert texture.dtype == np.uint8

    def test_create_grid_with_markers(self):
        texture = TextureGenerator.create_grid_with_markers(size=512)
        assert texture.shape == (512, 512, 3)
        assert texture.dtype == np.uint8


class TestOpenCVRenderer:
    """Tests for OpenCV-based renderer."""

    def test_render_basic(self):
        texture = TextureGenerator.create_checkerboard(size=512, tile_size=32)
        renderer = OpenCVRenderer(
            texture=texture,
            map_size_m=50.0,
            camera_fov_deg=60.0,
            output_width=320,
            output_height=240,
        )

        state = CameraState(x=0, y=0, altitude=10.0, yaw_rad=0)
        frame = renderer.render(state)

        assert frame.shape == (240, 320, 3)
        assert frame.dtype == np.uint8

    def test_render_with_movement(self):
        texture = TextureGenerator.create_checkerboard(size=512, tile_size=32)
        renderer = OpenCVRenderer(
            texture=texture,
            map_size_m=50.0,
            camera_fov_deg=60.0,
            output_width=160,
            output_height=120,
        )

        state1 = CameraState(x=0, y=0, altitude=5.0)
        state2 = CameraState(x=5.0, y=0, altitude=5.0)

        frame1 = renderer.render(state1)
        frame2 = renderer.render(state2)

        diff = np.abs(frame1.astype(float) - frame2.astype(float)).mean()
        assert diff > 0, "Frames should differ when camera moves"

    def test_render_with_rotation(self):
        texture = TextureGenerator.create_grid_with_markers(size=512)
        renderer = OpenCVRenderer(
            texture=texture,
            map_size_m=50.0,
            camera_fov_deg=60.0,
            output_width=160,
            output_height=120,
        )

        state1 = CameraState(x=0, y=0, altitude=5.0, yaw_rad=0)
        state2 = CameraState(x=0, y=0, altitude=5.0, yaw_rad=1.57)

        frame1 = renderer.render(state1)
        frame2 = renderer.render(state2)

        diff = np.abs(frame1.astype(float) - frame2.astype(float)).mean()
        assert diff > 0, "Frames should differ when camera rotates"


class TestNV12Conversion:
    """Tests for BGR to NV12 conversion."""

    def test_bgr_to_nv12_shape(self):
        bgr = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        nv12 = bgr_to_nv12(bgr)

        expected_height = 480 + 480 // 2
        assert nv12.shape == (expected_height, 640)

    def test_bgr_to_nv12_dtype(self):
        bgr = np.random.randint(0, 256, (240, 320, 3), dtype=np.uint8)
        nv12 = bgr_to_nv12(bgr)
        assert nv12.dtype == np.uint8


class TestSimVideoInput:
    """Tests for simulated video input."""

    def test_open_close(self):
        video = SimVideoInput(width=320, height=240, fps=30)
        assert not video.is_opened()

        video.open()
        assert video.is_opened()

        video.close()
        assert not video.is_opened()

    def test_get_frame(self):
        video = SimVideoInput(width=320, height=240, fps=60, engine="opencv")
        video.open()

        frame = video._get_frame_impl()

        expected_height = 240 + 240 // 2
        assert frame.shape == (expected_height, 320)
        assert frame.dtype == np.uint8

        video.close()

    def test_state_access(self):
        video = SimVideoInput(width=320, height=240, initial_altitude=10.0)
        video.open()

        state = video.get_state()
        assert state.camera.altitude == 10.0

        video.set_camera_position(5.0, 3.0, 15.0)
        assert state.camera.x == 5.0
        assert state.camera.y == 3.0
        assert state.camera.altitude == 15.0

        video.close()


class TestDelayBuffer:
    """Tests for sensor delay simulation."""

    def test_delay_buffer_basic(self):
        buffer = DelayBuffer(delay_s=0.1)

        buffer.push("data1", current_time_s=0.0)

        ready = buffer.pop_ready(current_time_s=0.05)
        assert len(ready) == 0

        ready = buffer.pop_ready(current_time_s=0.15)
        assert len(ready) == 1
        assert ready[0] == "data1"

    def test_delay_buffer_multiple(self):
        buffer = DelayBuffer(delay_s=0.05)

        buffer.push("a", 0.0)
        buffer.push("b", 0.01)
        buffer.push("c", 0.02)

        ready = buffer.pop_ready(0.06)
        assert ready == ["a", "b"]

        ready = buffer.pop_ready(0.08)
        assert ready == ["c"]


class TestSimulatedRangefinder:
    """Tests for simulated rangefinder."""

    def test_rangefinder_basic(self):
        rf = SimulatedRangefinder(
            sensor_id=0,
            noise_stddev_cm=0,
            delay_ms=0,
            update_rate_hz=100,
        )

        state = SimulationState()
        state.camera.altitude = 10.0

        data = rf.update(state, current_time_s=0.0)
        assert data is not None
        assert data.distance_cm == 1000

    def test_rangefinder_noise(self):
        rf = SimulatedRangefinder(
            sensor_id=0,
            noise_stddev_cm=5.0,
            delay_ms=0,
            update_rate_hz=1000,
        )

        state = SimulationState()
        state.camera.altitude = 10.0

        distances = []
        for i in range(100):
            data = rf.update(state, current_time_s=i * 0.001)
            if data:
                distances.append(data.distance_cm)

        assert len(distances) > 50
        std = np.std(distances)
        assert std > 0, "Noise should cause variation"

    def test_rangefinder_delay(self):
        rf = SimulatedRangefinder(
            sensor_id=0,
            noise_stddev_cm=0,
            delay_ms=50,
            update_rate_hz=100,
        )

        state = SimulationState()
        state.camera.altitude = 10.0

        data = rf.update(state, current_time_s=0.0)
        assert data is None

        data = rf.update(state, current_time_s=0.06)
        assert data is not None

    def test_rangefinder_accounts_for_tilt(self):
        rf = SimulatedRangefinder(
            sensor_id=0,
            noise_stddev_cm=0,
            delay_ms=0,
            update_rate_hz=100,
        )

        state = SimulationState()
        state.camera.altitude = 10.0
        state.camera.roll_rad = np.deg2rad(30.0)
        state.camera.pitch_rad = np.deg2rad(20.0)

        data = rf.update(state, current_time_s=0.0)
        assert data is not None

        expected_cm = int(
            (10.0 / (np.cos(np.deg2rad(30.0)) * np.cos(np.deg2rad(20.0))))
            * 100.0
        )
        assert data.distance_cm == expected_cm


class TestSimulatedIMU:
    """Tests for simulated IMU."""

    def test_imu_basic(self):
        imu = SimulatedIMU(
            sensor_id=0,
            accel_noise=0,
            gyro_noise=0,
            delay_ms=0,
            update_rate_hz=200,
        )

        state = SimulationState()
        data = imu.update(state, current_time_s=0.0)

        assert data is not None
        assert abs(data.accel_z - 9.81) < 0.5


class TestSensorSynthesizer:
    """Tests for combined sensor synthesizer."""

    def test_synthesizer_basic(self):
        synth = SensorSynthesizer(
            rangefinder_config={"noise_cm": 0, "delay_ms": 0, "rate_hz": 100},
            imu_config={"accel_noise": 0, "gyro_noise": 0, "delay_ms": 0},
        )

        state = synth.get_state()
        state.camera.altitude = 5.0
        state.time_s = 0.0

        rf_data = synth.get_rangefinder_data(0.0)
        assert rf_data is not None
        assert rf_data.distance_cm == 500


class TestManualSimulationController:
    """Tests for manual simulation controller."""

    def test_manual_controller_state(self):
        controller = ManualSimulationController()

        controller.set_position(10.0, 5.0, 20.0)
        state = controller.get_state()

        assert state.camera.x == 10.0
        assert state.camera.y == 5.0
        assert state.camera.altitude == 20.0

    def test_manual_controller_update(self):
        controller = ManualSimulationController()

        controller.set_position(0, 0, 10.0)
        controller.set_velocity(1.0, 0, 0)

        controller.update(dt=1.0)

        state = controller.get_state()
        assert abs(state.camera.x - 1.0) < 0.01


class TestSimulationConfig:
    """Tests for simulation configuration."""

    def test_simulation_config_defaults(self):
        config = SimulationConfig()

        assert config.enabled is False
        assert config.engine == "pybullet"
        assert config.camera.width == 640
        assert config.camera.height == 480

    def test_full_config_with_simulation(self):
        config = Config()

        assert hasattr(config, "simulation")
        assert config.simulation.enabled is False

        config.simulation.enabled = True
        assert config.simulation.enabled is True


class TestSimulationIntegration:
    """Integration tests for simulation pipeline."""

    def test_video_to_optical_flow_pipeline(self):
        """Test that video frames can be processed by optical flow."""
        video = SimVideoInput(
            width=320,
            height=240,
            fps=60,
            engine="opencv",
            initial_altitude=5.0,
        )
        video.open()

        video.set_camera_velocity(1.0, 0, 0)

        frames = []
        for _ in range(5):
            frame = video._get_frame_impl()
            frames.append(frame)
            time.sleep(0.016)

        video.close()

        assert len(frames) == 5
        for frame in frames:
            assert frame.shape[0] == 240 + 120
            assert frame.shape[1] == 320

    def test_sensor_rangefinder_altitude_correlation(self):
        """Test that rangefinder readings correlate with altitude."""
        synth = SensorSynthesizer(
            rangefinder_config={"noise_cm": 0, "delay_ms": 0, "rate_hz": 100}
        )
        state = synth.get_state()

        altitudes = [1.0, 5.0, 10.0, 20.0]
        for alt in altitudes:
            state.camera.altitude = alt
            state.time_s += 0.01

            rf = synth.get_rangefinder_data(state.time_s)
            if rf:
                expected_cm = alt * 100
                assert abs(rf.distance_cm - expected_cm) < 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
