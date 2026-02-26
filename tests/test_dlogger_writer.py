"""Tests for MessagePack data writer and circular buffers."""

from unittest.mock import Mock, patch

import numpy as np

from GDCOpticalSensors.platforms.types.data import (
    GPSData,
    IMUData,
    OpticalFlowData,
    OpticalFlowMetricsData,
    PressureData,
)
from GDCOpticalSensors.utils.dlogger_writer import (
    CircularBuffer,
    DataRecord,
    MessagePackDataWriter,
)


def _imu(ts: int = 100) -> IMUData:
    return IMUData(
        time_usec=ts,
        sensor_id=1,
        accel_x=1.0,
        accel_y=2.0,
        accel_z=3.0,
        gyro_x=4.0,
        gyro_y=5.0,
        gyro_z=6.0,
        mag_x=7.0,
        mag_y=8.0,
        mag_z=9.0,
        temperature=10.0,
    )


def _gps(ts: int = 100) -> GPSData:
    return GPSData(
        time_usec=ts,
        sensor_id=1,
        lat=1.1,
        lon=2.2,
        alt=3.3,
        satellites_visible=10,
        fix_type=3,
        eph=0.5,
    )


def _pressure(ts: int = 100) -> PressureData:
    return PressureData(
        time_usec=ts,
        sensor_id=1,
        press_abs=1000.0,
        press_diff=0.1,
        temperature=20.0,
    )


def _of_metrics(ts: int = 100) -> OpticalFlowMetricsData:
    return OpticalFlowMetricsData(
        time_usec=ts,
        roll_vector=0.1,
        pitch_vector=0.2,
        flow_points=np.array([[1, 2], [3, 4]], dtype=np.float32),
        flow_vectors_x=np.array([1.0, 2.0], dtype=np.float32),
        flow_vectors_y=np.array([3.0, 4.0], dtype=np.float32),
        dt_s=0.01,
        quality=90,
        mode="ok",
        tracked_features_count=2,
        consecutive_failures=0,
    )


def _of_upixel(ts: int = 100) -> OpticalFlowData:
    return OpticalFlowData(
        time_usec=ts,
        sensor_id=1,
        flow_x=1,
        flow_y=2,
        flow_comp_m_x=0,
        flow_comp_m_y=0,
        ground_distance=0.0,
        quality=80,
    )


class TestCircularBuffer:
    def test_add_size_clear(self):
        buf = CircularBuffer(max_size=3)
        buf.add(DataRecord(timestamp=1, data=_imu(1)))
        buf.add(DataRecord(timestamp=2, data=_imu(2)))
        assert buf.size() == 2
        buf.clear()
        assert buf.size() == 0

    def test_find_closest_handles_edges_and_middle(self):
        buf = CircularBuffer(max_size=10)
        buf.add(DataRecord(timestamp=10, data=_imu(10)))
        buf.add(DataRecord(timestamp=20, data=_imu(20)))
        buf.add(DataRecord(timestamp=30, data=_imu(30)))

        assert buf.find_closest(1).timestamp == 10
        assert buf.find_closest(99).timestamp == 30
        assert buf.find_closest(21).timestamp == 20
        assert buf.find_closest(25).timestamp == 20

    def test_find_closest_returns_none_for_empty(self):
        buf = CircularBuffer()
        assert buf.find_closest(10) is None


class TestMessagePackDataWriter:
    def test_add_methods_push_to_corresponding_buffers(self, tmp_path):
        writer = MessagePackDataWriter(output_file=tmp_path / "data.msgpack")

        writer.add_imu_data(_imu(101))
        writer.add_gps_data(_gps(102))
        writer.add_pressure_data(_pressure(103))
        writer.add_optical_flow_data(_of_metrics(104))
        writer.add_optical_flow_data_upixel(_of_upixel(105))

        assert writer.imu_buffer.size() == 1
        assert writer.gps_buffer.size() == 1
        assert writer.pressure_buffer.size() == 1
        assert writer.optical_flow_buffer.size() == 1
        assert writer.optical_flow_buffer_upixel.size() == 1

    def test_find_synchronized_data_builds_serializable_record(self, tmp_path):
        writer = MessagePackDataWriter(output_file=tmp_path / "data.msgpack")
        writer.add_imu_data(_imu(100))
        writer.add_gps_data(_gps(100))
        writer.add_pressure_data(_pressure(100))
        writer.add_optical_flow_data(_of_metrics(100))
        writer.add_optical_flow_data_upixel(_of_upixel(100))

        out = writer._find_synchronized_data(base_timestamp=100)

        assert out["timestamp"] == 100
        assert out["data_present"]["imu"] is True
        assert out["data_present"]["gps"] is True
        assert out["data_present"]["pressure"] is True
        assert out["data_present"]["optical_flow"] is True
        assert out["data_present"]["optical_flow_upixel"] is True
        assert isinstance(out["optical_flow"]["flow_points"], list)
        assert isinstance(out["optical_flow"]["flow_vectors_x"], list)
        assert isinstance(out["optical_flow"]["flow_vectors_y"], list)

    def test_find_synchronized_data_handles_non_numpy_vectors(self, tmp_path):
        writer = MessagePackDataWriter(output_file=tmp_path / "data.msgpack")
        metrics = _of_metrics(100)
        metrics.flow_points = ((1, 2), (3, 4))
        metrics.flow_vectors_x = (1.0, 2.0)
        metrics.flow_vectors_y = (3.0, 4.0)
        writer.add_optical_flow_data(metrics)

        out = writer._find_synchronized_data(base_timestamp=100)

        assert out["optical_flow"]["flow_points"] == [(1, 2), (3, 4)]
        assert out["optical_flow"]["flow_vectors_x"] == [1.0, 2.0]
        assert out["optical_flow"]["flow_vectors_y"] == [3.0, 4.0]

    def test_write_loop_writes_records_and_updates_stats(
        self, tmp_path, monkeypatch
    ):
        writer = MessagePackDataWriter(
            output_file=tmp_path / "data.msgpack",
            write_interval_s=0.01,
        )
        writer.logger = Mock()
        writer.add_optical_flow_data(_of_metrics(123))

        def fake_sleep(seconds):
            _ = seconds
            writer._stop_event.set()

        monkeypatch.setattr(
            "GDCOpticalSensors.utils.dlogger_writer.time.sleep",
            fake_sleep,
        )
        writer._write_loop()

        assert writer.records_written == 1
        assert writer.start_timestamp == 123
        assert writer.end_timestamp == 123
        assert writer.optical_flow_buffer.size() == 0
        assert writer.output_file.exists()

    def test_write_loop_logs_error_on_exception(self, tmp_path, monkeypatch):
        writer = MessagePackDataWriter(output_file=tmp_path / "data.msgpack")
        writer.logger = Mock()
        writer.add_optical_flow_data(_of_metrics(100))
        writer._find_synchronized_data = Mock(side_effect=RuntimeError("boom"))

        def fake_sleep(seconds):
            _ = seconds
            writer._stop_event.set()

        monkeypatch.setattr(
            "GDCOpticalSensors.utils.dlogger_writer.time.sleep",
            fake_sleep,
        )

        writer._write_loop()

        writer.logger.error.assert_called()

    def test_write_loop_waits_when_no_optical_flow_records(
        self, tmp_path, monkeypatch
    ):
        writer = MessagePackDataWriter(output_file=tmp_path / "data.msgpack")
        writer.logger = Mock()
        calls = {"sleep": 0}

        def fake_sleep(seconds):
            calls["sleep"] += 1
            _ = seconds
            writer._stop_event.set()

        monkeypatch.setattr(
            "GDCOpticalSensors.utils.dlogger_writer.time.sleep",
            fake_sleep,
        )

        writer._write_loop()

        assert calls["sleep"] >= 1
        assert writer.records_written == 0

    def test_start_stop_and_get_statistics(self, tmp_path):
        writer = MessagePackDataWriter(
            output_file=tmp_path / "out" / "data.msgpack"
        )
        writer.logger = Mock()

        fake_thread = Mock()
        fake_thread.is_alive.return_value = True
        with patch(
            "GDCOpticalSensors.utils.dlogger_writer.threading.Thread",
            return_value=fake_thread,
        ):
            writer.start()

        assert writer.output_file.parent.exists()
        fake_thread.start.assert_called_once()
        stats = writer.get_statistics()
        assert stats["is_running"] is True
        assert stats["output_file"].endswith("data.msgpack")

        writer.stop()
        fake_thread.join.assert_called_once_with(timeout=5.0)

    def test_start_when_already_running_and_stop_when_not_running(
        self, tmp_path
    ):
        writer = MessagePackDataWriter(output_file=tmp_path / "data.msgpack")
        writer.logger = Mock()

        running_thread = Mock()
        running_thread.is_alive.return_value = True
        writer._write_thread = running_thread
        writer.start()
        writer.logger.warning.assert_called_with(
            "MessagePackDataWriter already started"
        )

        writer2 = MessagePackDataWriter(output_file=tmp_path / "data2.msgpack")
        writer2.logger = Mock()
        writer2._write_thread = None
        writer2.stop()
        writer2.logger.warning.assert_called_with(
            "MessagePackDataWriter not running"
        )
