"""
MessagePack data writer for synchronized sensor data recording.
"""

import bisect
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
import threading
import time
from typing import Dict, Union

import msgpack

from GDCOpticalSensors.core.logger import get_logger
from GDCOpticalSensors.platforms.types.data import (
    GPSData,
    IMUData,
    OpticalFlowData,
    OpticalFlowMetricsData,
    PressureData,
)


@dataclass
class DataRecord:
    """Single data record with timestamp."""

    timestamp: int
    data: Union[
        IMUData,
        GPSData,
        PressureData,
        OpticalFlowMetricsData,
        OpticalFlowData,
    ]


class CircularBuffer:
    """Thread-safe circular buffer for data records."""

    def __init__(self, max_size: int = 1000):
        """Initialize circular buffer.

        Args:
            max_size: Maximum number of records to store.
        """
        self.max_size = max_size
        self._buffer = deque(maxlen=max_size)
        self._lock = threading.RLock()

    def add(self, record: DataRecord) -> None:
        """Add record to buffer.

        Args:
            record: Data record to add.
        """
        with self._lock:
            self._buffer.append(record)

    def find_closest(self, target_ts):
        """
        Find record in buffer, closest to the given timestamp.

        Args:
            buffer: list of tuples (timestamp, data) or simply timestamp
            target_ts: target timestamp (int or float)

        Returns:
            Closest record from buffer
        """
        with self._lock:
            if not self._buffer:
                return None

        timestamps = [b.timestamp for b in self._buffer]
        pos = bisect.bisect_left(timestamps, target_ts)

        # Граничные случаи
        if pos == 0:
            return self._buffer[0]
        if pos == len(self._buffer):
            return self._buffer[-1]

        before = self._buffer[pos - 1]
        after = self._buffer[pos]

        # Выбираем ближайший по модулю разницы
        before_diff = abs(before.timestamp - target_ts)
        after_diff = abs(after.timestamp - target_ts)

        return before if before_diff <= after_diff else after

    def clear(self) -> None:
        """Clear buffer."""
        with self._lock:
            self._buffer.clear()

    def size(self) -> int:
        """Get current buffer size."""
        with self._lock:
            return len(self._buffer)


class MessagePackDataWriter:
    """MessagePack data writer for synchronized sensor data."""

    def __init__(
        self,
        output_file: Union[str, Path],
        buffer_size: int = 1000,
        sync_tolerance_ms: int = 50,
        write_interval_s: float = 1.0,
    ):
        """Initialize MessagePack data writer.

        Args:
            output_file: Path to output MessagePack file.
            buffer_size: Size of circular buffers for each data type.
            sync_tolerance_ms: Maximum time difference for synchronization in
            milliseconds.
            write_interval_s: Interval between writes in seconds.
        """
        self.logger = get_logger("MessagePackDataWriter")
        self.output_file = Path(output_file)
        self.buffer_size = buffer_size
        self.sync_tolerance_ms = sync_tolerance_ms
        self.write_interval_s = write_interval_s

        # Initialize circular buffers
        self.imu_buffer = CircularBuffer(buffer_size)
        self.gps_buffer = CircularBuffer(buffer_size)
        self.pressure_buffer = CircularBuffer(buffer_size)
        self.optical_flow_buffer = CircularBuffer(buffer_size)
        self.optical_flow_buffer_upixel = CircularBuffer(buffer_size)

        # Statistics
        self.records_written = 0
        self.start_timestamp = None
        self.end_timestamp = None

        # Threading
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._write_thread = None

        self.logger.info(f"MessagePackDataWriter initialized: {output_file}")

    def add_imu_data(self, data: IMUData) -> None:
        """Add IMU data to buffer.

        Args:
            data: IMU data record.
        """
        record = DataRecord(timestamp=data.time_usec, data=data)
        self.imu_buffer.add(record)

    def add_gps_data(self, data: GPSData) -> None:
        """Add GPS data to buffer.

        Args:
            data: GPS data record.
        """
        record = DataRecord(timestamp=data.time_usec, data=data)
        self.gps_buffer.add(record)

    def add_pressure_data(self, data: PressureData) -> None:
        """Add pressure data to buffer.

        Args:
            data: Pressure data record.
        """
        record = DataRecord(timestamp=data.time_usec, data=data)
        self.pressure_buffer.add(record)

    def add_optical_flow_data(self, data: OpticalFlowMetricsData) -> None:
        """Add optical flow data to buffer.

        Args:
            data: Optical flow data record.
        """
        record = DataRecord(timestamp=data.time_usec, data=data)
        self.optical_flow_buffer.add(record)

    def add_optical_flow_data_upixel(self, data: OpticalFlowData) -> None:
        """Add optical flow data to buffer.

        Args:
            data: Optical flow data record.
        """
        record = DataRecord(timestamp=data.time_usec, data=data)
        self.optical_flow_buffer_upixel.add(record)

    def _find_synchronized_data(self, base_timestamp: int) -> Dict:
        """Find synchronized data for given timestamp.

        Args:
            base_timestamp: Base timestamp from optical flow.

        Returns:
            Dictionary with synchronized data.
        """
        imu_record = self.imu_buffer.find_closest(base_timestamp)
        gps_record = self.gps_buffer.find_closest(base_timestamp)
        pressure_record = self.pressure_buffer.find_closest(base_timestamp)
        optical_flow_record = self.optical_flow_buffer.find_closest(
            base_timestamp
        )
        optical_flow_record_upixel = (
            self.optical_flow_buffer_upixel.find_closest(base_timestamp)
        )

        # Create synchronized record
        record = {
            "timestamp": base_timestamp,
            "data_present": {
                "imu": imu_record is not None,
                "gps": gps_record is not None,
                "pressure": pressure_record is not None,
                "optical_flow": optical_flow_record is not None,
                "optical_flow_upixel": optical_flow_record_upixel is not None,
            },
        }

        # Add data if present
        if imu_record:
            record["imu"] = asdict(imu_record.data)

        if gps_record:
            record["gps"] = asdict(gps_record.data)

        if pressure_record:
            record["pressure"] = asdict(pressure_record.data)

        if optical_flow_record_upixel:
            of_data = asdict(optical_flow_record_upixel.data)
            record["optical_flow_upixel"] = of_data

        if optical_flow_record:
            of_data = asdict(optical_flow_record.data)
            # Convert numpy arrays to lists for MessagePack
            if "flow_points" in of_data and of_data["flow_points"] is not None:
                # flow_points is a 2D array, convert to list of [x, y] pairs
                flow_points_array = of_data["flow_points"]
                if hasattr(flow_points_array, "tolist"):
                    of_data["flow_points"] = flow_points_array.tolist()
                else:
                    of_data["flow_points"] = list(flow_points_array)

            if (
                "flow_vectors_x" in of_data
                and of_data["flow_vectors_x"] is not None
            ):
                flow_vectors_x_array = of_data["flow_vectors_x"]
                if hasattr(flow_vectors_x_array, "tolist"):
                    of_data["flow_vectors_x"] = flow_vectors_x_array.tolist()
                else:
                    of_data["flow_vectors_x"] = list(flow_vectors_x_array)

            if (
                "flow_vectors_y" in of_data
                and of_data["flow_vectors_y"] is not None
            ):
                flow_vectors_y_array = of_data["flow_vectors_y"]
                if hasattr(flow_vectors_y_array, "tolist"):
                    of_data["flow_vectors_y"] = flow_vectors_y_array.tolist()
                else:
                    of_data["flow_vectors_y"] = list(flow_vectors_y_array)

            record["optical_flow"] = of_data

        return record

    def _write_loop(self) -> None:
        """Main write loop running in separate thread."""
        self.logger.info("MessagePackDataWriter write loop started")

        while not self._stop_event.is_set():
            try:
                # Get all optical flow records (base timestamps)
                optical_flow_records = []
                with self.optical_flow_buffer._lock:
                    optical_flow_records = list(
                        self.optical_flow_buffer._buffer
                    )

                if not optical_flow_records:
                    time.sleep(0.1)
                    continue

                # Create records to write - для каждого optical_flow ищем
                # ближайшие данные
                records_to_write = []
                for record in optical_flow_records:
                    base_timestamp = record.timestamp
                    synchronized_record = self._find_synchronized_data(
                        base_timestamp
                    )
                    records_to_write.append(synchronized_record)

                # Write records to file
                with open(self.output_file, "ab") as f:
                    for record in records_to_write:
                        msgpack.pack(record, f)

                        # Update statistics
                        with self._lock:
                            self.records_written += 1
                            if self.start_timestamp is None:
                                self.start_timestamp = record["timestamp"]
                            self.end_timestamp = record["timestamp"]

                # Clear processed optical flow records
                self.optical_flow_buffer.clear()

                # Sleep for write interval
                time.sleep(self.write_interval_s)

            except Exception as e:
                self.logger.error(f"Error in write loop: {e}")
                time.sleep(1.0)

        self.logger.info("MessagePackDataWriter write loop stopped")

    def start(self) -> None:
        """Start MessagePack data writer."""
        if self._write_thread is not None and self._write_thread.is_alive():
            self.logger.warning("MessagePackDataWriter already started")
            return

        # Create output directory if it doesn't exist
        self.output_file.parent.mkdir(parents=True, exist_ok=True)

        # Start write thread
        self._stop_event.clear()
        self._write_thread = threading.Thread(
            target=self._write_loop, daemon=True
        )
        self._write_thread.start()

        self.logger.info("MessagePackDataWriter started")

    def stop(self) -> None:
        """Stop MessagePack data writer."""
        if self._write_thread is None or not self._write_thread.is_alive():
            self.logger.warning("MessagePackDataWriter not running")
            return

        # Signal stop
        self._stop_event.set()

        # Wait for thread to finish
        self._write_thread.join(timeout=5.0)

        self.logger.info("MessagePackDataWriter stopped")

    def get_statistics(self) -> Dict[str, Union[int, str]]:
        """Get writer statistics.

        Returns:
            Dictionary with statistics.
        """
        with self._lock:
            return {
                "records_written": self.records_written,
                "start_timestamp": self.start_timestamp,
                "end_timestamp": self.end_timestamp,
                "imu_buffer_size": self.imu_buffer.size(),
                "gps_buffer_size": self.gps_buffer.size(),
                "pressure_buffer_size": self.pressure_buffer.size(),
                "optical_flow_buffer_size": self.optical_flow_buffer.size(),
                "output_file": str(self.output_file),
                "is_running": self._write_thread is not None
                and self._write_thread.is_alive(),
            }
