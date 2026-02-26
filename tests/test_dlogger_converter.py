"""Tests for MessagePack to JSON converter."""

import json
from pathlib import Path
import sys
from unittest.mock import Mock

import msgpack
import pytest

from GDCOpticalSensors.utils import (
    dlogger_to_json_converter as converter_module,
)
from GDCOpticalSensors.utils.dlogger_to_json_converter import (
    MessagePackToJsonConverter,
)


def _write_msgpack(path: Path, records: list[dict]) -> None:
    with open(path, "wb") as f:
        for rec in records:
            msgpack.pack(rec, f)


def _sample_records() -> list[dict]:
    return [
        {
            "timestamp": 100,
            "data_present": {
                "imu": True,
                "gps": False,
                "pressure": True,
                "optical_flow": False,
                "optical_flow_upixel": False,
            },
            "imu": {"ax": 1},
            "pressure": {"p": 10},
        },
        {
            "timestamp": 200,
            "data_present": {
                "imu": False,
                "gps": True,
                "pressure": False,
                "optical_flow": True,
                "optical_flow_upixel": True,
            },
            "gps": {"lat": 1.0},
            "optical_flow": {"x": 2},
            "optical_flow_upixel": {"x": 3},
        },
    ]


class TestMessagePackToJsonConverter:
    def test_convert_file_writes_json_and_respects_max_records(self, tmp_path):
        input_path = tmp_path / "in.msgpack"
        output_path = tmp_path / "out" / "data.json"
        _write_msgpack(input_path, _sample_records())
        conv = MessagePackToJsonConverter()

        result = conv.convert_file(input_path, output_path, max_records=1)

        assert result["records_processed"] == 1
        data = json.loads(output_path.read_text(encoding="utf-8"))
        assert data["conversion_info"]["total_records"] == 1
        assert len(data["records"]) == 1

    def test_convert_file_raises_for_missing_input(self, tmp_path):
        conv = MessagePackToJsonConverter()
        with pytest.raises(FileNotFoundError):
            conv.convert_file(
                tmp_path / "missing.msgpack",
                tmp_path / "out.json",
            )

    def test_convert_to_arrays_groups_present_data(self, tmp_path):
        input_path = tmp_path / "in.msgpack"
        output_path = tmp_path / "arrays.json"
        _write_msgpack(input_path, _sample_records())
        conv = MessagePackToJsonConverter()

        result = conv.convert_to_arrays(input_path, output_path)

        assert result["records_processed"] == 2
        data = json.loads(output_path.read_text(encoding="utf-8"))
        assert data["timestamps"] == [100, 200]
        assert len(data["imu_data"]) == 1
        assert len(data["gps_data"]) == 1
        assert len(data["pressure_data"]) == 1
        assert len(data["optical_flow_data"]) == 1

    def test_get_file_info_returns_count_and_time_bounds(self, tmp_path):
        input_path = tmp_path / "in.msgpack"
        _write_msgpack(input_path, _sample_records())
        conv = MessagePackToJsonConverter()

        info = conv.get_file_info(input_path)

        assert info["record_count"] == 2
        assert info["start_timestamp"] == 100
        assert info["end_timestamp"] == 200
        assert info["file_size_bytes"] > 0

    def test_convert_file_logs_progress_each_1000_records(self, tmp_path):
        input_path = tmp_path / "in.msgpack"
        output_path = tmp_path / "out.json"
        records = [{"timestamp": i, "data_present": {}} for i in range(1000)]
        _write_msgpack(input_path, records)
        conv = MessagePackToJsonConverter()
        conv.logger = Mock()

        conv.convert_file(input_path, output_path)

        conv.logger.info.assert_any_call("Processed 1000 records")

    def test_convert_to_arrays_raises_for_missing_input(self, tmp_path):
        conv = MessagePackToJsonConverter()
        with pytest.raises(FileNotFoundError):
            conv.convert_to_arrays(
                tmp_path / "missing.msgpack",
                tmp_path / "out.json",
            )


class TestConverterCliMain:
    def test_main_info_mode_returns_zero(self, tmp_path, monkeypatch):
        input_path = tmp_path / "in.msgpack"
        _write_msgpack(input_path, _sample_records())
        output_path = tmp_path / "dummy.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                str(input_path),
                str(output_path),
                "--info",
            ],
        )

        rc = converter_module.main()

        assert rc == 0

    def test_main_returns_one_on_error(self, tmp_path, monkeypatch):
        missing = tmp_path / "missing.msgpack"
        output_path = tmp_path / "dummy.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                str(missing),
                str(output_path),
                "--info",
            ],
        )

        rc = converter_module.main()

        assert rc == 1

    def test_main_arrays_mode_returns_zero(self, tmp_path, monkeypatch):
        input_path = tmp_path / "in.msgpack"
        _write_msgpack(input_path, _sample_records())
        output_path = tmp_path / "arrays.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                str(input_path),
                str(output_path),
                "--arrays",
            ],
        )

        rc = converter_module.main()
        assert rc == 0

    def test_main_default_convert_file_mode_returns_zero(
        self, tmp_path, monkeypatch
    ):
        input_path = tmp_path / "in.msgpack"
        _write_msgpack(input_path, _sample_records())
        output_path = tmp_path / "out.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                str(input_path),
                str(output_path),
            ],
        )

        rc = converter_module.main()
        assert rc == 0
