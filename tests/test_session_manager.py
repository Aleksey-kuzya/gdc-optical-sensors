"""Tests for session directory manager."""

import json
from pathlib import Path
import shutil
from unittest.mock import Mock

from GDCOpticalSensors.utils.session_manager import SessionDirectoryManager


def _create_session_dir(base: Path, name: str, size_bytes: int) -> Path:
    session = base / name
    session.mkdir(parents=True, exist_ok=True)
    payload = session / "blob.bin"
    payload.write_bytes(b"x" * size_bytes)
    return session


class TestSessionDirectoryManager:
    def test_creates_session_and_current_session_file(self, tmp_path):
        mgr = SessionDirectoryManager(
            base_directory=str(tmp_path),
            max_storage_size_mb=10,
        )

        assert mgr.session_directory.exists()
        assert mgr.session_directory.is_dir()
        assert (tmp_path / "current_session.json").exists()

        info = json.loads((tmp_path / "current_session.json").read_text())
        assert "session_directory" in info
        assert info["video_path"].endswith("video.mp4")
        assert info["log_path"].endswith("sensor_data.msgpack")

    def test_cleanup_removes_oldest_sessions_when_over_limit(self, tmp_path):
        old = _create_session_dir(tmp_path, "20200101-000000", 2048)
        _create_session_dir(tmp_path, "20200101-000001", 2048)

        mgr = SessionDirectoryManager(
            base_directory=str(tmp_path),
            max_storage_size_mb=0,
        )

        assert not old.exists()
        assert mgr.session_directory.exists()

    def test_get_all_sessions_skips_files(self, tmp_path):
        (tmp_path / "not-a-dir.txt").write_text("x")
        _create_session_dir(tmp_path, "20200101-000000", 10)
        mgr = SessionDirectoryManager(
            base_directory=str(tmp_path),
            max_storage_size_mb=10,
        )

        sessions = mgr._get_all_sessions()
        assert all(path.is_dir() for path, _, _ in sessions)

    def test_get_current_session_info_returns_empty_on_invalid_json(
        self, tmp_path, monkeypatch
    ):
        info_file = tmp_path / "current_session.json"
        info_file.write_text("{invalid json")
        fake_logger = Mock()
        monkeypatch.setattr(
            "GDCOpticalSensors.utils.session_manager.get_logger",
            lambda _name: fake_logger,
        )

        info = SessionDirectoryManager.get_current_session_info(str(tmp_path))

        assert info == {}
        fake_logger.error.assert_called_once()

    def test_get_session_info_contains_usage_fields(self, tmp_path):
        mgr = SessionDirectoryManager(
            base_directory=str(tmp_path),
            max_storage_size_mb=10,
        )
        info = mgr.get_session_info()

        assert "usage_percent" in info
        assert "total_sessions" in info
        assert "sessions" in info

    def test_get_session_info_with_zero_limit_returns_zero_usage(
        self, tmp_path
    ):
        mgr = SessionDirectoryManager(
            base_directory=str(tmp_path),
            max_storage_size_mb=0,
        )

        info = mgr.get_session_info()

        assert info["max_size_mb"] == 0
        assert info["usage_percent"] == 0.0

    def test_create_session_directory_adds_suffix_if_timestamp_exists(
        self, tmp_path, monkeypatch
    ):
        class FakeNow:
            def strftime(self, _fmt):
                return "20260101-000000"

            def isoformat(self):
                return "2026-01-01T00:00:00"

        class FakeDatetime:
            @staticmethod
            def now():
                return FakeNow()

            @staticmethod
            def fromtimestamp(ts):
                from datetime import datetime as _dt

                return _dt.fromtimestamp(ts)

        monkeypatch.setattr(
            "GDCOpticalSensors.utils.session_manager.datetime",
            FakeDatetime,
        )
        (tmp_path / "20260101-000000").mkdir()

        mgr = SessionDirectoryManager(
            base_directory=str(tmp_path),
            max_storage_size_mb=10,
        )

        assert mgr.session_directory.name.startswith("20260101-000000-")

    def test_write_session_info_logs_error_on_io_failure(
        self, tmp_path, monkeypatch
    ):
        mgr = SessionDirectoryManager(
            base_directory=str(tmp_path),
            max_storage_size_mb=10,
        )
        mgr.logger = Mock()
        monkeypatch.setattr(
            "builtins.open",
            Mock(side_effect=OSError("write fail")),
        )

        mgr._write_session_info()

        mgr.logger.error.assert_called()

    def test_cleanup_logs_error_when_rmtree_fails(self, tmp_path, monkeypatch):
        _create_session_dir(tmp_path, "20200101-000000", 2048)
        mgr = SessionDirectoryManager(
            base_directory=str(tmp_path),
            max_storage_size_mb=10,
        )
        mgr.max_storage_size_bytes = 0
        mgr.logger = Mock()
        monkeypatch.setattr(
            shutil,
            "rmtree",
            Mock(side_effect=OSError("cannot remove")),
        )

        mgr._cleanup_old_sessions()

        mgr.logger.error.assert_called()
