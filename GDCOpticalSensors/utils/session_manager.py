"""
GDCOpticalSensors.platforms.video.session_manager

This module contains utilities for managing session directories with video and
log files.
"""

from datetime import datetime
import json
from pathlib import Path
from typing import List, Optional, Tuple

from GDCOpticalSensors.core.logger import get_logger


class SessionDirectoryManager:
    """Manages session directories containing both video and log files."""

    def __init__(
        self,
        base_directory: str,
        max_storage_size_mb: int,
    ):
        """Initialize the session directory manager.

        Args:
            base_directory: Base directory where session directories are stored
            max_storage_size_mb: Maximum storage size in MB for all sessions
        """
        self.logger = get_logger("SessionDirectoryManager")
        self.base_directory = Path(base_directory)
        self.max_storage_size_mb = max_storage_size_mb
        self.max_storage_size_bytes = max_storage_size_mb * 1024 * 1024

        # Ensure base directory exists
        self.base_directory.mkdir(parents=True, exist_ok=True)

        # Create new session directory
        self.session_directory = self._create_session_directory()
        self.logger.info(
            f"Created session directory: {self.session_directory}"
        )

        # Write session info to file
        self._write_session_info()

    def _create_session_directory(self) -> Path:
        """Create a new session directory with timestamp.

        Returns:
            Path: Path to the created session directory
        """
        # Generate timestamp-based directory name
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        session_dir = self.base_directory / timestamp

        # Ensure the directory doesn't already exist (very unlikely with
        # timestamp)
        counter = 1
        original_session_dir = session_dir
        while session_dir.exists():
            session_dir = (
                original_session_dir.parent / f"{timestamp}-{counter}"
            )
            counter += 1

        # Clean up old sessions before creating new one
        self._cleanup_old_sessions()

        # Create the session directory
        session_dir.mkdir(parents=True, exist_ok=True)
        return session_dir

    def _write_session_info(self) -> None:
        """Write current session information to a JSON file."""
        session_info = {
            "session_directory": str(self.session_directory),
            "video_path": self.get_video_path(),
            "log_path": self.get_log_path(),
            "created_at": datetime.now().isoformat(),
        }

        session_info_file = self.base_directory / "current_session.json"
        try:
            with open(session_info_file, "w") as f:
                json.dump(session_info, f, indent=2)
            self.logger.info(f"Session info written to: {session_info_file}")
        except Exception as e:
            self.logger.error(f"Failed to write session info: {e}")

    def _get_all_sessions(self) -> List[Tuple[Path, int, datetime]]:
        """Get all session directories with their sizes and modification times.

        Returns:
            List of tuples: (session_path, size_bytes, modification_time)
        """
        sessions = self._scan_sessions(self.base_directory)
        return sessions

    @staticmethod
    def _scan_sessions(
        base_directory: Path,
    ) -> List[Tuple[Path, int, datetime]]:
        sessions = []
        for session_path in base_directory.iterdir():
            if not session_path.is_dir():
                continue

            try:
                # Calculate total size of session directory
                total_size = 0
                for file_path in session_path.rglob("*"):
                    if file_path.is_file():
                        total_size += file_path.stat().st_size

                # Get modification time of the directory
                mod_time = datetime.fromtimestamp(session_path.stat().st_mtime)
                sessions.append((session_path, total_size, mod_time))
            except OSError as e:
                self.logger.warning(
                    f"Could not stat session directory {session_path}: {e}"
                )
                continue

        # Sort by modification time (oldest first)
        sessions.sort(key=lambda x: x[2])
        return sessions

    @staticmethod
    def cleanup_storage(
        base_directory: str,
        max_storage_size_mb: int,
        exclude_dirs: Optional[List[str]] = None,
    ) -> dict:
        """Cleanup old session directories to fit storage limit.

        This method can be called online during recording (e.g. before
        opening a new chunk file).
        """
        logger = get_logger("SessionDirectoryManager")
        base_path = Path(base_directory)
        if not base_path.exists():
            return {
                "removed_count": 0,
                "removed_bytes": 0,
                "total_size_bytes": 0,
                "max_size_bytes": max_storage_size_mb * 1024 * 1024,
            }

        max_storage_size_bytes = max_storage_size_mb * 1024 * 1024
        excluded = {str(Path(p).resolve()) for p in (exclude_dirs or [])}
        sessions = SessionDirectoryManager._scan_sessions(base_path)
        current_size = sum(size for _, size, _ in sessions)
        removed_count = 0
        removed_bytes = 0

        for session_path, size, _ in sessions:
            if current_size <= max_storage_size_bytes:
                break
            if str(session_path.resolve()) in excluded:
                continue
            try:
                import shutil

                logger.info(
                    f"Online cleanup removing session directory: {session_path}"
                )
                shutil.rmtree(session_path)
                current_size -= size
                removed_count += 1
                removed_bytes += size
            except OSError as e:
                logger.error(
                    f"Failed to remove session directory {session_path}: {e}"
                )

        return {
            "removed_count": removed_count,
            "removed_bytes": removed_bytes,
            "total_size_bytes": max(current_size, 0),
            "max_size_bytes": max_storage_size_bytes,
        }

    def _cleanup_old_sessions(self) -> None:
        """Remove oldest session directories to stay within storage limit."""
        sessions = self._get_all_sessions()
        current_size = sum(size for _, size, _ in sessions)

        while current_size > self.max_storage_size_bytes and sessions:
            session_path, size, _ = sessions.pop(0)
            try:
                self.logger.info(
                    f"Removing old session directory: {session_path}"
                )
                # Remove entire directory with all contents
                import shutil

                shutil.rmtree(session_path)
                current_size -= size
            except OSError as e:
                self.logger.error(
                    f"Failed to remove session directory {session_path}: {e}"
                )

    def get_video_path(self) -> str:
        """Get path to the video file in current session.

        Returns:
            str: Path to the video file
        """
        video_path = self.session_directory / "video.mp4"
        return str(video_path)

    def get_log_path(self) -> str:
        """Get path to the log file in current session.

        Returns:
            str: Path to the log file
        """
        log_path = self.session_directory / "sensor_data.msgpack"
        return str(log_path)

    def get_session_info(self) -> dict:
        """Get information about current session and storage usage.

        Returns:
            dict: Session information including paths, storage usage, etc.
        """
        sessions = self._get_all_sessions()
        total_size = sum(size for _, size, _ in sessions)
        total_size_mb = total_size / (1024 * 1024)
        usage_percent = 0.0
        if self.max_storage_size_mb > 0:
            usage_percent = round(
                (total_size_mb / self.max_storage_size_mb) * 100, 2
            )

        return {
            "session_directory": str(self.session_directory),
            "video_path": self.get_video_path(),
            "log_path": self.get_log_path(),
            "total_sessions": len(sessions),
            "total_size_bytes": total_size,
            "total_size_mb": round(total_size_mb, 2),
            "max_size_mb": self.max_storage_size_mb,
            "usage_percent": usage_percent,
            "sessions": [
                {
                    "name": session_path.name,
                    "size_mb": round(size / (1024 * 1024), 2),
                    "modified": mod_time.isoformat(),
                }
                for session_path, size, mod_time in sessions
            ],
        }

    @staticmethod
    def get_current_session_info(base_directory: str) -> dict:
        """Get current session information from file.

        Args:
            base_directory: Base directory where session info file is stored

        Returns:
            dict: Session information or empty dict if file doesn't exist
        """
        session_info_file = Path(base_directory) / "current_session.json"
        try:
            if session_info_file.exists():
                with open(session_info_file, "r") as f:
                    return json.load(f)
        except Exception as e:
            logger = get_logger("SessionDirectoryManager")
            logger.error(f"Failed to read session info: {e}")
        return {}
