"""
GDCOpticalSensors.platforms.video.recording_manager

This module contains utilities for managing video recording files with circular
storage.
"""

from datetime import datetime
from pathlib import Path
from typing import List, Tuple

from GDCOpticalSensors.core.logger import get_logger


class VideoRecordingManager:
    """Manages video recording files with circular storage."""

    def __init__(
        self,
        output_directory: str,
        max_storage_size_mb: int,
        file_name_prefix: str,
    ):
        """Initialize the video recording manager.

        Args:
            output_directory: Directory where video files are stored
            max_storage_size_mb: Maximum storage size in MB
            file_name_prefix: Prefix for video file names
        """
        self.logger = get_logger("VideoRecordingManager")
        self.output_directory = Path(output_directory)
        self.max_storage_size_mb = max_storage_size_mb
        self.file_name_prefix = file_name_prefix
        self.max_storage_size_bytes = max_storage_size_mb * 1024 * 1024

        # Ensure output directory exists
        self.output_directory.mkdir(parents=True, exist_ok=True)

    def generate_filename(self) -> str:
        """Generate a filename with timestamp.

        Returns:
            str: Generated filename in format YYYYMMDD-HHMMSS-prefix.mp4
        """
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return f"{timestamp}-{self.file_name_prefix}.mp4"

    def get_file_path(self, filename: str) -> Path:
        """Get full path for a filename.

        Args:
            filename: Name of the file

        Returns:
            Path: Full path to the file
        """
        return self.output_directory / filename

    def get_recording_files(self) -> List[Tuple[Path, float, datetime]]:
        """Get all recording files with their sizes and modification times.

        Returns:
            List of tuples: (file_path, size_bytes, modification_time)
        """
        files = []
        for file_path in self.output_directory.glob("*.mp4"):
            try:
                stat = file_path.stat()
                files.append(
                    (
                        file_path,
                        stat.st_size,
                        datetime.fromtimestamp(stat.st_mtime),
                    )
                )
            except OSError as e:
                self.logger.warning(f"Could not stat file {file_path}: {e}")
                continue

        # Sort by modification time (oldest first)
        files.sort(key=lambda x: x[2])
        return files

    def get_total_storage_size(self) -> int:
        """Get total size of all recording files in bytes.

        Returns:
            int: Total size in bytes
        """
        total_size = 0
        for file_path in self.output_directory.glob(
            f"*-{self.file_name_prefix}.mp4"
        ):
            try:
                total_size += file_path.stat().st_size
            except OSError as e:
                self.logger.warning(
                    f"Could not get size of file {file_path}: {e}"
                )
                continue
        return total_size

    def cleanup_old_files(self) -> None:
        """Remove oldest files to stay within storage limit."""
        files = self.get_recording_files()
        current_size = sum(size for _, size, _ in files)

        while current_size > self.max_storage_size_bytes and files:
            file_path, size, _ = files.pop(0)
            try:
                self.logger.info(f"Removing old recording file: {file_path}")
                file_path.unlink()
                current_size -= size
            except OSError as e:
                self.logger.error(f"Failed to remove file {file_path}: {e}")

    def prepare_new_recording(self) -> str:
        """Prepare for a new recording by cleaning up old files and generating
        filename.

        Returns:
            str: Filename for the new recording
        """
        # Clean up old files if needed
        self.cleanup_old_files()

        # Generate new filename
        filename = self.generate_filename()
        file_path = self.get_file_path(filename)

        # Ensure the file doesn't already exist (very unlikely with timestamp)
        counter = 1
        while file_path.exists():
            base_name = filename.rsplit(".", 1)[0]
            filename = f"{base_name}-{counter}.mp4"
            file_path = self.get_file_path(filename)
            counter += 1

        self.logger.info(f"Prepared new recording file: {file_path}")
        return str(file_path)

    def get_storage_info(self) -> dict:
        """Get information about current storage usage.

        Returns:
            dict: Storage information including total size, file count, etc.
        """
        files = self.get_recording_files()
        total_size = sum(size for _, size, _ in files)
        total_size_mb = total_size / (1024 * 1024)

        return {
            "total_files": len(files),
            "total_size_bytes": total_size,
            "total_size_mb": round(total_size_mb, 2),
            "max_size_mb": self.max_storage_size_mb,
            "usage_percent": round(
                (total_size_mb / self.max_storage_size_mb) * 100, 2
            ),
            "files": [
                {
                    "name": file_path.name,
                    "size_mb": round(size / (1024 * 1024), 2),
                    "modified": mod_time.isoformat(),
                }
                for file_path, size, mod_time in files
            ],
        }
