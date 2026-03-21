"""
GDCOpticalSensors.config.manager

This module contains the configuration managers (async and sync).
"""

from abc import ABC, abstractmethod
import asyncio
import fcntl
from ipaddress import IPv4Address
import json
import os
import threading
import time
from typing import Any, Type

import aiofiles
from pydantic import BaseModel, ValidationError

from GDCOpticalSensors.core.logger import get_logger


DEFAULT_CONFIG_PATH = "/etc/gdc/GDCOpticalSensors/config.json"
CONFIG_PATH = os.environ.get("GDC_CONFIG_PATH", DEFAULT_CONFIG_PATH)

LOCK_TIMEOUT = 30.0  # seconds
LOCK_RETRY_DELAY = 0.1  # seconds


class BaseConfigManager(ABC):
    """Base config manager with common functionality."""

    _config: BaseModel | None = None
    _path: str = CONFIG_PATH

    @classmethod
    @abstractmethod
    def get_config_type(cls) -> Type[BaseModel]:
        """Get config type."""
        raise NotImplementedError("Not implemented")

    @staticmethod
    def _encode(obj):
        if isinstance(obj, IPv4Address):
            return str(obj)
        raise TypeError(f"Type {type(obj)} not serializable")

    @staticmethod
    def _update_nested_dict(target: dict, updates: dict):
        """Recursively update nested dictionary."""
        for key, value in updates.items():
            if (
                key in target
                and isinstance(target[key], dict)
                and isinstance(
                    value,
                    dict,
                )
            ):
                BaseConfigManager._update_nested_dict(target[key], value)
            else:
                target[key] = value


class AsyncConfigManager(BaseConfigManager):
    """Asynchronous config manager."""

    _lock = asyncio.Lock()

    @classmethod
    async def _ensure_dir(cls, path: str):
        """Ensure directory exists."""
        dir_path = os.path.dirname(path) or "."
        exists = await asyncio.to_thread(os.path.exists, dir_path)
        if exists:
            is_dir = await asyncio.to_thread(os.path.isdir, dir_path)
            if not is_dir:
                raise NotADirectoryError(
                    f"{dir_path} exists and is not a directory",
                )
        else:
            await asyncio.to_thread(os.makedirs, dir_path, True)

    @classmethod
    async def _acquire_file_lock(
        cls, lock_path: str, timeout: float = LOCK_TIMEOUT
    ) -> int:
        """Acquire exclusive file lock with timeout."""
        await cls._ensure_dir(lock_path)

        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                # Try to open lock file in exclusive mode
                fd = await asyncio.to_thread(
                    os.open, lock_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC
                )

                # Try to acquire exclusive lock (non-blocking)
                await asyncio.to_thread(
                    fcntl.flock, fd, fcntl.LOCK_EX | fcntl.LOCK_NB
                )

                # Write process info to lock file
                pid = os.getpid()
                await asyncio.to_thread(os.write, fd, f"{pid}\n".encode())
                await asyncio.to_thread(os.fsync, fd)

                return fd
            except (OSError, IOError) as e:
                if (
                    hasattr(e, "errno") and e.errno == 11
                ):  # EAGAIN - resource temporarily unavailable
                    # Lock is held by another process, wait and retry
                    await asyncio.sleep(LOCK_RETRY_DELAY)
                    continue
                else:
                    # Other error, close fd if opened and re-raise
                    try:
                        await asyncio.to_thread(os.close, fd)
                    except Exception:
                        pass
                    raise

        raise TimeoutError(
            f"Could not acquire file lock within {timeout} seconds"
        )

    @classmethod
    async def _release_file_lock(cls, fd: int, lock_path: str):
        """Release file lock and cleanup."""
        try:
            await asyncio.to_thread(fcntl.flock, fd, fcntl.LOCK_UN)
            await asyncio.to_thread(os.close, fd)
            # Remove lock file if it exists
            try:
                await asyncio.to_thread(os.unlink, lock_path)
            except FileNotFoundError:
                pass
        except Exception:
            # Best effort cleanup
            try:
                await asyncio.to_thread(os.close, fd)
            except Exception:
                pass

    @classmethod
    async def _save_unlocked(cls, path: str):
        """Save config without internal lock but with file lock."""
        lock_path = f"{path}.lock"
        fd = None

        try:
            # Acquire file lock for inter-process synchronization
            fd = await cls._acquire_file_lock(lock_path)

            await cls._ensure_dir(path)
            if cls._config is None:
                cls._config = cls.get_config_type()()

            payload = json.dumps(
                cls._config.model_dump(mode="json"),
                indent=4,
                ensure_ascii=False,
                default=cls._encode,
            )
            tmp_path = f"{path}.tmp"
            async with aiofiles.open(tmp_path, "w", encoding="utf-8") as f:
                await f.write(payload)
            await asyncio.to_thread(os.replace, tmp_path, path)
        finally:
            if fd is not None:
                await cls._release_file_lock(fd, lock_path)

    @classmethod
    async def save(cls, path: str | None = None):
        """Save config."""
        path = path or cls._path
        async with cls._lock:
            await cls._save_unlocked(path)

    @classmethod
    async def load(cls, path: str = CONFIG_PATH) -> BaseModel:
        """Load config."""
        logger = get_logger("ConfigManager")
        cfg_type = cls.get_config_type()

        async with cls._lock:
            cls._path = path
        exists = await asyncio.to_thread(os.path.exists, path)

        if not exists:
            logger.info("Config not found, creating default")
            async with cls._lock:
                cls._config = cfg_type()
                current_path = cls._path
            await cls._save_unlocked(current_path)
            logger.info("Config not found, creating default - success")
            async with cls._lock:
                return cls._config

        # Use file lock for reading to ensure consistency
        lock_path = f"{path}.lock"
        fd = None

        try:
            # Try to acquire shared lock for reading (with shorter timeout)
            fd = await cls._acquire_file_lock(lock_path, timeout=5.0)

            async with aiofiles.open(path, "r", encoding="utf-8") as f:
                raw = await f.read()
            data = json.loads(raw)

            async with cls._lock:
                cls._config = cfg_type.model_validate(data)
                normalized_dump = cls._config.model_dump(mode="json")

            try:
                need_resave = (
                    json.loads(
                        json.dumps(normalized_dump, default=cls._encode),
                    )
                    != data
                )
            except TypeError:
                need_resave = True

            if need_resave:
                # Release read lock and acquire write lock for saving
                await cls._release_file_lock(fd, lock_path)
                fd = None
                await cls._save_unlocked(path)
                logger.info("Config normalized and re-saved")

            async with cls._lock:
                logger.info("Config exists, loading - success")
                return cls._config
        finally:
            if fd is not None:
                await cls._release_file_lock(fd, lock_path)

    @classmethod
    async def get(cls) -> BaseModel:
        async with cls._lock:
            if cls._config is None:
                pass
        if cls._config is None:
            return await cls.load(cls._path)
        async with cls._lock:
            return cls._config

    @classmethod
    async def reload(cls) -> BaseModel:
        """Reload config."""
        return await cls.load(cls._path)

    @classmethod
    async def patch(
        cls,
        data: dict[str, Any],
        *,
        save: bool = True,
    ) -> BaseModel:
        """Patch config."""
        logger = get_logger("ConfigManager")
        cfg_type = cls.get_config_type()
        async with cls._lock:
            if cls._config is None:
                pass
        if cls._config is None:
            await cls.load(cls._path)

        async with cls._lock:
            try:
                current_data = cls._config.model_dump(mode="json")
                cls._update_nested_dict(current_data, data)
                new_config = cfg_type.model_validate(current_data)
            except ValidationError as e:
                logger.error("Config patch validation failed: %s", e)
                raise
            cls._config = new_config
            current_path = cls._path

        if save:
            await cls._save_unlocked(current_path)

        async with cls._lock:
            return cls._config

    @classmethod
    async def set(
        cls,
        path: str,
        value: Any,
        *,
        save: bool = True,
    ) -> BaseModel:
        """Set config value."""
        keys = path.split(".")
        nested: dict[str, Any] = value
        for key in reversed(keys):
            nested = {key: nested}
        return await cls.patch(nested, save=save)

    @classmethod
    async def update_from_env(cls, prefix: str = "GDC_") -> "BaseModel":
        """Update config from environment variables."""
        updates: dict[str, Any] = {}
        for k, v in os.environ.items():
            if not k.startswith(prefix):
                continue
            parts = [p.lower() for p in k[len(prefix) :].split("__") if p]
            if not parts:
                continue
            try:
                try:
                    parsed = json.loads(v)
                except json.JSONDecodeError:
                    if v.lower() in ("true", "false"):
                        parsed = v.lower() == "true"
                    elif v.isdigit():
                        parsed = int(v)
                    else:
                        parsed = v
                current = updates
                for i, key in enumerate(parts):
                    if i == len(parts) - 1:
                        current.setdefault(key, parsed)
                    else:
                        current = current.setdefault(key, {})
            except Exception:
                continue

        return await cls.patch(updates, save=True)


class SyncConfigManager(BaseConfigManager):
    """Synchronous config manager."""

    _lock = threading.Lock()

    @classmethod
    def _ensure_dir(cls, path: str):
        """Ensure directory exists."""
        dir_path = os.path.dirname(path) or "."
        if not os.path.exists(dir_path):
            os.makedirs(dir_path, exist_ok=True)
        elif not os.path.isdir(dir_path):
            raise NotADirectoryError(
                f"{dir_path} exists and is not a directory",
            )

    @classmethod
    def _acquire_file_lock(
        cls, lock_path: str, timeout: float = LOCK_TIMEOUT
    ) -> int:
        """Acquire exclusive file lock with timeout."""
        cls._ensure_dir(lock_path)

        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                # Try to open lock file in exclusive mode
                fd = os.open(lock_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC)

                # Try to acquire exclusive lock (non-blocking)
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

                # Write process info to lock file
                pid = os.getpid()
                os.write(fd, f"{pid}\n".encode())
                os.fsync(fd)

                return fd
            except (OSError, IOError) as e:
                if (
                    hasattr(e, "errno") and e.errno == 11
                ):  # EAGAIN - resource temporarily unavailable
                    # Lock is held by another process, wait and retry
                    time.sleep(LOCK_RETRY_DELAY)
                    continue
                else:
                    # Other error, close fd if opened and re-raise
                    try:
                        os.close(fd)
                    except Exception:
                        pass
                    raise

        raise TimeoutError(
            f"Could not acquire file lock within {timeout} seconds"
        )

    @classmethod
    def _release_file_lock(cls, fd: int, lock_path: str):
        """Release file lock and cleanup."""
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
            # Remove lock file if it exists
            try:
                os.unlink(lock_path)
            except FileNotFoundError:
                pass
        except Exception:
            # Best effort cleanup
            try:
                os.close(fd)
            except Exception:
                pass

    @classmethod
    def _save_unlocked(cls, path: str):
        """Save config without internal lock but with file lock."""
        lock_path = f"{path}.lock"
        fd = None

        try:
            # Acquire file lock for inter-process synchronization
            fd = cls._acquire_file_lock(lock_path)

            cls._ensure_dir(path)
            if cls._config is None:
                cls._config = cls.get_config_type()()

            payload = json.dumps(
                cls._config.model_dump(mode="json"),
                indent=4,
                ensure_ascii=False,
                default=cls._encode,
            )
            tmp_path = f"{path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(tmp_path, path)
        finally:
            if fd is not None:
                cls._release_file_lock(fd, lock_path)

    @classmethod
    def save(cls, path: str | None = None):
        """Save config."""
        path = path or cls._path
        with cls._lock:
            cls._save_unlocked(path)

    @classmethod
    def load(cls, path: str = CONFIG_PATH) -> BaseModel:
        """Load config."""
        logger = get_logger("ConfigManager")
        cfg_type = cls.get_config_type()

        with cls._lock:
            cls._path = path
        exists = os.path.exists(path)

        if not exists:
            logger.info("Config not found, creating default")
            with cls._lock:
                cls._config = cfg_type()
                current_path = cls._path
            cls._save_unlocked(current_path)
            logger.info("Config not found, creating default - success")
            with cls._lock:
                return cls._config

        # Use file lock for reading to ensure consistency
        lock_path = f"{path}.lock"
        fd = None

        try:
            # Try to acquire shared lock for reading (with shorter timeout)
            fd = cls._acquire_file_lock(lock_path, timeout=5.0)

            with open(path, "r", encoding="utf-8") as f:
                raw = f.read()
            data = json.loads(raw)

            with cls._lock:
                cls._config = cfg_type.model_validate(data)
                normalized_dump = cls._config.model_dump(mode="json")

            try:
                need_resave = (
                    json.loads(
                        json.dumps(normalized_dump, default=cls._encode),
                    )
                    != data
                )
            except TypeError:
                need_resave = True

            if need_resave:
                # Release read lock and acquire write lock for saving
                cls._release_file_lock(fd, lock_path)
                fd = None
                cls._save_unlocked(path)
                logger.info("Config normalized and re-saved")

            with cls._lock:
                logger.info("Config exists, loading - success")
                return cls._config
        finally:
            if fd is not None:
                cls._release_file_lock(fd, lock_path)

    @classmethod
    def get(cls) -> BaseModel:
        with cls._lock:
            if cls._config is None:
                pass
        if cls._config is None:
            return cls.load(cls._path)
        with cls._lock:
            return cls._config

    @classmethod
    def reload(cls) -> BaseModel:
        """Reload config."""
        return cls.load(cls._path)

    @classmethod
    def patch(
        cls,
        data: dict[str, Any],
        *,
        save: bool = True,
    ) -> BaseModel:
        """Patch config."""
        logger = get_logger("ConfigManager")
        cfg_type = cls.get_config_type()
        with cls._lock:
            if cls._config is None:
                pass
        if cls._config is None:
            cls.load(cls._path)

        with cls._lock:
            try:
                current_data = cls._config.model_dump(mode="json")
                cls._update_nested_dict(current_data, data)
                new_config = cfg_type.model_validate(current_data)
            except ValidationError as e:
                logger.error("Config patch validation failed: %s", e)
                raise
            cls._config = new_config
            current_path = cls._path

        if save:
            cls._save_unlocked(current_path)

        with cls._lock:
            return cls._config

    @classmethod
    def set(
        cls,
        path: str,
        value: Any,
        *,
        save: bool = True,
    ) -> BaseModel:
        """Set config value."""
        keys = path.split(".")
        nested: dict[str, Any] = value
        for key in reversed(keys):
            nested = {key: nested}
        return cls.patch(nested, save=save)

    @classmethod
    def update_from_env(cls, prefix: str = "GDC_") -> "BaseModel":
        """Update config from environment variables."""
        updates: dict[str, Any] = {}
        for k, v in os.environ.items():
            if not k.startswith(prefix):
                continue
            parts = [p.lower() for p in k[len(prefix) :].split("__") if p]
            if not parts:
                continue
            try:
                try:
                    parsed = json.loads(v)
                except json.JSONDecodeError:
                    if v.lower() in ("true", "false"):
                        parsed = v.lower() == "true"
                    elif v.isdigit():
                        parsed = int(v)
                    else:
                        parsed = v
                current = updates
                for i, key in enumerate(parts):
                    if i == len(parts) - 1:
                        current.setdefault(key, parsed)
                    else:
                        current = current.setdefault(key, {})
            except Exception:
                continue

        return cls.patch(updates, save=True)


# Backward compatibility alias
ConfigManager = AsyncConfigManager
