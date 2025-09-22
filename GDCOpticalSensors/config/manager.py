"""
GDCOpticalSensors.config.base

This module contains the base configuration manager.
"""

from abc import ABC, abstractmethod
import asyncio
from ipaddress import IPv4Address
import json
import os
from typing import Any, Type

import aiofiles
from pydantic import BaseModel, ValidationError

from GDCOpticalSensors.core.logger import get_logger


CONFIG_PATH = "/etc/gdc/GDCOpticalSensors/config.json"


class ConfigManager(ABC):
    """Config manager."""

    _config: BaseModel | None = None
    _path: str = CONFIG_PATH
    _lock = asyncio.Lock()

    @classmethod
    @abstractmethod
    def get_config_type(cls) -> Type[BaseModel]:
        """Get config."""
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
                ConfigManager._update_nested_dict(target[key], value)
            else:
                target[key] = value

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
    async def _save_unlocked(cls, path: str):
        """Save config without lock."""
        await cls._ensure_dir(path)
        if cls._config is None:
            cls._config = cls.get_config_type()()

        payload = json.dumps(
            cls._config.model_dump(),
            indent=4,
            ensure_ascii=False,
            default=cls._encode,
        )
        tmp_path = f"{path}.tmp"
        async with aiofiles.open(tmp_path, "w", encoding="utf-8") as f:
            await f.write(payload)
        await asyncio.to_thread(os.replace, tmp_path, path)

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

        async with aiofiles.open(path, "r", encoding="utf-8") as f:
            raw = await f.read()
        data = json.loads(raw)

        async with cls._lock:
            cls._config = cfg_type.model_validate(data)
            normalized_dump = cls._config.model_dump()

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
            await cls._save_unlocked(path)
            logger.info("Config normalized and re-saved")

        async with cls._lock:
            logger.info("Config exists, loading - success")
            return cls._config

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
                current_data = cls._config.model_dump()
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
            parts = [p.lower() for p in k[len(prefix):].split("__") if p]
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
