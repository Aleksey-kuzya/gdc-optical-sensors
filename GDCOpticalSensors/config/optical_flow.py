"""
GDCOpticalSensors.config.optical_flow

This module contains the configuration for the OpticalFlow.
"""

from typing import Tuple, Type

from pydantic import BaseModel, Field

from GDCOpticalSensors.config.manager import (
    AsyncConfigManager,
    SyncConfigManager,
)


class VideoConfig(BaseModel):
    """Video configuration."""

    device: str = "/dev/video0"
    width: int = 320
    height: int = 240
    fps: int = 60


class MavLinkFCConfig(BaseModel):
    """MavLink configuration."""

    name: str = "zhuk"
    url: str = "udpin:0.0.0.0:14551"
    tx_queue_size: int = 4
    rx_queue_size: int = 4


class MavLinkOFConfig(BaseModel):
    """MavLink configuration."""

    name: str = "of"
    # temporary disable and set random path to serial
    device: Tuple[str, int] = ("/dev/ttyS69", 115200)
    tx_queue_size: int = 4


class Config(BaseModel):
    """Optical flow configuration."""

    video: VideoConfig = Field(default_factory=VideoConfig)
    fc: MavLinkFCConfig = Field(default_factory=MavLinkFCConfig)
    of: MavLinkOFConfig = Field(default_factory=MavLinkOFConfig)


class OpticalFlowConfigManager(AsyncConfigManager):
    """Optical flow configuration manager (async)."""

    @classmethod
    def get_config_type(cls) -> Type[BaseModel]:
        """Get config type."""
        return Config


class OpticalFlowSyncConfigManager(SyncConfigManager):
    """Optical flow configuration manager (sync)."""

    @classmethod
    def get_config_type(cls) -> Type[BaseModel]:
        """Get config type."""
        return Config
