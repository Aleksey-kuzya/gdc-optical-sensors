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
    width: int = 640
    height: int = 480
    src_fps: int = 180
    dst_fps: int = 120


class OpticalFlowKernelConfig(BaseModel):
    """Optical flow kernel configuration."""

    video: VideoConfig = Field(default_factory=VideoConfig)


class MavLinkFCConfig(BaseModel):
    """MavLink configuration."""

    name: str = "zhuk"
    url: str = "udpin:0.0.0.0:14551"


class MavLinkOFConfig(BaseModel):
    """MavLink configuration."""

    name: str = "of"
    # temporary disable and set random path to serial
    device: Tuple[str, int] = ("/dev/ttyS9", 115200)


class Config(BaseModel):
    """Optical flow configuration."""

    kernel: OpticalFlowKernelConfig = Field(
        default_factory=OpticalFlowKernelConfig,
    )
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
