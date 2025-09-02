"""
GDCOpticalSensors.config.optical_flow

This module contains the configuration for the OpticalFlow.
"""

from typing import Type

from pydantic import BaseModel, Field

from GDCOpticalSensors.config.manager import ConfigManager


class VideoConfig(BaseModel):
    """Video configuration."""

    device: str = "/dev/video0"
    width: int = 320
    height: int = 240
    fps: int = 60


class Config(BaseModel):
    """Optical flow configuration."""

    video: VideoConfig = Field(default_factory=VideoConfig)

class OpticalFlowConfigManager(ConfigManager):
    """Optical flow configuration manager."""

    @classmethod
    def get_config_type(cls) -> Type[BaseModel]:
        """Get config type."""
        return Config
