"""
Тесты для конфигурации OpticalFlow.

Проверяем корректность полей `of.enabled` и `rangefinder.lidar2000.enabled`,
их сериализацию/десериализацию и значения по умолчанию.
"""

import json
import logging

import pytest

from GDCOpticalSensors.config import manager as m
from GDCOpticalSensors.config.optical_flow import (
    Config,
    LedControlConfig,
    Lidar2000Config,
    MavLinkOFConfig,
    OpticalFlowSyncConfigManager,
)


@pytest.fixture(autouse=True)
def stub_logger(monkeypatch):
    def _get_logger(name: str):
        return logging.getLogger(name)

    monkeypatch.setattr(m, "get_logger", _get_logger)
    yield


@pytest.fixture
def config_path(tmp_path):
    return tmp_path / "config.json"


@pytest.fixture
def OFSyncMgr():
    """Создаём свежий менеджер для каждого теста."""
    # Reset state
    OpticalFlowSyncConfigManager._config = None
    OpticalFlowSyncConfigManager._path = str(m.CONFIG_PATH)
    return OpticalFlowSyncConfigManager


# --- Tests for MavLinkOFConfig.enabled ---


def test_mavlink_of_config_enabled_default():
    """Проверяем, что of.enabled по умолчанию True."""
    cfg = MavLinkOFConfig()
    assert cfg.enabled is True


def test_mavlink_of_config_enabled_false():
    """Проверяем, что of.enabled можно выставить в False."""
    cfg = MavLinkOFConfig(enabled=False)
    assert cfg.enabled is False


def test_full_config_of_enabled_default():
    """Проверяем of.enabled в полном конфиге."""
    cfg = Config()
    assert cfg.of.enabled is True


def test_full_config_of_enabled_serialization():
    """Проверяем сериализацию of.enabled."""
    cfg = Config()
    cfg_dict = cfg.model_dump(mode="json")
    assert "of" in cfg_dict
    assert "enabled" in cfg_dict["of"]
    assert cfg_dict["of"]["enabled"] is True


def test_full_config_of_enabled_deserialization():
    """Проверяем десериализацию of.enabled=false из JSON."""
    raw = {
        "of": {
            "enabled": False,
            "name": "of",
            "device": ["/dev/ttyS9", 115200],
        }
    }
    cfg = Config.model_validate(raw)
    assert cfg.of.enabled is False


def test_config_migrates_legacy_kernel_fc_to_root_fc():
    """Проверяем миграцию legacy поля kernel.fc в корневой fc."""
    raw = {
        "kernel": {
            "fc": {
                "url": "udpin:127.0.0.1:14551",
                "name": "legacy",
            }
        }
    }
    cfg = Config.model_validate(raw)
    assert cfg.fc.url == "udpin:127.0.0.1:14551"
    assert cfg.fc.name == "legacy"


def test_led_control_rc_mode_defaults_to_enabled():
    """Проверяем, что RC-переключение режимов LED включено по умолчанию."""
    cfg = LedControlConfig()
    assert cfg.rc_mode_switch_enabled is True
    assert cfg.rc_mode_channel == 9


# --- Tests for Lidar2000Config.enabled ---


def test_lidar2000_config_enabled_default():
    """Проверяем, что lidar2000.enabled по умолчанию True."""
    cfg = Lidar2000Config()
    assert cfg.enabled is True


def test_lidar2000_config_enabled_false():
    """Проверяем, что lidar2000.enabled можно выставить в False."""
    cfg = Lidar2000Config(enabled=False)
    assert cfg.enabled is False


def test_full_config_lidar2000_enabled_default():
    """Проверяем lidar2000.enabled в полном конфиге."""
    cfg = Config()
    assert cfg.rangefinder.lidar2000.enabled is True


def test_full_config_lidar2000_enabled_deserialization():
    """Проверяем десериализацию lidar2000.enabled=false из JSON."""
    raw = {"rangefinder": {"lidar2000": {"enabled": False}}}
    cfg = Config.model_validate(raw)
    assert cfg.rangefinder.lidar2000.enabled is False


# --- Integration tests with ConfigManager ---


def test_load_and_save_of_enabled(OFSyncMgr, config_path):
    """Проверяем загрузку/сохранение конфига с of.enabled."""
    cfg = OFSyncMgr.load(str(config_path))
    assert cfg.of.enabled is True

    # Patch to False
    cfg = OFSyncMgr.patch({"of": {"enabled": False}})
    assert cfg.of.enabled is False

    # Reload and check
    cfg = OFSyncMgr.reload()
    assert cfg.of.enabled is False

    # Verify on disk
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    assert raw["of"]["enabled"] is False


def test_load_and_save_lidar2000_enabled(OFSyncMgr, config_path):
    """Проверяем загрузку/сохранение конфига с lidar2000.enabled."""
    cfg = OFSyncMgr.load(str(config_path))
    assert cfg.rangefinder.lidar2000.enabled is True

    # Patch to False
    cfg = OFSyncMgr.patch({"rangefinder": {"lidar2000": {"enabled": False}}})
    assert cfg.rangefinder.lidar2000.enabled is False

    # Reload and check
    cfg = OFSyncMgr.reload()
    assert cfg.rangefinder.lidar2000.enabled is False

    # Verify on disk
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    assert raw["rangefinder"]["lidar2000"]["enabled"] is False


def test_both_disabled(OFSyncMgr, config_path):
    """Проверяем конфиг с обоими отключёнными процессами."""
    cfg = OFSyncMgr.load(str(config_path))

    cfg = OFSyncMgr.patch(
        {
            "of": {"enabled": False},
            "rangefinder": {"lidar2000": {"enabled": False}},
        }
    )

    assert cfg.of.enabled is False
    assert cfg.rangefinder.lidar2000.enabled is False

    # Reload and check persistence
    cfg = OFSyncMgr.reload()
    assert cfg.of.enabled is False
    assert cfg.rangefinder.lidar2000.enabled is False
