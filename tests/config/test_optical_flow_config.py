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
    FlowModelConfig,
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


def test_flow_model_config_defaults():
    """Проверяем дефолты секции kernel.algorithm.flow_model."""
    cfg = FlowModelConfig()
    assert cfg.enabled is False
    assert cfg.type == "legacy_mean"
    assert cfg.center_mode == "image_center"
    assert cfg.robust.enabled is True
    assert cfg.robust.method == "irls_huber"
    assert cfg.robust.irls_iters == 2
    assert cfg.robust.huber_delta == pytest.approx(1.2)
    assert cfg.robust.trim_keep_ratio == pytest.approx(0.8)
    assert cfg.constrained_foe.enabled is True
    assert cfg.constrained_foe.lambda_center == pytest.approx(0.03)
    assert cfg.constrained_foe.lambda_prev == pytest.approx(0.12)
    assert cfg.constrained_foe.lambda_s_temporal == pytest.approx(0.08)
    assert cfg.constrained_foe.max_foe_step_px == pytest.approx(8.0)
    assert cfg.constrained_foe.gn_iters == 1
    assert cfg.observability.s_observable_min == pytest.approx(0.0012)
    assert cfg.observability.inlier_ratio_min == pytest.approx(0.45)
    assert cfg.slope.include_omega is True
    assert cfg.slope.min_inliers_for_omega == 24
    assert cfg.compare.enabled is False
    assert cfg.compare.compute_legacy is False
    assert cfg.compare.compute_similarity is False
    assert cfg.compare.log_legacy_csv is False
    assert cfg.compare.log_similarity_csv is False
    assert cfg.min_points == 8


def test_flow_model_deserialization_from_full_config():
    """Проверяем загрузку similarity-параметров из JSON."""
    raw = {
        "kernel": {
            "algorithm": {
                "flow_model": {
                    "enabled": True,
                    "type": "similarity",
                    "center_mode": "principal_point",
                    "min_points": 12,
                    "s_min_for_foe": 0.002,
                    "robust": {
                        "enabled": True,
                        "method": "irls_huber",
                        "irls_iters": 3,
                        "huber_delta": 1.2,
                        "trim_keep_ratio": 0.9,
                    },
                    "constrained_foe": {
                        "enabled": True,
                        "lambda_center": 0.01,
                        "lambda_prev": 0.05,
                        "lambda_s_temporal": 0.02,
                        "max_foe_step_px": 12.0,
                        "gn_iters": 1,
                    },
                    "observability": {
                        "s_observable_min": 0.0015,
                        "inlier_ratio_min": 0.4,
                    },
                    "slope": {
                        "enabled": True,
                        "include_omega": True,
                        "min_inliers_for_omega": 24,
                    },
                    "compare": {
                        "enabled": True,
                        "compute_legacy": True,
                        "compute_similarity": True,
                        "log_legacy_csv": True,
                        "log_similarity_csv": False,
                    },
                }
            }
        }
    }
    cfg = Config.model_validate(raw)
    fm = cfg.kernel.algorithm.flow_model
    assert fm.enabled is True
    assert fm.type == "similarity"
    assert fm.center_mode == "principal_point"
    assert fm.min_points == 12
    assert fm.s_min_for_foe == pytest.approx(0.002)
    assert fm.robust.irls_iters == 3
    assert fm.robust.huber_delta == pytest.approx(1.2)
    assert fm.robust.trim_keep_ratio == pytest.approx(0.9)
    assert fm.constrained_foe.enabled is True
    assert fm.constrained_foe.lambda_center == pytest.approx(0.01)
    assert fm.constrained_foe.lambda_prev == pytest.approx(0.05)
    assert fm.constrained_foe.max_foe_step_px == pytest.approx(12.0)
    assert fm.observability.s_observable_min == pytest.approx(0.0015)
    assert fm.observability.inlier_ratio_min == pytest.approx(0.4)
    assert fm.slope.min_inliers_for_omega == 24
    assert fm.compare.enabled is True
    assert fm.compare.compute_legacy is True
    assert fm.compare.compute_similarity is True
    assert fm.compare.log_legacy_csv is True
    assert fm.compare.log_similarity_csv is False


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
