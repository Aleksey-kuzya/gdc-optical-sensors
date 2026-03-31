"""Tests for CSV log path/session helpers."""

import os
from types import SimpleNamespace

import pytest

from GDCOpticalSensors.utils import csv_logs


def _cfg(**kwargs):
    defaults = {
        "enabled": True,
        "performance_metrics_enabled": True,
        "flow_vectors_enabled": True,
        "quality_breakdown_enabled": None,
        "rangefinder_debug_enabled": None,
        "led_control_enabled": False,
        "root_dir": "/tmp/csv-logs",
        "app_subdir": "gdc-test",
        "timestamp_format": "%Y",
        "frame_latency_filename": "frame.csv",
        "kernel_latency_filename": "kernel.csv",
        "flow_vectors_filename": "flow.csv",
        "quality_breakdown_filename": "quality.csv",
        "rangefinder_debug_filename": "rf.csv",
        "led_control_filename": "led.csv",
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def test_build_session_dir_supports_primary_and_fallback_fields():
    cfg_primary = _cfg(
        root_dir="/tmp/a", app_subdir="svc", timestamp_format="%Y"
    )
    path_primary = csv_logs._build_session_dir(cfg_primary)
    assert str(path_primary).startswith("/tmp/a/svc/")

    cfg_fallback = SimpleNamespace(
        root_directory="/tmp/b",
        service_subdirectory="svc2",
        timestamp_format="%Y",
    )
    path_fallback = csv_logs._build_session_dir(cfg_fallback)
    assert str(path_fallback).startswith("/tmp/b/svc2/")


def test_get_or_create_session_dir_uses_env_when_present(monkeypatch):
    monkeypatch.setenv(
        csv_logs.CSV_LOG_SESSION_DIR_ENV, "/tmp/existing-session"
    )
    out = csv_logs._get_or_create_session_dir(_cfg(), force_new=False)
    assert str(out) == "/tmp/existing-session"


def test_get_or_create_session_dir_creates_and_stores_env(
    tmp_path, monkeypatch
):
    monkeypatch.delenv(csv_logs.CSV_LOG_SESSION_DIR_ENV, raising=False)
    cfg = _cfg(root_dir=str(tmp_path), app_subdir="svc", timestamp_format="%Y")

    out = csv_logs._get_or_create_session_dir(cfg, force_new=True)

    assert out.exists()
    assert out.is_dir()
    assert str(out).startswith(str(tmp_path / "svc"))
    assert os.getenv(csv_logs.CSV_LOG_SESSION_DIR_ENV) == str(out)


def test_prepare_csv_logs_session_respects_feature_flags(
    tmp_path, monkeypatch
):
    monkeypatch.delenv(csv_logs.CSV_LOG_SESSION_DIR_ENV, raising=False)

    config_disabled = SimpleNamespace(csv_logs=_cfg(enabled=False))
    assert csv_logs.prepare_csv_logs_session(config_disabled) is None

    config_perf_only = SimpleNamespace(
        csv_logs=_cfg(
            root_dir=str(tmp_path),
            performance_metrics_enabled=True,
            flow_vectors_enabled=False,
        )
    )
    out_perf = csv_logs.prepare_csv_logs_session(config_perf_only)
    assert out_perf is not None

    monkeypatch.delenv(csv_logs.CSV_LOG_SESSION_DIR_ENV, raising=False)
    config_flow_only = SimpleNamespace(
        csv_logs=_cfg(
            root_dir=str(tmp_path),
            performance_metrics_enabled=False,
            flow_vectors_enabled=True,
        )
    )
    out_flow = csv_logs.prepare_csv_logs_session(config_flow_only)
    assert out_flow is not None

    config_none = SimpleNamespace(
        csv_logs=_cfg(
            performance_metrics_enabled=False,
            flow_vectors_enabled=False,
        )
    )
    assert csv_logs.prepare_csv_logs_session(config_none) is None


def test_resolve_csv_log_path_for_kinds_and_errors(tmp_path, monkeypatch):
    monkeypatch.delenv(csv_logs.CSV_LOG_SESSION_DIR_ENV, raising=False)
    config = SimpleNamespace(
        csv_logs=_cfg(root_dir=str(tmp_path), timestamp_format="%Y")
    )

    frame_path = csv_logs.resolve_csv_log_path(config, "frame_latency")
    kernel_path = csv_logs.resolve_csv_log_path(config, "kernel_latency")
    flow_path = csv_logs.resolve_csv_log_path(config, "flow_vectors")
    quality_path = csv_logs.resolve_csv_log_path(config, "quality_breakdown")
    rangefinder_path = csv_logs.resolve_csv_log_path(
        config, "rangefinder_debug"
    )
    led_path = csv_logs.resolve_csv_log_path(config, "led_control")

    assert frame_path.endswith("/frame.csv")
    assert kernel_path.endswith("/kernel.csv")
    assert flow_path.endswith("/flow.csv")
    assert quality_path.endswith("/quality.csv")
    assert rangefinder_path.endswith("/rf.csv")
    assert led_path is None

    config_no_perf = SimpleNamespace(
        csv_logs=_cfg(
            root_dir=str(tmp_path),
            performance_metrics_enabled=False,
            flow_vectors_enabled=True,
        )
    )
    assert (
        csv_logs.resolve_csv_log_path(config_no_perf, "frame_latency") is None
    )
    assert (
        csv_logs.resolve_csv_log_path(config_no_perf, "kernel_latency") is None
    )
    assert (
        csv_logs.resolve_csv_log_path(config_no_perf, "quality_breakdown")
        is None
    )
    assert (
        csv_logs.resolve_csv_log_path(config_no_perf, "rangefinder_debug")
        is None
    )
    assert (
        csv_logs.resolve_csv_log_path(config_no_perf, "led_control") is None
    )

    config_no_flow = SimpleNamespace(
        csv_logs=_cfg(
            root_dir=str(tmp_path),
            performance_metrics_enabled=True,
            flow_vectors_enabled=False,
        )
    )
    assert (
        csv_logs.resolve_csv_log_path(config_no_flow, "flow_vectors") is None
    )

    with pytest.raises(ValueError):
        csv_logs.resolve_csv_log_path(config, "unknown-kind")


def test_resolve_csv_log_path_independent_quality_and_rangefinder_flags(
    tmp_path, monkeypatch
):
    monkeypatch.delenv(csv_logs.CSV_LOG_SESSION_DIR_ENV, raising=False)
    config = SimpleNamespace(
        csv_logs=_cfg(
            root_dir=str(tmp_path),
            performance_metrics_enabled=False,
            flow_vectors_enabled=False,
            quality_breakdown_enabled=True,
            rangefinder_debug_enabled=False,
        )
    )

    quality_path = csv_logs.resolve_csv_log_path(config, "quality_breakdown")
    rangefinder_path = csv_logs.resolve_csv_log_path(
        config, "rangefinder_debug"
    )
    led_path = csv_logs.resolve_csv_log_path(config, "led_control")
    frame_path = csv_logs.resolve_csv_log_path(config, "frame_latency")

    assert quality_path is not None
    assert quality_path.endswith("/quality.csv")
    assert rangefinder_path is None
    assert led_path is None
    assert frame_path is None


def test_resolve_csv_log_path_led_control_flag(tmp_path, monkeypatch):
    monkeypatch.delenv(csv_logs.CSV_LOG_SESSION_DIR_ENV, raising=False)
    config = SimpleNamespace(
        csv_logs=_cfg(
            root_dir=str(tmp_path),
            performance_metrics_enabled=False,
            flow_vectors_enabled=False,
            led_control_enabled=True,
        )
    )
    led_path = csv_logs.resolve_csv_log_path(config, "led_control")
    assert led_path is not None
    assert led_path.endswith("/led.csv")
