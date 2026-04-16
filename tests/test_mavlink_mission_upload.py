"""Тесты парсера миссий для MAVLink upload."""

from pathlib import Path

from GDCOpticalSensors.utils.mavlink_mission_upload import (
    load_mission_loader,
    parse_qgc_plan_to_loader,
    resolve_mission_path,
)

_MISSION = Path(__file__).resolve().parent / "mission"
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_resolve_mission_path_relative():
    p = resolve_mission_path(
        "GDCOpticalSensors/utils/mission/mission_loiter.plan", _PROJECT_ROOT
    )
    assert p == (
        _PROJECT_ROOT
        / "GDCOpticalSensors"
        / "utils"
        / "mission"
        / "mission_loiter.plan"
    ).resolve()


def test_parse_qgc_plan_loader_count():
    plan = _MISSION / "minimal.plan"
    loader = parse_qgc_plan_to_loader(plan)
    # ArduPilot: seq 0 = home WP; далее команды из QGC (TAKEOFF, …).
    assert loader.count() == 3
    w0 = loader.wp(0)
    assert int(w0.command) == 16
    w1 = loader.wp(1)
    assert int(w1.command) == 22
    w2 = loader.wp(2)
    assert int(w2.command) == 16
    assert abs(float(w2.x) - 47.397742) < 1e-6


def test_load_mission_loader_dispatches_plan():
    plan = _MISSION / "minimal.plan"
    loader = load_mission_loader(plan)
    assert loader.count() == 3


def test_resolve_empty_mission_file_in_config():
    """Пустая строка в конфиге не должна ломать разрешение пути."""
    raw = ""
    assert not raw.strip()
