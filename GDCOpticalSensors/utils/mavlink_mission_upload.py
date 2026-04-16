"""
Загрузка миссии в ArduPilot по MAVLink (QGC .plan JSON и QGC WPL .waypoints).

Используется лаунчером SITL до подключения OF-сервиса к TCP, пока порт свободен.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, List, Optional, Sequence, Union

from pymavlink import mavutil, mavwp


def resolve_mission_path(path_str: str, project_root: Union[str, Path]) -> Path:
    """Преобразует путь из конфига в абсолютный (относительно корня репозитория)."""
    p = Path(path_str).expanduser()
    if p.is_absolute():
        return p
    root = Path(project_root)
    return (root / p).resolve()


def _param_n(params: Sequence[Any], index: int, default: float = 0.0) -> float:
    if index >= len(params):
        return default
    v = params[index]
    if v is None:
        return default
    return float(v)


def _is_global_frame(frame: int) -> bool:
    mavlink = mavutil.mavlink
    return frame in (
        mavlink.MAV_FRAME_GLOBAL,
        mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT,
        mavlink.MAV_FRAME_GLOBAL_INT,
        mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
        mavlink.MAV_FRAME_GLOBAL_TERRAIN_ALT,
    )


def _planned_home_amsl(mission: dict) -> Optional[tuple[float, float, float]]:
    """QGC plannedHomePosition: [lat, lon, alt AMSL]."""
    ph = mission.get("plannedHomePosition")
    if isinstance(ph, (list, tuple)) and len(ph) >= 3:
        return float(ph[0]), float(ph[1]), float(ph[2])
    return None


def _first_lat_lon_in_items(items: List[dict]) -> Optional[tuple[float, float]]:
    for it in items:
        if not isinstance(it, dict) or it.get("type") != "SimpleItem":
            continue
        params = it.get("params") or []
        lat = _param_n(params, 4)
        lon = _param_n(params, 5)
        if abs(lat) > 1e-7 or abs(lon) > 1e-7:
            return lat, lon
    return None


def _append_mission_item(
    loader: mavwp.MAVWPLoader,
    mavlink: Any,
    seq: int,
    frame: int,
    command: int,
    current: int,
    autocontinue: int,
    p1: float,
    p2: float,
    p3: float,
    p4: float,
    lat_deg: float,
    lon_deg: float,
    alt_m: float,
) -> None:
    if mavutil.mavlink20():
        m = mavlink.MAVLink_mission_item_message(
            0,
            0,
            seq,
            frame,
            command,
            current,
            autocontinue,
            p1,
            p2,
            p3,
            p4,
            lat_deg,
            lon_deg,
            alt_m,
            mavlink.MAV_MISSION_TYPE_MISSION,
        )
    else:
        m = mavlink.MAVLink_mission_item_message(
            0,
            0,
            seq,
            frame,
            command,
            current,
            autocontinue,
            p1,
            p2,
            p3,
            p4,
            lat_deg,
            lon_deg,
            alt_m,
        )
    loader.add(m)


def parse_qgc_plan_to_loader(plan_path: Path) -> mavwp.MAVWPLoader:
    """QGroundControl Plan (JSON .plan) -> MAVWPLoader."""
    with open(plan_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if data.get("fileType") != "Plan":
        raise ValueError("Ожидался QGC Plan (fileType: Plan)")

    mission = data.get("mission") or {}
    raw_items: List[Any] = mission.get("items") or []
    if not raw_items:
        raise ValueError("В плане нет mission.items")

    simple_items: List[dict] = []
    for it in raw_items:
        if isinstance(it, dict) and it.get("type") == "SimpleItem":
            simple_items.append(it)
    if not simple_items:
        raise ValueError(
            "Не найдено ни одного SimpleItem (ComplexItem в плане не поддержаны)"
        )

    mavlink = mavutil.mavlink
    loader = mavwp.MAVWPLoader()

    # ArduPilot: seq 0 зарезервирован под «home»; первая исполняемая команда — с seq 1
    # (см. AP_MISSION_FIRST_REAL_COMMAND в libraries/AP_Mission/AP_Mission.h).
    # Иначе TAKEOFF оказывается в слоте home, а первой реальной командой становится WP.
    ph = _planned_home_amsl(mission)
    if ph is not None:
        h_lat, h_lon, h_alt_amsl = ph
        _append_mission_item(
            loader,
            mavlink,
            0,
            mavlink.MAV_FRAME_GLOBAL,
            mavlink.MAV_CMD_NAV_WAYPOINT,
            0,
            1,
            0.0,
            0.0,
            0.0,
            0.0,
            h_lat,
            h_lon,
            h_alt_amsl,
        )
    else:
        ll = _first_lat_lon_in_items(simple_items)
        if ll is None:
            raise ValueError(
                "Нет plannedHomePosition и ни у одного пункта нет lat/lon — "
                "нечем задать home (seq 0) для ArduPilot"
            )
        h_lat, h_lon = ll
        _append_mission_item(
            loader,
            mavlink,
            0,
            mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT,
            mavlink.MAV_CMD_NAV_WAYPOINT,
            0,
            1,
            0.0,
            0.0,
            0.0,
            0.0,
            h_lat,
            h_lon,
            0.0,
        )

    seq = 1
    for it in simple_items:
        command = int(it.get("command", 0))
        frame = int(it.get("frame", 0))
        params = it.get("params") or []

        p1 = _param_n(params, 0)
        p2 = _param_n(params, 1)
        p3 = _param_n(params, 2)
        p4 = _param_n(params, 3)
        lat_deg = _param_n(params, 4)
        lon_deg = _param_n(params, 5)
        alt_m = _param_n(params, 6)

        auto = it.get("autoContinue", True)
        autocontinue = 1 if auto else 0
        current = 1 if seq == 1 else 0

        _append_mission_item(
            loader,
            mavlink,
            seq,
            frame,
            command,
            current,
            autocontinue,
            p1,
            p2,
            p3,
            p4,
            lat_deg,
            lon_deg,
            alt_m,
        )
        seq += 1

    if loader.count() == 0:
        raise ValueError(
            "Не найдено ни одного SimpleItem (ComplexItem в плане не поддержаны)"
        )
    return loader


def load_mission_loader(path: Path) -> mavwp.MAVWPLoader:
    """Универсальная загрузка: .plan (JSON) или QGC WPL."""
    path = Path(path)
    suf = path.suffix.lower()
    if suf == ".plan":
        return parse_qgc_plan_to_loader(path)
    if suf in (".waypoints", ".txt", ".wp"):
        loader = mavwp.MAVWPLoader()
        loader.load(str(path))
        if loader.count() == 0:
            raise ValueError("Файл waypoints пуст")
        return loader
    with open(path, "r", encoding="utf-8") as f:
        first = f.readline().strip()
    if first.startswith("QGC WPL"):
        loader = mavwp.MAVWPLoader()
        loader.load(str(path))
        if loader.count() == 0:
            raise ValueError("Файл waypoints пуст")
        return loader
    return parse_qgc_plan_to_loader(path)


def _send_one_waypoint(
    conn: mavutil.mavfile,
    w: Any,
    *,
    use_int: bool,
) -> None:
    mavlink = mavutil.mavlink
    mt = mavlink.MAV_MISSION_TYPE_MISSION
    ts = conn.target_system
    tc = conn.target_component
    seq = int(w.seq)
    frame = int(w.frame)
    command = int(w.command)
    current = int(w.current)
    autocontinue = int(w.autocontinue)
    p1 = float(w.param1)
    p2 = float(w.param2)
    p3 = float(w.param3)
    p4 = float(w.param4)
    z = float(w.z)

    if use_int:
        if _is_global_frame(frame):
            xi = int(float(w.x) * 1.0e7)
            yi = int(float(w.y) * 1.0e7)
        else:
            xi = int(w.x)
            yi = int(w.y)
        conn.mav.mission_item_int_send(
            ts,
            tc,
            seq,
            frame,
            command,
            current,
            autocontinue,
            p1,
            p2,
            p3,
            p4,
            xi,
            yi,
            z,
            mt,
        )
    else:
        conn.mav.mission_item_send(
            ts,
            tc,
            seq,
            frame,
            command,
            current,
            autocontinue,
            p1,
            p2,
            p3,
            p4,
            float(w.x),
            float(w.y),
            z,
            mt,
        )


def upload_mission_file(
    endpoint: str,
    mission_path: Path,
    *,
    timeout_s: float = 120.0,
    print_fn=print,
) -> bool:
    """
    Подключается к autopilot по MAVLink, загружает миссию, отключается.

    Args:
        endpoint: например tcp:127.0.0.1:5760
        mission_path: файл .plan или .waypoints
        timeout_s: общий таймаут ожидания ответов
    """
    mission_path = Path(mission_path)
    if not mission_path.is_file():
        print_fn(f"ERROR: файл миссии не найден: {mission_path}")
        return False

    try:
        loader = load_mission_loader(mission_path)
    except Exception as e:
        print_fn(f"ERROR: не удалось прочитать миссию: {e}")
        return False

    n = loader.count()
    mavlink = mavutil.mavlink
    mt = mavlink.MAV_MISSION_TYPE_MISSION
    accepted = mavlink.MAV_MISSION_ACCEPTED

    conn: Optional[mavutil.mavfile] = None
    deadline = time.monotonic() + timeout_s

    def time_left() -> float:
        return max(0.1, deadline - time.monotonic())

    try:
        conn = mavutil.mavlink_connection(endpoint, autoreconnect=False)
        if conn.wait_heartbeat(timeout=min(30.0, time_left())) is None:
            print_fn("ERROR: нет heartbeat от автопилота")
            return False

        print_fn(
            f"Uploading mission ({n} items) from {mission_path.name} "
            f"to {endpoint}..."
        )

        conn.mav.mission_clear_all_send(
            conn.target_system, conn.target_component, mt
        )
        ack = conn.recv_match(
            type="MISSION_ACK", blocking=True, timeout=min(10.0, time_left())
        )
        if ack is None:
            print_fn("ERROR: нет MISSION_ACK после mission_clear_all")
            return False
        if ack.type != accepted:
            print_fn(
                f"ERROR: mission_clear_all отклонён: "
                f"MAV_MISSION_RESULT={ack.type}"
            )
            return False

        conn.mav.mission_count_send(
            conn.target_system, conn.target_component, n, mt
        )

        remaining = set(range(n))
        while remaining:
            if time.monotonic() > deadline:
                print_fn("ERROR: таймаут загрузки миссии")
                return False
            # Важно: type= должен быть list, не tuple: иначе pymavlink делает
            # type=[(a,b)] и ни одно сообщение не совпадает (таймаут / EOF).
            msg = conn.recv_match(
                type=["MISSION_REQUEST", "MISSION_REQUEST_INT"],
                blocking=True,
                timeout=min(5.0, time_left()),
            )
            if msg is None:
                print_fn("ERROR: ожидался MISSION_REQUEST(_INT)")
                return False
            seq = int(msg.seq)
            if seq < 0 or seq >= n:
                print_fn(f"ERROR: неверный seq={seq}")
                return False
            use_int = msg.get_type() == "MISSION_REQUEST_INT"
            w = loader.wp(seq)
            _send_one_waypoint(conn, w, use_int=use_int)
            remaining.discard(seq)

        ack_final = conn.recv_match(
            type="MISSION_ACK", blocking=True, timeout=min(15.0, time_left())
        )
        if ack_final is None:
            print_fn("ERROR: нет финального MISSION_ACK")
            return False
        if ack_final.type != accepted:
            print_fn(
                f"ERROR: загрузка миссии отклонена: "
                f"MAV_MISSION_RESULT={ack_final.type}"
            )
            return False

        ts = conn.target_system
        tc = conn.target_component
        # Seq 0 = home; первая реальная команда (обычно TAKEOFF) — seq 1 (AP_MISSION_FIRST_REAL_COMMAND).
        first_cmd = 1 if n > 1 else 0
        conn.mav.mission_set_current_send(ts, tc, first_cmd)
        time.sleep(0.05)

        print_fn(
            f"Mission uploaded OK ({n} waypoints), current WP set to {first_cmd} "
            f"(seq 0 = home)."
        )
        return True
    except Exception as e:
        print_fn(f"ERROR: upload_mission_file: {e}")
        return False
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
