#!/usr/bin/env python3
"""
SITL Simulation Launcher.

Starts ArduPilot SITL and the optical flow service in simulation mode.
Provides unified startup, shutdown, and logging.

Usage:
    python scripts/run_sitl_sim.py [--config CONFIG_PATH] [--no-sitl]

Examples:
    # Start with defaults (SITL + OF service)
    python scripts/run_sitl_sim.py

    # Use custom config
    python scripts/run_sitl_sim.py --config configs/sitl_test.json

    # Start only OF service (SITL already running)
    python scripts/run_sitl_sim.py --no-sitl
"""

import argparse
import copy
import difflib
import json
import os
import shutil
from pathlib import Path
import random
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Optional


PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _sitl_tcp_port_is_listening(port: int) -> bool:
    """Проверить, что порт в состоянии LISTEN, без полного TCP-connect.

    Краткое подключение socket.create_connection + close в тесте готовности
    ломает типичный ArduPilot SITL (один клиент на SERIAL0): следующий
    коннект pymavlink получает EOF до heartbeat.
    """
    needle = f":{port}"
    for cmd in (["ss", "-tln"], ["netstat", "-tln"]):
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
        except FileNotFoundError:
            continue
        except (subprocess.TimeoutExpired, OSError):
            return False
        if result.returncode != 0:
            continue
        for line in result.stdout.splitlines():
            if needle in line and "LISTEN" in line.upper():
                return True
    return False


def get_default_sitl_config():
    """Get default SITL config with project-relative paths."""
    return {
        "simulation": {
            "enabled": True,
            "engine": "opencv",
            "map": {"texture_path": "", "size_m": 100.0, "tile_repeat": 10},
            "camera": {
                "fov_deg": 60.0,
                "width": 640,
                "height": 480,
                "fps": 60,
                "rotation_deg": 0,
            },
            "sensors": {
                "rangefinder_noise_cm": 2.0,
                "rangefinder_delay_ms": 10.0,
                "imu_accel_noise": 0.01,
                "imu_gyro_noise": 0.001,
                "imu_delay_ms": 5.0,
            },
            "physics": {
                "gravity": 9.81,
                "physics_hz": 240,
                "max_velocity_ms": 20.0,
                "max_acceleration_ms2": 10.0,
            },
            "sitl": {
                "enabled": True,
                "ardupilot_path": "",
                "vehicle": "copter",
                "frame": "quad",
                "speedup": 1,
                "instance": 0,
                "mavlink_port_in": 14551,
                "mavlink_port_out": 14550,
                "extra_args": "",
                "mission_file": "",
            },
            "initial_state": {
                "position_x_m": 0.0,
                "position_y_m": 0.0,
                "altitude_m": 5.0,
                "yaw_deg": 0.0,
            },
        },
        "kernel": {
            "video_output_enable": False,
            "debugger_enable": False,
            "eco_mode": False,
        },
        "fc": {
            "name": "sitl",
            "url": "tcp:127.0.0.1:5760",
            "reconnect_enabled": True,
            "reconnect_timeout_s": 10.0,
            "reconnect_delay_s": 3.0,
        },
        "of": {"enabled": False},
        "rangefinder": {
            "lidar2000": {"enabled": False},
            "mav_gpio": {"enabled": False},
        },
        "csv_logs": {"enabled": False},
    }


def load_base_sitl_config(config_path: Optional[str]) -> tuple[dict, str]:
    """Load base SITL config from user path or project template.

    Priority:
    1) explicit --config path
    2) configs/sitl_simulation.json (project template)
    3) built-in defaults
    """
    if config_path and os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f), config_path

    template_path = PROJECT_ROOT / "configs" / "sitl_simulation.json"
    if template_path.exists():
        with open(template_path, "r", encoding="utf-8") as f:
            return json.load(f), str(template_path)

    return get_default_sitl_config(), "built-in defaults"


class SITLLauncher:
    """Manages SITL and OF service processes."""

    def __init__(
        self,
        config_path: Optional[str] = None,
        ardupilot_path: Optional[str] = None,
        no_sitl: bool = False,
        wipe: bool = False,
        rebuild: bool = False,
        qgc: bool = False,
        qgc_port: int = 14550,
        sim_mav_port: int = 14551,
        extra_mav_ports: Optional[list[int]] = None,
        video_window: bool = False,
        video_fps: int = 30,
        of_log_file: Optional[str] = None,
        vehicle: str = "copter",
        frame: str = "quad",
        speedup: int = 1,
        instance: int = 0,
        print_config_diff: bool = False,
        wind_spd: Optional[float] = None,
        wind_dir: Optional[float] = None,
        live_wind: bool = False,
        wind_update_s: float = 5.0,
        wind_spd_min: float = 0.5,
        wind_spd_max: float = 8.0,
        wind_spd_step: float = 0.8,
        wind_dir_step_deg: float = 20.0,
        mission_file: Optional[str] = None,
    ):
        self.config_path = config_path
        self.ardupilot_path = ardupilot_path or self._find_ardupilot()
        self.no_sitl = no_sitl
        self.wipe = wipe
        self.rebuild = rebuild
        self.qgc = qgc
        self.qgc_port = qgc_port
        self.extra_mav_ports = extra_mav_ports or []
        reserved_ports = set(self.extra_mav_ports)
        if self.qgc:
            reserved_ports.add(self.qgc_port)
        self.sim_mav_port = self._ensure_available_sim_mav_port(
            sim_mav_port,
            reserved_ports=reserved_ports,
        )
        self.video_window = video_window
        self.video_fps = video_fps
        self.of_log_file = of_log_file or str(
            PROJECT_ROOT / "logs" / "sitl" / "of_service.log"
        )
        self.vehicle = vehicle
        self.frame = frame
        self.speedup = speedup
        self.instance = instance
        self.print_config_diff = print_config_diff
        self.wind_spd = wind_spd
        self.wind_dir = wind_dir
        self.live_wind = live_wind
        self.wind_update_s = max(0.5, wind_update_s)
        self.wind_spd_min = max(0.0, wind_spd_min)
        self.wind_spd_max = max(self.wind_spd_min, wind_spd_max)
        self.wind_spd_step = max(0.0, wind_spd_step)
        self.wind_dir_step_deg = max(0.0, wind_dir_step_deg)
        self.mission_file = mission_file
        self.python_exec = self._select_python_executable()

        self.sitl_process: Optional[subprocess.Popen] = None
        self.of_process: Optional[subprocess.Popen] = None
        self.of_log_handle = None
        self.mav_forwarder_process: Optional[subprocess.Popen] = None
        self._wind_thread: Optional[threading.Thread] = None
        self._wind_stop_event = threading.Event()
        self.running = False
        self._stopping = False
        self._resolved_mission_path: Optional[Path] = None

        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _select_python_executable(self) -> str:
        """Pick Python executable suitable for OF service dependencies."""
        if self._python_has_module(sys.executable, "pydantic"):
            return sys.executable

        venv_python = PROJECT_ROOT / ".venv" / "bin" / "python"
        if venv_python.exists() and self._python_has_module(
            str(venv_python), "pydantic"
        ):
            print(
                "Current Python has no pydantic, "
                f"switching to venv interpreter: {venv_python}"
            )
            return str(venv_python)

        print(
            "WARNING: pydantic not found for current Python and "
            "project venv python is unavailable or incomplete. "
            "OF service startup may fail."
        )
        return sys.executable

    @staticmethod
    def _python_has_module(python_exec: str, module_name: str) -> bool:
        """Return True if given interpreter can import module."""
        try:
            result = subprocess.run(
                [
                    python_exec,
                    "-c",
                    f"import {module_name}",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            return result.returncode == 0
        except Exception:
            return False

    def _find_ardupilot(self) -> str:
        """Find ArduPilot installation path."""
        env_path = os.environ.get("ARDUPILOT_HOME")
        if env_path and os.path.exists(env_path):
            return env_path

        common_paths = [
            os.path.expanduser("~/ardupilot"),
            os.path.expanduser("~/git/ardupilot"),
            "/opt/ardupilot",
        ]
        for path in common_paths:
            if os.path.exists(path):
                return path

        return ""

    @staticmethod
    def _udp_port_available(port: int) -> bool:
        """Check whether UDP port is free on localhost."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False
        finally:
            sock.close()

    def _ensure_available_sim_mav_port(
        self, requested_port: int, reserved_ports: set[int]
    ) -> int:
        """Pick first available UDP port for SimulationController input."""
        if requested_port not in reserved_ports and self._udp_port_available(
            requested_port
        ):
            return requested_port

        for port in range(requested_port + 1, requested_port + 101):
            if port in reserved_ports:
                continue
            if self._udp_port_available(port):
                print(
                    "WARNING: UDP port "
                    "{0} is busy; using {1} for --sim-mav-port".format(
                        requested_port,
                        port,
                    )
                )
                return port

        raise RuntimeError(
            "No free UDP port found for SimulationController "
            f"in range {requested_port}..{requested_port + 100}"
        )

    def _signal_handler(self, signum, frame):
        """Handle termination signals."""
        print(f"\nReceived signal {signum}, shutting down...")
        self.running = False
        self.stop()

    @staticmethod
    def _list_pids_by_pattern(pattern: str) -> list[int]:
        """Return process IDs for commands matching pattern."""
        try:
            result = subprocess.run(
                ["pgrep", "-f", pattern],
                capture_output=True,
                text=True,
                check=False,
            )
        except Exception:
            return []
        if result.returncode not in (0, 1):
            return []
        pids: list[int] = []
        for raw in result.stdout.splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                pid = int(raw)
            except ValueError:
                continue
            if pid != os.getpid():
                pids.append(pid)
        return pids

    @staticmethod
    def _terminate_pids(pids: list[int], grace_s: float = 2.0):
        """Terminate process list gracefully, then force kill if needed."""
        if not pids:
            return
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except Exception:
                pass

        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline:
            alive = False
            for pid in pids:
                try:
                    os.kill(pid, 0)
                    alive = True
                    break
                except ProcessLookupError:
                    continue
                except Exception:
                    continue
            if not alive:
                return
            time.sleep(0.1)

        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception:
                pass

    def _cleanup_stale_of_processes(self):
        """Kill stale OF/mav forwarder leftovers from previous runs."""
        patterns = [
            "GDCOpticalSensors.launcher.optical_flow_sitl",
            str(PROJECT_ROOT / "scripts" / "mav_udp_forwarder.py"),
        ]
        all_pids: list[int] = []
        for pattern in patterns:
            all_pids.extend(self._list_pids_by_pattern(pattern))
        unique_pids = sorted(set(all_pids))
        if unique_pids:
            joined = ", ".join(str(pid) for pid in unique_pids)
            print(f"Cleaning stale OF-related processes: {joined}")
            self._terminate_pids(unique_pids, grace_s=2.0)

    def _cleanup_stale_sitl_tcp_clients(self):
        """Kill stale TCP clients connected to SITL port."""
        sitl_port = 5760 + self.instance
        try:
            result = subprocess.run(
                [
                    "lsof",
                    "-nP",
                    f"-iTCP:{sitl_port}",
                    "-sTCP:ESTABLISHED",
                    "-t",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        except Exception:
            return

        if result.returncode not in (0, 1):
            return

        stale_pids: list[int] = []
        for raw in result.stdout.splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                pid = int(raw)
            except ValueError:
                continue
            if pid in (
                os.getpid(),
                self.sitl_process.pid if self.sitl_process else -1,
            ):
                continue
            stale_pids.append(pid)

        stale_pids = sorted(set(stale_pids))
        if stale_pids:
            joined = ", ".join(str(pid) for pid in stale_pids)
            print(f"Cleaning stale SITL TCP clients: {joined}")
            self._terminate_pids(stale_pids, grace_s=1.5)

    def _prepare_config(self) -> str:
        """Prepare configuration file for simulation mode."""
        # Use project-local config path instead of /tmp
        config_dir = PROJECT_ROOT / "configs"
        config_dir.mkdir(exist_ok=True)
        temp_config_path = str(config_dir / "sitl_generated.json")

        config, base_label = load_base_sitl_config(self.config_path)
        print(f"Using config as base: {base_label}")
        base_config_snapshot = copy.deepcopy(config)

        if self.ardupilot_path:
            config["simulation"]["sitl"][
                "ardupilot_path"
            ] = self.ardupilot_path

        config["simulation"]["sitl"]["vehicle"] = self.vehicle
        config["simulation"]["sitl"]["frame"] = self.frame
        config["simulation"]["sitl"]["speedup"] = self.speedup
        config["simulation"]["sitl"]["instance"] = self.instance
        config["simulation"]["sitl"]["mavlink_port_out"] = self.sim_mav_port

        sitl_cfg = config.setdefault("simulation", {}).setdefault("sitl", {})
        if self.mission_file is not None:
            sitl_cfg["mission_file"] = self.mission_file

        mf_raw = str(sitl_cfg.get("mission_file", "") or "").strip()
        if mf_raw:
            from GDCOpticalSensors.utils.mavlink_mission_upload import (
                resolve_mission_path,
            )

            self._resolved_mission_path = resolve_mission_path(
                mf_raw, PROJECT_ROOT
            )
        else:
            self._resolved_mission_path = None

        if self.video_window:
            kernel_cfg = config.setdefault("kernel", {})
            video_cfg = kernel_cfg.setdefault("video_output", {})
            kernel_cfg["video_output_enable"] = True
            video_cfg["enabled"] = True
            video_cfg["mode"] = "window"
            video_cfg["dst_fps"] = self.video_fps

        with open(temp_config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

        if self.print_config_diff:
            self._print_config_diff(base_config_snapshot, config)

        print(f"Generated config: {temp_config_path}")
        return temp_config_path

    def _print_config_diff(self, base_config: dict, generated_config: dict):
        """Print unified diff between base and generated config."""
        base_text = json.dumps(
            base_config, indent=2, sort_keys=True, ensure_ascii=False
        ).splitlines()
        generated_text = json.dumps(
            generated_config, indent=2, sort_keys=True, ensure_ascii=False
        ).splitlines()

        diff_lines = list(
            difflib.unified_diff(
                base_text,
                generated_text,
                fromfile="base_config",
                tofile="generated_config",
                lineterm="",
            )
        )
        if diff_lines:
            print("\nConfig diff (base -> generated):")
            for line in diff_lines:
                print(line)
            print()
        else:
            print("\nConfig diff: no changes\n")

    def start_sitl(self) -> bool:
        """Start ArduPilot SITL."""
        if self.no_sitl:
            print("SITL disabled, skipping...")
            return True

        if not self.ardupilot_path:
            print("ERROR: ArduPilot path not found!")
            print(
                "Set ARDUPILOT_HOME environment variable "
                "or use --ardupilot-path"
            )
            return False

        sim_vehicle = os.path.join(
            self.ardupilot_path, "Tools", "autotest", "sim_vehicle.py"
        )
        if not os.path.exists(sim_vehicle):
            print(f"ERROR: sim_vehicle.py not found at {sim_vehicle}")
            return False

        # SITL without MAVProxy listens on TCP port 5760
        # Our OF service connects to tcp:127.0.0.1:5760
        cmd = [
            self.python_exec,
            sim_vehicle,
            "-v",
            self.vehicle,
            "-f",
            self.frame,
            "--speedup",
            str(self.speedup),
            "-I",
            str(self.instance),
            "--no-mavproxy",
        ]
        if not self.rebuild:
            cmd.append("--no-rebuild")
        if self.wipe:
            cmd.append("--wipe")
        serial_outputs: list[str] = []
        serial_index = 1
        if self.qgc:
            serial_outputs.append(
                "--serial{0}=udpclient:127.0.0.1:{1}".format(
                    serial_index,
                    self.qgc_port,
                )
            )
            serial_index += 1

        # Simulation controller telemetry output
        # is always required in sim mode.
        serial_outputs.append(
            "--serial{0}=udpclient:127.0.0.1:{1}".format(
                serial_index,
                self.sim_mav_port,
            )
        )
        serial_index += 1

        # Keep SERIAL3 untouched (often used internally by SITL/GPS).
        # Map extra telemetry outputs to SERIAL4+ directly.
        extra_serial_index = 4
        extra_serial_map: list[tuple[int, int]] = []
        for port in self.extra_mav_ports:
            if extra_serial_index > 9:
                raise RuntimeError(
                    "Too many --extra-mav-port values: supported up to 6 "
                    "(mapped to SERIAL4..SERIAL9)"
                )
            serial_outputs.append(
                "--serial{0}=udpclient:127.0.0.1:{1}".format(
                    extra_serial_index,
                    port,
                )
            )
            extra_serial_map.append((extra_serial_index, port))
            extra_serial_index += 1

        cmd.extend(["-A", " ".join(serial_outputs)])

        # Additional serial ports require explicit MAVLink protocol params.
        # Without this, SERIAL4+ can stay silent even with udpclient endpoints.
        if extra_serial_map:
            params_path = PROJECT_ROOT / "configs" / "sitl_extra_serial.parm"
            param_lines = []
            for serial_num, _ in extra_serial_map:
                param_lines.append(f"SERIAL{serial_num}_PROTOCOL 2")
            params_path.write_text(
                "\n".join(param_lines) + "\n", encoding="utf-8"
            )
            cmd.extend(["--add-param-file", str(params_path)])

        print(f"Starting SITL: {' '.join(cmd)}")

        try:
            # Don't capture output so we can see SITL errors directly
            self.sitl_process = subprocess.Popen(
                cmd,
                cwd=self.ardupilot_path,
                preexec_fn=os.setsid,
            )
            print(f"SITL started (PID: {self.sitl_process.pid})")

            if not self._wait_for_sitl_ready(timeout=60):
                return False

            return True

        except Exception as e:
            print(f"ERROR starting SITL: {e}")
            return False

    def _wait_for_sitl_ready(self, timeout: float = 60) -> bool:
        """Wait for SITL TCP port 5760 to become available."""
        port = 5760 + self.instance
        print(f"Waiting for SITL TCP port {port} (timeout {timeout}s)...")
        deadline = time.monotonic() + timeout
        interval = 0.5
        while time.monotonic() < deadline:
            if self.sitl_process.poll() is not None:
                exit_code = self.sitl_process.returncode
                print(f"ERROR: SITL exited with code {exit_code}")
                return False
            if _sitl_tcp_port_is_listening(port):
                print(f"SITL TCP port {port} is listening")
                return True
            time.sleep(interval)
            interval = min(interval * 1.5, 3.0)
        if self.sitl_process.poll() is None and not shutil.which(
            "ss"
        ) and not shutil.which("netstat"):
            print(
                "WARNING: `ss`/`netstat` not found; cannot verify LISTEN. "
                "Waiting 10s for SITL, then trying MAVLink heartbeat..."
            )
            time.sleep(10.0)
            return True
        print(
            f"ERROR: SITL TCP port {port} not in LISTEN state after {timeout}s "
            "(ensure SITL started; on Linux install `iproute2` for `ss`)"
        )
        return False

    def _wait_for_sitl_heartbeat(self, timeout: float = 90) -> bool:
        """Дождаться первого MAVLink heartbeat (несколько попыток при EOF)."""
        port = 5760 + self.instance
        endpoint = "tcp:127.0.0.1:{0}".format(port)
        print(
            "Waiting for SITL heartbeat on {0} (up to ~{1}s, retries)...".format(
                endpoint,
                int(timeout),
            )
        )
        try:
            from pymavlink import mavutil
        except Exception as e:
            print(
                "WARNING: pymavlink import failed "
                f"({e}), skipping heartbeat wait"
            )
            return True

        deadline = time.monotonic() + timeout
        attempt = 0
        while time.monotonic() < deadline:
            attempt += 1
            conn = None
            per_try = min(20.0, max(5.0, deadline - time.monotonic()))
            try:
                conn = mavutil.mavlink_connection(endpoint, autoreconnect=False)
                heartbeat = conn.wait_heartbeat(timeout=per_try)
                if heartbeat is not None:
                    print("SITL heartbeat is ready")
                    return True
                print(
                    f"WARNING: heartbeat attempt {attempt}: no HEARTBEAT yet "
                    f"({per_try:.0f}s)"
                )
            except Exception as e:
                print(
                    "WARNING: heartbeat attempt {0}: {1}".format(attempt, e)
                )
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
            if time.monotonic() >= deadline:
                break
            time.sleep(2.0)

        print(
            "ERROR: No SITL heartbeat on {0} after {1}s".format(
                endpoint,
                int(timeout),
            )
        )
        return False

    def _send_param(self, conn, name: str, value: float):
        """Send MAVLink PARAM_SET command."""
        from pymavlink import mavutil

        conn.mav.param_set_send(
            conn.target_system,
            conn.target_component,
            name.encode("utf-8"),
            float(value),
            mavutil.mavlink.MAV_PARAM_TYPE_REAL32,
        )

    def _set_wind_once(self, wind_spd: float, wind_dir: float) -> bool:
        """Set wind parameters once via MAVLink PARAM_SET."""
        endpoint = "tcp:127.0.0.1:{0}".format(5760 + self.instance)
        try:
            from pymavlink import mavutil
        except Exception as e:
            print(
                f"WARNING: pymavlink unavailable, cannot set wind params: {e}"
            )
            return False

        conn = None
        try:
            conn = mavutil.mavlink_connection(endpoint, autoreconnect=False)
            heartbeat = conn.wait_heartbeat(timeout=10)
            if heartbeat is None:
                print("WARNING: no heartbeat while applying wind parameters")
                return False
            self._send_param(conn, "SIM_WIND_SPD", wind_spd)
            self._send_param(conn, "SIM_WIND_DIR", wind_dir % 360.0)
            # Give SITL a short moment to process both PARAM_SET packets.
            time.sleep(0.1)
            print(
                "Applied wind params: "
                f"SIM_WIND_SPD={wind_spd: .2f}, "
                f"SIM_WIND_DIR={wind_dir % 360.0: .1f}"
            )
            return True
        except Exception as e:
            print(f"WARNING: failed to set wind params: {e}")
            return False
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def _wind_worker(self):
        """Continuously update wind speed/direction for realistic variation."""
        speed = (
            self.wind_spd
            if self.wind_spd is not None
            else (self.wind_spd_min + self.wind_spd_max) * 0.5
        )
        speed = max(self.wind_spd_min, min(self.wind_spd_max, speed))
        direction = (
            self.wind_dir if self.wind_dir is not None else 0.0
        ) % 360.0
        print(f"Live wind enabled: update every {self.wind_update_s: .1f}s")
        while not self._wind_stop_event.is_set():
            if not self._set_wind_once(speed, direction):
                if self._wind_stop_event.wait(2.0):
                    break
            else:
                print(
                    f"Live wind: SIM_WIND_SPD={speed: .2f}, "
                    f"SIM_WIND_DIR={direction: .1f}"
                )

            if self._wind_stop_event.wait(self.wind_update_s):
                break

            speed += random.uniform(-self.wind_spd_step, self.wind_spd_step)
            speed = max(self.wind_spd_min, min(self.wind_spd_max, speed))
            direction = (
                direction
                + random.uniform(
                    -self.wind_dir_step_deg,
                    self.wind_dir_step_deg,
                )
            ) % 360.0

    def _start_wind_controller(self) -> bool:
        """Launch live wind controller."""
        if not self.live_wind:
            return True

        self._wind_stop_event.clear()
        self._wind_thread = threading.Thread(
            target=self._wind_worker,
            name="sitl-live-wind",
            daemon=True,
        )
        self._wind_thread.start()
        return True

    def start_of_service(self, config_path: str) -> bool:
        """Start optical flow service in simulation mode."""
        env = os.environ.copy()
        env["GDC_CONFIG_PATH"] = config_path

        cmd = [
            self.python_exec,
            "-m",
            "GDCOpticalSensors.launcher.optical_flow_sitl",
        ]

        print(f"Starting OF service: {' '.join(cmd)}")
        print(f"Config path: {config_path}")
        print(f"OF logs: {self.of_log_file}")

        try:
            log_path = Path(self.of_log_file)
            if not log_path.is_absolute():
                log_path = PROJECT_ROOT / log_path
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self.of_log_handle = open(log_path, "a", encoding="utf-8")
            self.of_log_handle.write(
                (
                    "\n===== OF service start "
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')} =====\n"
                )
            )
            self.of_log_handle.flush()
            self.of_process = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                env=env,
                stdout=self.of_log_handle,
                stderr=subprocess.STDOUT,
            )
            print(f"OF service started (PID: {self.of_process.pid})")
            return True

        except Exception as e:
            print(f"ERROR starting OF service: {e}")
            if self.of_log_handle:
                self.of_log_handle.close()
                self.of_log_handle = None
            return False

    def start_mav_forwarder(self) -> bool:
        """Start MAVLink UDP forwarder for extra client ports."""
        if not self.extra_mav_ports:
            return True

        source_port = 5760 + self.instance
        cmd = [
            self.python_exec,
            "-u",
            str(PROJECT_ROOT / "scripts" / "mav_udp_forwarder.py"),
            "--source-port",
            str(source_port),
        ]
        for port in self.extra_mav_ports:
            cmd.extend(["--out-port", str(port)])

        ports_arg = ",".join(str(p) for p in self.extra_mav_ports)
        print(f"Starting MAV forwarder for extra ports: {ports_arg}")
        try:
            self.mav_forwarder_process = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
            )
            print(
                "MAV forwarder started "
                f"(PID: {self.mav_forwarder_process.pid})"
            )
            return True
        except Exception as e:
            print(f"ERROR starting MAV forwarder: {e}")
            return False

    def _wait_of_bootstrap(self, timeout: float = 8.0) -> bool:
        """Give OF service time to initialize FC connection."""
        if self.of_process is None:
            return False
        print(f"Waiting OF bootstrap {timeout: .1f}s before MAV forwarder...")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.of_process is None:
                return False
            if self.of_process.poll() is not None:
                print("ERROR: OF service exited during bootstrap phase")
                return False
            time.sleep(0.2)
        return True

    def start(self) -> bool:
        """Start all processes."""
        print("=" * 60)
        print("GDC Optical Sensors - SITL Simulation Launcher")
        print("=" * 60)

        self._cleanup_stale_of_processes()

        config_path = self._prepare_config()

        if not self.start_sitl():
            return False

        if not self._wait_for_sitl_heartbeat(timeout=30):
            self.stop()
            return False

        self._cleanup_stale_sitl_tcp_clients()

        if self._resolved_mission_path is not None:
            from GDCOpticalSensors.utils.mavlink_mission_upload import (
                upload_mission_file,
            )

            port = 5760 + self.instance
            endpoint = "tcp:127.0.0.1:{0}".format(port)
            if not upload_mission_file(
                endpoint,
                self._resolved_mission_path,
                print_fn=print,
            ):
                self.stop()
                return False

        if self.wind_spd is not None or self.wind_dir is not None:
            initial_spd = (
                self.wind_spd
                if self.wind_spd is not None
                else self.wind_spd_min
            )
            initial_dir = self.wind_dir if self.wind_dir is not None else 0.0
            self._set_wind_once(initial_spd, initial_dir)

        if not self.start_of_service(config_path):
            self.stop()
            return False

        if not self._wait_of_bootstrap(timeout=8.0):
            self.stop()
            return False

        self._start_wind_controller()

        self.running = True
        print("\n" + "=" * 60)
        print("Simulation running. Press Ctrl+C to stop.")
        print("=" * 60)
        return True

    def stop(self):
        """Stop all processes."""
        if self._stopping:
            return
        self._stopping = True
        self.running = False

        if self._wind_thread:
            print("Stopping live wind controller...")
            self._wind_stop_event.set()
            self._wind_thread.join(timeout=2.0)
            self._wind_thread = None

        if self.of_process:
            print("Stopping OF service...")
            self.of_process.terminate()
            try:
                self.of_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.of_process.kill()
            self.of_process = None
            if self.of_log_handle:
                self.of_log_handle.write(
                    (
                        "===== OF service stop  "
                        f"{time.strftime('%Y-%m-%d %H:%M:%S')} =====\n"
                    )
                )
                self.of_log_handle.flush()
                self.of_log_handle.close()
                self.of_log_handle = None

        if self.mav_forwarder_process:
            print("Stopping MAV forwarder...")
            self.mav_forwarder_process.terminate()
            try:
                self.mav_forwarder_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.mav_forwarder_process.kill()
            self.mav_forwarder_process = None

        if self.sitl_process:
            print("Stopping SITL...")
            try:
                os.killpg(self.sitl_process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.sitl_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.sitl_process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.sitl_process.kill()
            self.sitl_process = None

        print("All processes stopped.")
        self._stopping = False

    def wait(self):
        """Wait for processes to complete."""
        try:
            while self.running:
                if self.of_process and self.of_process.poll() is not None:
                    print("OF service exited unexpectedly")
                    break

                if self.sitl_process and self.sitl_process.poll() is not None:
                    print("SITL exited unexpectedly")
                    break

                time.sleep(1)

        except KeyboardInterrupt:
            pass
        finally:
            self.stop()


def main():
    parser = argparse.ArgumentParser(
        description="Start ArduPilot SITL with optical flow simulation"
    )
    parser.add_argument(
        "--config", "-c", help="Path to configuration JSON file"
    )
    parser.add_argument(
        "--ardupilot-path", help="Path to ArduPilot installation"
    )
    parser.add_argument(
        "--no-sitl",
        action="store_true",
        help="Don't start SITL (use when SITL is already running)",
    )
    parser.add_argument(
        "--wipe",
        action="store_true",
        help="Wipe SITL persistent state before start (--wipe)",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild SITL before launch (omit --no-rebuild)",
    )
    parser.add_argument(
        "--qgc",
        action="store_true",
        help="Enable MAVLink UDP output for QGroundControl",
    )
    parser.add_argument(
        "--qgc-port",
        type=int,
        default=14550,
        help="UDP port for QGroundControl MAVLink output (default: 14550)",
    )
    parser.add_argument(
        "--sim-mav-port",
        type=int,
        default=14551,
        help=(
            "UDP port used by internal SimulationController "
            "(default: 14551)"
        ),
    )
    parser.add_argument(
        "--extra-mav-port",
        type=int,
        action="append",
        default=[],
        help=(
            "Additional UDP MAVLink output port for third-party software. "
            "Can be specified multiple times."
        ),
    )
    parser.add_argument(
        "--video-window",
        action="store_true",
        help="Show optical flow stream in local OpenCV window (no RTSP)",
    )
    parser.add_argument(
        "--video-fps",
        type=int,
        default=30,
        help="FPS for local video window mode (default: 30)",
    )
    parser.add_argument(
        "--of-log-file",
        default="logs/sitl/of_service.log",
        help=(
            "File path for OF service logs "
            "(default: logs/sitl/of_service.log)"
        ),
    )
    parser.add_argument(
        "--vehicle",
        "-v",
        default="copter",
        help="Vehicle type (default: copter)",
    )
    parser.add_argument(
        "--frame", "-f", default="quad", help="Frame type (default: quad)"
    )
    parser.add_argument(
        "--speedup",
        "-s",
        type=int,
        default=1,
        help="Simulation speedup (default: 1)",
    )
    parser.add_argument(
        "--instance",
        "-I",
        type=int,
        default=0,
        help="SITL instance number (default: 0)",
    )
    parser.add_argument(
        "--print-config-diff",
        action="store_true",
        help=(
            "Print unified diff between base config and generated config "
            "before launch."
        ),
    )
    parser.add_argument(
        "--wind-spd",
        type=float,
        default=None,
        help="Set initial SITL wind speed via SIM_WIND_SPD (m/s).",
    )
    parser.add_argument(
        "--wind-dir",
        type=float,
        default=None,
        help="Set initial SITL wind direction via SIM_WIND_DIR (degrees).",
    )
    parser.add_argument(
        "--live-wind",
        action="store_true",
        help=(
            "Enable realistic live wind variation by periodically writing "
            "SIM_WIND_SPD and SIM_WIND_DIR."
        ),
    )
    parser.add_argument(
        "--wind-update-s",
        type=float,
        default=5.0,
        help="Live wind update period in seconds (default: 5.0).",
    )
    parser.add_argument(
        "--wind-spd-min",
        type=float,
        default=0.5,
        help="Minimum live wind speed, m/s (default: 0.5).",
    )
    parser.add_argument(
        "--wind-spd-max",
        type=float,
        default=8.0,
        help="Maximum live wind speed, m/s (default: 8.0).",
    )
    parser.add_argument(
        "--wind-spd-step",
        type=float,
        default=0.8,
        help="Max speed change per live-wind update, m/s (default: 0.8).",
    )
    parser.add_argument(
        "--wind-dir-step-deg",
        type=float,
        default=20.0,
        help=(
            "Max direction change per live-wind update, degrees "
            "(default: 20.0)."
        ),
    )
    parser.add_argument(
        "--mission",
        default=None,
        metavar="PATH",
        help=(
            "Загрузить миссию по MAVLink после старта SITL (QGC .plan или "
            ".waypoints). Путь относительно корня проекта или абсолютный; "
            "переопределяет simulation.sitl.mission_file в конфиге."
        ),
    )

    args = parser.parse_args()

    launcher = SITLLauncher(
        config_path=args.config,
        ardupilot_path=args.ardupilot_path,
        no_sitl=args.no_sitl,
        wipe=args.wipe,
        rebuild=args.rebuild,
        qgc=args.qgc,
        qgc_port=args.qgc_port,
        sim_mav_port=args.sim_mav_port,
        extra_mav_ports=args.extra_mav_port,
        video_window=args.video_window,
        video_fps=args.video_fps,
        of_log_file=args.of_log_file,
        vehicle=args.vehicle,
        frame=args.frame,
        speedup=args.speedup,
        instance=args.instance,
        print_config_diff=args.print_config_diff,
        wind_spd=args.wind_spd,
        wind_dir=args.wind_dir,
        live_wind=args.live_wind,
        wind_update_s=args.wind_update_s,
        wind_spd_min=args.wind_spd_min,
        wind_spd_max=args.wind_spd_max,
        wind_spd_step=args.wind_spd_step,
        wind_dir_step_deg=args.wind_dir_step_deg,
        mission_file=args.mission,
    )

    if launcher.start():
        launcher.wait()
        return 0
    else:
        return 1


if __name__ == "__main__":
    sys.exit(main())
