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
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from typing import Optional


PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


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
    ):
        self.config_path = config_path
        self.ardupilot_path = ardupilot_path or self._find_ardupilot()
        self.no_sitl = no_sitl
        self.wipe = wipe
        self.rebuild = rebuild
        self.qgc = qgc
        self.qgc_port = qgc_port
        self.sim_mav_port = sim_mav_port
        self.extra_mav_ports = extra_mav_ports or []
        self.video_window = video_window
        self.video_fps = video_fps
        self.of_log_file = of_log_file or str(
            PROJECT_ROOT / "logs" / "sitl" / "of_service.log"
        )
        self.vehicle = vehicle
        self.frame = frame
        self.speedup = speedup
        self.instance = instance

        self.sitl_process: Optional[subprocess.Popen] = None
        self.of_process: Optional[subprocess.Popen] = None
        self.of_log_handle = None
        self.mav_forwarder_process: Optional[subprocess.Popen] = None
        self.running = False
        self._stopping = False

        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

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

    def _signal_handler(self, signum, frame):
        """Handle termination signals."""
        print(f"\nReceived signal {signum}, shutting down...")
        self.running = False
        self.stop()

    def _prepare_config(self) -> str:
        """Prepare configuration file for simulation mode."""
        # Use project-local config path instead of /tmp
        config_dir = PROJECT_ROOT / "configs"
        config_dir.mkdir(exist_ok=True)
        temp_config_path = str(config_dir / "sitl_generated.json")

        if self.config_path and os.path.exists(self.config_path):
            with open(self.config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
            print(f"Using config as base: {self.config_path}")
        else:
            config = get_default_sitl_config()

        if self.ardupilot_path:
            config["simulation"]["sitl"][
                "ardupilot_path"
            ] = self.ardupilot_path

        config["simulation"]["sitl"]["vehicle"] = self.vehicle
        config["simulation"]["sitl"]["frame"] = self.frame
        config["simulation"]["sitl"]["speedup"] = self.speedup
        config["simulation"]["sitl"]["instance"] = self.instance
        config["simulation"]["sitl"]["mavlink_port_out"] = self.sim_mav_port

        if self.video_window:
            kernel_cfg = config.setdefault("kernel", {})
            video_cfg = kernel_cfg.setdefault("video_output", {})
            kernel_cfg["video_output_enable"] = True
            video_cfg["enabled"] = True
            video_cfg["mode"] = "window"
            video_cfg["dst_fps"] = self.video_fps

        with open(temp_config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

        print(f"Generated config: {temp_config_path}")
        return temp_config_path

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
            sys.executable,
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
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1):
                    print(f"SITL TCP port {port} is ready")
                    return True
            except OSError:
                time.sleep(interval)
                interval = min(interval * 1.5, 3.0)
        print(f"ERROR: SITL TCP port {port} not available after {timeout}s")
        return False

    def _wait_for_sitl_heartbeat(self, timeout: float = 30) -> bool:
        """Wait for first MAVLink heartbeat from SITL."""
        port = 5760 + self.instance
        endpoint = "tcp:127.0.0.1:{0}".format(port)
        print(
            f"Waiting for SITL heartbeat on {endpoint} (timeout {timeout}s)..."
        )
        try:
            from pymavlink import mavutil
        except Exception as e:
            print(
                "WARNING: pymavlink import failed "
                f"({e}), skipping heartbeat wait"
            )
            return True

        conn = None
        try:
            conn = mavutil.mavlink_connection(endpoint, autoreconnect=False)
            heartbeat = conn.wait_heartbeat(timeout=timeout)
            if heartbeat is None:
                print(
                    f"ERROR: No SITL heartbeat on {endpoint} after {timeout}s"
                )
                return False
            print("SITL heartbeat is ready")
            return True
        except Exception as e:
            print(f"ERROR: Failed waiting SITL heartbeat: {e}")
            return False
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def start_of_service(self, config_path: str) -> bool:
        """Start optical flow service in simulation mode."""
        env = os.environ.copy()
        env["GDC_CONFIG_PATH"] = config_path

        cmd = [
            sys.executable,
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
            sys.executable,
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

        config_path = self._prepare_config()

        if not self.start_sitl():
            return False

        if not self._wait_for_sitl_heartbeat(timeout=30):
            self.stop()
            return False

        if not self.start_of_service(config_path):
            self.stop()
            return False

        if not self._wait_of_bootstrap(timeout=8.0):
            self.stop()
            return False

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
    )

    if launcher.start():
        launcher.wait()
        return 0
    else:
        return 1


if __name__ == "__main__":
    sys.exit(main())
