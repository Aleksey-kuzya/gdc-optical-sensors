#!/usr/bin/env python3
"""
Forward MAVLink packets from SITL TCP to UDP outputs.
"""

import argparse
import time

from pymavlink import mavutil


def run_forwarder(source_port: int, out_ports: list[int]) -> int:
    endpoint = "tcp:127.0.0.1:{0}".format(source_port)
    print(f"Connecting MAV source: {endpoint}", flush=True)
    master = mavutil.mavlink_connection(endpoint)
    master.wait_heartbeat(timeout=30)

    outputs = [
        mavutil.mavlink_connection(f"udpout:127.0.0.1:{port}")
        for port in out_ports
    ]
    print(f"MAV forwarder ready: {out_ports}", flush=True)

    while True:
        msg = master.recv_match(blocking=True, timeout=1)
        if msg is None:
            continue

        packet = msg.get_msgbuf()
        if not packet:
            continue

        for out in outputs:
            out.write(packet)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Forward MAVLink from SITL TCP to UDP ports"
    )
    parser.add_argument(
        "--source-port",
        type=int,
        required=True,
        help="SITL TCP port (usually 5760 + instance)",
    )
    parser.add_argument(
        "--out-port",
        type=int,
        action="append",
        required=True,
        help="UDP output port for MAVLink forwarding; can repeat",
    )
    args = parser.parse_args()

    try:
        run_forwarder(args.source_port, args.out_port)
    except KeyboardInterrupt:
        return 0
    except Exception as e:
        print(f"MAV forwarder error: {e}", flush=True)
        time.sleep(0.2)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
