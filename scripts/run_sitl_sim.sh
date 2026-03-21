#!/bin/bash
# SITL Simulation Launcher Shell Wrapper
#
# Quick start script for running ArduPilot SITL with optical flow simulation.
# For more options, use the Python script directly:
#   python scripts/run_sitl_sim.py --help

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_ROOT"

# Check if virtual environment exists and activate it
if [ -d "venv" ]; then
    source venv/bin/activate
elif [ -d ".venv" ]; then
    source .venv/bin/activate
fi

# Run the Python launcher
python3 scripts/run_sitl_sim.py "$@"
