"""
This module contains the code for the OpticalFlowLauncher class.
"""


import sys

from GDCOpticalSensors.core.logger import get_logger


class Launcher:

    @classmethod
    def main(cls):
        logger = get_logger("Launcher")

        logger.info("Starting Optical Flow service")
        return 0


if __name__ == "__main__":
    sys.exit(Launcher.main())
