"""
Driver for 2000 m UART laser rangefinder module.

Protocol summary (from vendor manual, slightly cleaned up):

- UART: 3.3V TTL, default 115200 8N1
- Packet length: 8 bytes
- Format (TX and RX):

    Byte 1: 0x55 (header)
    Byte 2: 0xAA (header)
    Byte 3: CMD
    Byte 4: DATA1
    Byte 5: DATA2
    Byte 6: DATA3
    Byte 7: DATA4
    Byte 8: CHECKSUM

- CHECKSUM = (CMD + DATA1 + DATA2 + DATA3 + DATA4) & 0xFF

Commands:

  0x01  Set baud rate
        TX: 55 AA 01 FF FF FF <BAUD_CODE> CHECKSUM
        BAUD_CODE:
            0x01 -> 9600
            0x02 -> 14400
            0x03 -> 19200
            0x04 -> 38400
            0x05 -> 57600
            0x06 -> 115200 (default)
            0x07 -> 128000
            0x08 -> 230400

        RX: 55 AA 01 STATUS FF FF 0x01 CHECKSUM
            STATUS: 0x00 = fail, 0x01 = success
            DATA4 (byte7) = BAUD_CODE

  0x88  Single measurement
        TX: 55 AA 88 FF FF FF FF CHECKSUM

        RX: 55 AA 88 STATUS 0xFF DATA_H DATA_L CHECKSUM
            STATUS: 0 = fail (DATA_H/L = 0xFF)
                    1 = success (DATA_H/L contain value)
            Distance_raw = (DATA_H << 8) | DATA_L
            Distance_m   = Distance_raw / 10.0

  0x89  Continuous measurement
        TX: 55 AA 89 FF FF FF FF CHECKSUM

        RX: 55 AA 89 STATUS 0xFF DATA_H DATA_L CHECKSUM
            (same interpretation as for 0x88, but repeated)

  0x8E  Stop continuous measurement
        TX: 55 AA 8E FF FF FF FF CHECKSUM

        RX: 55 AA 8E STATUS FF FF FF CHECKSUM
            STATUS: 0 = fail, 1 = success
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generator, Optional, Type

import serial  # pyserial


HEADER_1 = 0x55
HEADER_2 = 0xAA

CMD_SET_BAUD = 0x01
CMD_SINGLE_MEASURE = 0x88
CMD_CONTINUOUS_MEASURE = 0x89
CMD_STOP_CONTINUOUS = 0x8E


BAUD_TO_CODE = {
    9600: 0x01,
    14400: 0x02,
    19200: 0x03,
    38400: 0x04,
    57600: 0x05,
    115200: 0x06,
    128000: 0x07,
    230400: 0x08,
}

CODE_TO_BAUD = {v: k for k, v in BAUD_TO_CODE.items()}


class LidarError(Exception):
    """Base exception for lidar driver."""


class LidarChecksumError(LidarError):
    """Checksum mismatch."""


class LidarTimeoutError(LidarError):
    """Timeout waiting for data."""


@dataclass
class Measurement:
    """Parsed measurement from the lidar."""

    distance_m: Optional[float]
    raw: int
    status: int

    @property
    def ok(self) -> bool:
        return self.status == 1 and self.distance_m is not None


HEADER_1 = 0x55
HEADER_2 = 0xAA

def _calc_tx_checksum(cmd: int, d1: int, d2: int, d3: int, d4: int) -> int:
    """
    Checksum/parity при ПЕРЕДАЧЕ:
    manual 6.4: byte3 + byte4 + byte5 + byte6 + byte7
    (т.е. без заголовков)
    """
    return (cmd + d1 + d2 + d3 + d4) & 0xFF


def _calc_rx_checksum(cmd: int, d1: int, d2: int, d3: int, d4: int) -> int:
    """
    Checksum при ПРИЁМЕ:
    manual 6.4: byte1 + ... + byte7  (включая заголовки)
    """
    total = HEADER_1 + HEADER_2 + cmd + d1 + d2 + d3 + d4
    return total & 0xFF


class Lidar2000:
    """
    Driver for the 2000 m UART laser rangefinder.

    Usage example:

        from lidar2000 import Lidar2000

        with Lidar2000("/dev/ttyUSB0") as lidar:
            m = lidar.single_measure()
            if m.ok:
                print("Distance:", m.distance_m, "m")
            else:
                print("Measurement failed")

    """

    def __init__(
        self,
        port: str,
        baudrate: int = 115200,
        timeout: float = 0.5,
        *,
        serial_cls: Type[serial.Serial] = serial.Serial,
        validate_checksum: bool = True,
    ) -> None:
        """
        :param port: Serial port device path, e.g. "/dev/ttyUSB0".
        :param baudrate: Initial baudrate (module default is 115200).
        :param timeout: Read timeout in seconds.
        :param serial_cls: For dependency injection / testing, leave default in normal use.
        :param validate_checksum: If False, checksum mismatches will be ignored.
        """
        self._serial_cls = serial_cls
        self._validate_checksum = validate_checksum
        self._ser = serial_cls(
            port=port,
            baudrate=baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=timeout,
            write_timeout=timeout,
        )

    # --- context manager helpers -------------------------------------------------

    def close(self) -> None:
        if self._ser and self._ser.is_open:
            self._ser.close()

    def __enter__(self) -> "Lidar2000":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    # --- low-level IO ------------------------------------------------------------

    def _write_packet(self, cmd: int, d1: int, d2: int, d3: int, d4: int) -> None:
        """Build and send a packet."""
        checksum = _calc_tx_checksum(cmd, d1, d2, d3, d4)
        frame = bytes(
            [
                HEADER_1,
                HEADER_2,
                cmd & 0xFF,
                d1 & 0xFF,
                d2 & 0xFF,
                d3 & 0xFF,
                d4 & 0xFF,
                checksum,
            ]
        )
        self._ser.write(frame)
        self._ser.flush()

    def _read_exact(self, n: int) -> bytes:
        """Read exactly n bytes or raise LidarTimeoutError."""
        data = bytearray()
        while len(data) < n:
            chunk = self._ser.read(n - len(data))
            if not chunk:
                break
            data.extend(chunk)
        if len(data) != n:
            raise LidarTimeoutError(f"Timeout reading {n} bytes, got {len(data)}")
        return bytes(data)

    def _read_packet(self, expected_cmd: Optional[int] = None):
        """
        Read and parse a packet.

        :param expected_cmd: if not None, enforce that Byte3 == expected_cmd.
        :return: (cmd, d1, d2, d3, d4)
        """
        # search for header
        while True:
            b = self._read_exact(1)[0]
            if b != HEADER_1:
                continue
            second = self._read_exact(1)[0]
            if second != HEADER_2:
                # lost sync, keep searching
                continue
            # now read rest: cmd + 4 data + checksum
            rest = self._read_exact(6)
            cmd = rest[0]
            d1, d2, d3, d4, checksum = rest[1], rest[2], rest[3], rest[4], rest[5]

            if expected_cmd is not None and cmd != expected_cmd:
                # Unexpected frame; ignore and keep scanning
                continue

            # need to -1 from sum as packets from lidar counts checksum strange
            calc = _calc_rx_checksum(cmd, d1, d2, d3, d4)
            if self._validate_checksum and calc != checksum:
                raise LidarChecksumError(
                    f"Checksum mismatch: got 0x{checksum:02X}, expected 0x{calc:02X}"
                )
            return cmd, d1, d2, d3, d4

    # --- commands ----------------------------------------------------------------

    def set_baudrate(self, baudrate: int) -> None:
        """
        Set lidar UART baudrate and reconfigure local serial port.

        В реальности модуль, судя по поведению, может:
        - вообще не слать ACK, или
        - слать его уже на НОВОМ baudrate.

        Поэтому:
        1) посылаем команду;
        2) сразу переключаем локальный UART на новый baud;
        3) пробуем прочитать возможный ответ, но timeout не считаем ошибкой.
        """
        if baudrate not in BAUD_TO_CODE:
            raise ValueError(
                f"Unsupported baudrate {baudrate}, "
                f"supported: {sorted(BAUD_TO_CODE.keys())}"
            )

        code = BAUD_TO_CODE[baudrate]

        # DATA1–3 = 0xFF, DATA4 = baud code
        self._write_packet(CMD_SET_BAUD, 0xFF, 0xFF, 0xFF, code)
        self._ser.flush()

        # Сразу переключаем свой порт
        self._ser.baudrate = baudrate

        # Пробуем поймать ACK, но не упираемся рогом
        try:
            cmd, status, d2, d3, d4 = self._read_packet(expected_cmd=None)
        except LidarTimeoutError:
            # Модуль мог не прислать ответ — живём с этим.
            return

        if cmd == CMD_SET_BAUD:
            # Если всё-таки прислал нормальный ACK — проверим статус.
            if status != 0x01:
                raise LidarError(
                    f"Baudrate change rejected by device, status=0x{status:02X}"
                )

    def single_measure(self) -> Measurement:
        """Trigger a single measurement and return parsed result."""
        self._write_packet(CMD_SINGLE_MEASURE, 0xFF, 0xFF, 0xFF, 0xFF)
        cmd, status, _fixed_ff, data_h, data_l = self._read_packet(
            expected_cmd=CMD_SINGLE_MEASURE
        )

        raw = (data_h << 8) | data_l

        if status == 0 or (data_h == 0xFF and data_l == 0xFF):
            return Measurement(distance_m=None, raw=raw, status=status)

        distance_m = raw / 10.0
        return Measurement(distance_m=distance_m, raw=raw, status=status)

    def start_continuous(self) -> None:
        """Start continuous measurement mode."""
        self._write_packet(CMD_CONTINUOUS_MEASURE, 0xFF, 0xFF, 0xFF, 0xFF)
        # First measurement will come as a normal 0x89 frame.
        # Caller should call `read_measurement()` or `iter_measurements()`.

    def read_measurement(self) -> Measurement:
        """
        Read a single measurement frame in continuous mode.

        This does NOT send the start command, it only parses the next frame.
        """
        cmd, status, _fixed_ff, data_h, data_l = self._read_packet(
            expected_cmd=CMD_CONTINUOUS_MEASURE
        )
        raw = (data_h << 8) | data_l

        if status == 0 or (data_h == 0xFF and data_l == 0xFF):
            return Measurement(distance_m=None, raw=raw, status=status)

        distance_m = raw / 10.0
        return Measurement(distance_m=distance_m, raw=raw, status=status)

    def iter_measurements(self) -> Generator[Measurement, None, None]:
        """
        Infinite generator of measurements in continuous mode.

        Caller is responsible for calling `start_continuous()` first and
        `stop_continuous()` when finished.
        """
        while True:
            yield self.read_measurement()

    def stop_continuous(self) -> None:
        """
        Stop continuous measurement mode.

        Реальный девайс может не слать ACK, а просто перестать слать 0x89.
        Поэтому:
        - посылаем stop-пакет;
        - опционально пытаемся что-то прочитать, но timeout игнорируем.
        """
        self._write_packet(CMD_STOP_CONTINUOUS, 0xFF, 0xFF, 0xFF, 0xFF)

        try:
            # Читаем ОДИН пакет, без ожидания конкретной команды.
            cmd, status, d2, d3, d4 = self._read_packet(expected_cmd=None)
            # Если вдруг это именно ACK на stop — можем что-то проверить:
            if cmd == CMD_STOP_CONTINUOUS and status != 0x01:
                raise LidarError(
                    f"Device reported failure to stop continuous mode, "
                    f"status=0x{status:02X}"
                )
            # Если это просто ещё один 0x89 — нам пофиг, главное, что команда ушла.
        except LidarTimeoutError:
            # Никакого ответа — тоже норм, девайс просто замолчал.
            pass
