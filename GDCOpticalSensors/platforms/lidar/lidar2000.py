"""Процесс чтения UART лидаря Lidar2000 и публикация дальности."""

from __future__ import annotations

import time

from pymavlink import mavutil

from GDCOpticalSensors.config.optical_flow import OpticalFlowSyncConfigManager
from GDCOpticalSensors.core.base.lidar2000 import (
    Lidar2000,
    LidarError,
    LidarTimeoutError,
)
from GDCOpticalSensors.core.base.message import Message
from GDCOpticalSensors.core.logger import get_logger
from GDCOpticalSensors.platforms.types.data import RangefinderData


def _clamp_distance_cm(
    value_cm: int, min_distance_cm: int, max_distance_cm: int
) -> int:
    """Ограничивает измерение в пределах min/max."""
    return max(min_distance_cm, min(value_cm, max_distance_cm))


def lidar2000_loop(start_event, stop_event, mailbox):
    """Цикл чтения данных с Lidar2000."""
    cfg = OpticalFlowSyncConfigManager.load().rangefinder.lidar2000
    logger = get_logger("Lidar2000Loop")

    if not cfg.enabled:
        logger.info("Lidar2000 отключен в конфиге – выходим.")
        start_event.set()
        stop_event.set()
        return

    period_s = 1.0 / cfg.publish_rate_hz if cfg.publish_rate_hz > 0 else 0.0

    try:
        lidar = Lidar2000(
            port=cfg.device,
            baudrate=cfg.baudrate,
            timeout=cfg.timeout,
            validate_checksum=cfg.validate_checksum,
        )
    except Exception as e:  # noqa: BLE001
        logger.error("Не удалось инициализировать Lidar2000: %s", e)
        start_event.set()
        stop_event.set()
        return

    with lidar:
        # try:
        #     lidar.start_continuous()
        # except Exception as e:  # noqa: BLE001
        #     logger.error("Ошибка запуска непрерывного режима Lidar2000: %s", e)
        #     start_event.set()
        #     stop_event.set()
        #     return

        start_event.set()
        logger.info("Lidar2000 loop запущен на %s", cfg.device)

        while not stop_event.is_set():
            loop_started = time.perf_counter()
            try:
                measurement = lidar.single_measure()
                logger.error("Measurement: %s", measurement)
            except LidarTimeoutError:
                continue
            except LidarError as e:
                logger.error("Ошибка чтения Lidar2000: %s", e)
                time.sleep(0.05)
                continue
            except Exception as e:  # noqa: BLE001
                logger.error("Неожиданная ошибка Lidar2000: %s", e)
                time.sleep(0.05)
                continue

            if not measurement.ok or measurement.distance_m is None:
                continue

            distance_cm = int(measurement.distance_m * 100)
            distance_cm = _clamp_distance_cm(
                distance_cm, cfg.min_distance_cm, cfg.max_distance_cm
            )

            data = RangefinderData(
                time_usec=int(time.time() * 1e6),
                sensor_id=cfg.sensor_id,
                distance_cm=distance_cm,
                min_distance_cm=cfg.min_distance_cm,
                max_distance_cm=cfg.max_distance_cm,
                orientation=cfg.orientation,
                covariance=cfg.covariance,
                sensor_type=cfg.sensor_type
                if hasattr(cfg, "sensor_type")
                else mavutil.mavlink.MAV_DISTANCE_SENSOR_UNKNOWN,
                quality=cfg.signal_quality,
                source="lidar2000",
            )
            logger.debug("Отправка rangefinder в mailbox: distance_cm=%s, sensor_id=%s", 
                        distance_cm, cfg.sensor_id)
            mailbox.put_output(Message("rangefinder", data))

            if period_s > 0:
                elapsed = time.perf_counter() - loop_started
                sleep_time = period_s - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

        try:
            lidar.stop_continuous()
        except Exception:  # noqa: BLE001
            pass

    stop_event.set()
    logger.info("Lidar2000 loop остановлен")

