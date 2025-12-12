#!/usr/bin/env python3
"""
Скрипт для измерения дистанции через LIDAR2000 в single режиме.

Использование:
    python lidar2000_single_mode.py [--port /dev/ttyUSB0] [--rate 10] [--count 100]
"""

import argparse
import signal
import sys
import time

# Добавляем путь к модулю
sys.path.insert(0, str(__file__).rsplit("/scripts", 1)[0])

from GDCOpticalSensors.core.base.lidar2000 import (
    Lidar2000,
    LidarError,
    LidarTimeoutError,
)


# Флаг для корректного завершения
running = True


def signal_handler(signum, frame):
    """Обработчик сигналов для корректного завершения."""
    global running
    print("\nЗавершение...")
    running = False


def measure_single_mode(
    port: str,
    baudrate: int,
    rate_hz: float,
    timeout: float,
    validate_checksum: bool,
    max_count: int = 0,
):
    """
    Измерение дистанции в single режиме с заданной частотой.
    
    Args:
        port: Путь к устройству (например, /dev/ttyUSB0)
        baudrate: Скорость UART
        rate_hz: Частота опроса (Гц)
        timeout: Таймаут чтения (сек)
        validate_checksum: Проверять контрольную сумму
        max_count: Максимальное количество измерений (0 = бесконечно)
    """
    global running
    
    period_s = 1.0 / rate_hz if rate_hz > 0 else 0.0
    
    print(f"Запуск LIDAR2000 в single режиме")
    print(f"  Порт: {port}")
    print(f"  Baudrate: {baudrate}")
    print(f"  Частота опроса: {rate_hz} Гц (период: {period_s*1000:.1f} мс)")
    print(f"  Таймаут: {timeout} сек")
    print(f"  Макс. измерений: {max_count if max_count > 0 else 'бесконечно'}")
    print("-" * 50)
    
    try:
        lidar = Lidar2000(
            port=port,
            baudrate=baudrate,
            timeout=timeout,
            validate_checksum=validate_checksum,
        )
    except Exception as e:
        print(f"Ошибка инициализации лидара: {e}")
        sys.exit(1)
    
    measurement_count = 0
    error_count = 0
    start_time = time.time()
    
    with lidar:
        print("Лидар запущен. Нажмите Ctrl+C для остановки.\n")
        
        while running and (max_count == 0 or measurement_count < max_count):
            loop_start = time.perf_counter()
            
            try:
                measurement = lidar.single_measure()
                measurement_count += 1
                
                if measurement.ok:
                    print(f"[{measurement_count:6d}] Дистанция: {measurement.distance_m:8.2f} м "
                          f"(raw: {measurement.raw:5d}, status: {measurement.status})")
                else:
                    print(f"[{measurement_count:6d}] Измерение неуспешно "
                          f"(raw: {measurement.raw:5d}, status: {measurement.status})")
                    
            except LidarTimeoutError:
                error_count += 1
                print(f"[{measurement_count:6d}] Таймаут чтения")
                
            except LidarError as e:
                error_count += 1
                print(f"[{measurement_count:6d}] Ошибка лидара: {e}")
                
            except Exception as e:
                error_count += 1
                print(f"[{measurement_count:6d}] Неожиданная ошибка: {e}")
            
            # Соблюдаем заданную частоту опроса
            if period_s > 0:
                elapsed = time.perf_counter() - loop_start
                sleep_time = period_s - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
    
    # Статистика
    total_time = time.time() - start_time
    actual_rate = measurement_count / total_time if total_time > 0 else 0
    
    print("\n" + "-" * 50)
    print("Статистика:")
    print(f"  Всего измерений: {measurement_count}")
    print(f"  Ошибок: {error_count}")
    print(f"  Время работы: {total_time:.2f} сек")
    print(f"  Фактическая частота: {actual_rate:.2f} Гц")


def main():
    # Настройка обработчиков сигналов
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    parser = argparse.ArgumentParser(
        description="Измерение дистанции через LIDAR2000 в single режиме"
    )
    parser.add_argument(
        "--port", "-p",
        default="/dev/ttyS7",
        help="Путь к устройству UART (по умолчанию: /dev/ttyUSB0)"
    )
    parser.add_argument(
        "--baudrate", "-b",
        type=int,
        default=115200,
        help="Скорость UART (по умолчанию: 115200)"
    )
    parser.add_argument(
        "--rate", "-r",
        type=float,
        default=10.0,
        help="Частота опроса в Гц (по умолчанию: 10)"
    )
    parser.add_argument(
        "--timeout", "-t",
        type=float,
        default=0.5,
        help="Таймаут чтения в секундах (по умолчанию: 0.5)"
    )
    parser.add_argument(
        "--no-checksum",
        action="store_true",
        help="Отключить проверку контрольной суммы"
    )
    parser.add_argument(
        "--count", "-n",
        type=int,
        default=0,
        help="Максимальное количество измерений, 0 = бесконечно (по умолчанию: 0)"
    )
    
    args = parser.parse_args()
    
    measure_single_mode(
        port=args.port,
        baudrate=args.baudrate,
        rate_hz=args.rate,
        timeout=args.timeout,
        validate_checksum=not args.no_checksum,
        max_count=args.count,
    )


if __name__ == "__main__":
    main()

