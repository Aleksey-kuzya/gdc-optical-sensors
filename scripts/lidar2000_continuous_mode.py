#!/usr/bin/env python3
"""
Скрипт для измерения дистанции через LIDAR2000 в continuous режиме.

Использование:
    python lidar2000_continuous_mode.py [--port /dev/ttyUSB0] [--rate 20]
    
Примечание: в continuous режиме частота определяется самим лидаром,
параметр --rate используется для ограничения вывода на экран.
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


def measure_continuous_mode(
    port: str,
    baudrate: int,
    display_rate_hz: float,
    timeout: float,
    validate_checksum: bool
):
    """
    Измерение дистанции в continuous режиме.
    
    Args:
        port: Путь к устройству (например, /dev/ttyUSB0)
        baudrate: Скорость UART
        display_rate_hz: Частота отображения (Гц), 0 = показывать все
        timeout: Таймаут чтения (сек)
        validate_checksum: Проверять контрольную сумму
    """
    global running
    
    display_period_s = 1.0 / display_rate_hz if display_rate_hz > 0 else 0.0
    
    print(f"Запуск LIDAR2000 в continuous режиме")
    print(f"  Порт: {port}")
    print(f"  Baudrate: {baudrate}")
    print(f"  Частота отображения: {display_rate_hz} Гц" if display_rate_hz > 0 else "  Отображение: все измерения")
    print(f"  Таймаут: {timeout} сек")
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
    displayed_count = 0
    error_count = 0
    start_time = time.time()
    last_display_time = 0.0
    
    with lidar:
        print("Запуск continuous режима...")
        
        try:
            lidar.start_continuous()
            print("Continuous режим запущен. Нажмите Ctrl+C для остановки.\n")
        except Exception as e:
            print(f"Ошибка запуска continuous режима: {e}")
            sys.exit(1)
        
        try:
            while running:
                try:
                    measurement = lidar.read_measurement()
                    measurement_count += 1
                    
                    # Ограничение частоты отображения
                    current_time = time.perf_counter()
                    should_display = (
                        display_period_s == 0 or 
                        (current_time - last_display_time) >= display_period_s
                    )
                    
                    if should_display:
                        last_display_time = current_time
                        displayed_count += 1
                        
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
                    time.sleep(0.05)  # Небольшая пауза при ошибке
                    
        finally:
            # Остановка continuous режима
            print("\nОстановка continuous режима...")
            try:
                lidar.stop_continuous()
                print("Continuous режим остановлен.")
            except Exception as e:
                print(f"Ошибка остановки continuous режима: {e}")
    
    # Статистика
    total_time = time.time() - start_time
    actual_rate = measurement_count / total_time if total_time > 0 else 0
    
    print("\n" + "-" * 50)
    print("Статистика:")
    print(f"  Всего измерений: {measurement_count}")
    print(f"  Отображено: {displayed_count}")
    print(f"  Ошибок: {error_count}")
    print(f"  Время работы: {total_time:.2f} сек")
    print(f"  Фактическая частота лидара: {actual_rate:.2f} Гц")


def main():
    # Настройка обработчиков сигналов
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    parser = argparse.ArgumentParser(
        description="Измерение дистанции через LIDAR2000 в continuous режиме"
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
        default=0,
        help="Частота отображения в Гц, 0 = все измерения (по умолчанию: 0)"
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
    
    args = parser.parse_args()
    
    measure_continuous_mode(
        port=args.port,
        baudrate=args.baudrate,
        display_rate_hz=args.rate,
        timeout=args.timeout,
        validate_checksum=not args.no_checksum,
    )


if __name__ == "__main__":
    main()


