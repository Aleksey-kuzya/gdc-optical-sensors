#!/usr/bin/env python3
"""
Скрипт для синхронного чтения данных с двух дальномеров и барометра.

Читает поочерёдно (чтобы датчики не засвечивали друг друга):
- MAVLink дальномер (DISTANCE_SENSOR) - подключен напрямую через serial
- LIDAR2000 через UART (single mode)
- Барометр через MAVLink (SCALED_PRESSURE) - подключен через UDP

Логика:
1. Выключить MAV дальномер через GPIO
2. Опросить LIDAR2000
3. Включить MAV дальномер через GPIO
4. Прочитать данные с MAV

Выводит в консоль и CSV файл.

Использование:
    python rangefinder_barometer_test.py \
        --mav-rangefinder /dev/ttyS5:115200 \
        --mav-baro udpin:127.0.0.1:14551 \
        --lidar-port /dev/ttyS7 \
        --gpio-chip gpiochip0 \
        --gpio-line 17 \
        --rate 5
"""

import argparse
import csv
import os
import signal
import sys
import threading
import time
from datetime import datetime
from typing import Optional

# Добавляем путь к модулю
sys.path.insert(0, str(__file__).rsplit("/scripts", 1)[0])

try:
    from pymavlink import mavutil
    HAS_PYMAVLINK = True
except ImportError:
    HAS_PYMAVLINK = False

try:
    from GDCOpticalSensors.core.base.lidar2000 import (
        Lidar2000,
        LidarError,
        LidarTimeoutError,
    )
    HAS_LIDAR2000 = True
except ImportError:
    HAS_LIDAR2000 = False

try:
    import gpiod
    HAS_GPIOD = True
    if hasattr(gpiod, 'LineSettings'):
        GPIOD_V2 = True
    else:
        GPIOD_V2 = False
except ImportError:
    HAS_GPIOD = False
    GPIOD_V2 = False


# Флаг для корректного завершения
running = True


def signal_handler(signum, frame):
    """Обработчик сигналов для корректного завершения."""
    global running
    print("\nЗавершение...")
    running = False


class GpioController:
    """Управление MAV дальномером через GPIO (sysfs или gpiod)."""
    
    def __init__(self, chip: str, line: int, active_high: bool = True):
        self.chip_name = chip
        self.line_num = line
        self.active_high = active_high
        self._chip = None
        self._line = None
        self._enabled = False
        self._use_sysfs = False
        self._gpio_num = None  # Абсолютный номер GPIO для sysfs
        
    def _get_chip_base(self, chip_name: str) -> int:
        """Получить базовый номер GPIO для chip."""
        # Извлекаем номер chip из имени (gpiochip4 -> 4)
        import re
        match = re.search(r'(\d+)$', chip_name)
        if match:
            chip_num = int(match.group(1))
            # Читаем base из sysfs
            base_path = f"/sys/class/gpio/gpiochip{chip_num}/base"
            try:
                with open(base_path, 'r') as f:
                    return int(f.read().strip())
            except:
                # Если не можем прочитать, пробуем стандартные значения
                # Для RK3588: gpiochip0=0, gpiochip1=32, gpiochip2=64, gpiochip3=96, gpiochip4=128
                return chip_num * 32
        return 0
        
    def open(self):
        """Инициализация GPIO."""
        # Сначала пробуем gpiod
        if HAS_GPIOD:
            chip_path = self.chip_name
            if not chip_path.startswith("/dev/"):
                chip_path = f"/dev/{chip_path}"
                
            try:
                if GPIOD_V2:
                    from gpiod.line import Direction, Value
                    self._chip = gpiod.Chip(chip_path)
                    line_settings = gpiod.LineSettings(
                        direction=Direction.OUTPUT,
                        output_value=Value.ACTIVE if self.active_high else Value.INACTIVE
                    )
                    self._line = self._chip.request_lines(
                        consumer="rangefinder_test",
                        config={self.line_num: line_settings}
                    )
                else:
                    self._chip = gpiod.Chip(self.chip_name)
                    self._line = self._chip.get_line(self.line_num)
                    self._line.request(consumer="rangefinder_test", type=gpiod.LINE_REQ_DIR_OUT)
                    
                self._enabled = True
                print(f"GPIO инициализирован (gpiod): {chip_path} line {self.line_num}")
                return True
            except Exception as e:
                print(f"gpiod не сработал: {e}")
                print("Пробуем sysfs...")
        
        # Fallback на sysfs
        try:
            base = self._get_chip_base(self.chip_name)
            self._gpio_num = base + self.line_num
            gpio_path = f"/sys/class/gpio/gpio{self._gpio_num}"
            
            # Export GPIO если ещё не экспортирован
            if not os.path.exists(gpio_path):
                with open("/sys/class/gpio/export", 'w') as f:
                    f.write(str(self._gpio_num))
                time.sleep(0.1)  # Даём время на создание файлов
            
            # Устанавливаем направление
            with open(f"{gpio_path}/direction", 'w') as f:
                f.write("out")
            
            self._use_sysfs = True
            self._enabled = True
            print(f"GPIO инициализирован (sysfs): gpio{self._gpio_num} ({self.chip_name} line {self.line_num})")
            return True
        except PermissionError:
            print(f"Ошибка GPIO: нет прав доступа к sysfs")
            print("  Запустите с sudo или настройте права на /sys/class/gpio/")
            return False
        except Exception as e:
            print(f"Ошибка инициализации GPIO (sysfs): {e}")
            return False
    
    def close(self):
        """Закрытие GPIO."""
        if self._use_sysfs and self._gpio_num is not None:
            try:
                with open("/sys/class/gpio/unexport", 'w') as f:
                    f.write(str(self._gpio_num))
            except:
                pass
        if self._line:
            try:
                self._line.release()
            except:
                pass
        if self._chip and GPIOD_V2:
            try:
                self._chip.close()
            except:
                pass
    
    def set_mav_enabled(self, enabled: bool):
        """Включить/выключить MAV дальномер."""
        if not self._enabled:
            return
        
        # Вычисляем значение с учётом active_high
        if self.active_high:
            value = 1 if enabled else 0
        else:
            value = 0 if enabled else 1
            
        try:
            if self._use_sysfs:

                gpio_path = f"/sys/class/gpio/gpio{self._gpio_num}/value"
                with open(gpio_path, 'w') as f:
                    f.write(str(value))
            elif GPIOD_V2:
                from gpiod.line import Value
                gpio_value = Value.ACTIVE if value == 1 else Value.INACTIVE
                self._line.set_value(self.line_num, gpio_value)
            else:
                self._line.set_value(value)
        except Exception as e:
            print(f"Ошибка GPIO: {e}")


class MavRangefinderReader(threading.Thread):
    """Поток для постоянного чтения MAVLink дальномера."""
    
    def __init__(self, connection_str: str, baudrate: int = 115200):
        super().__init__(daemon=True)
        self.connection_str = connection_str
        self.baudrate = baudrate
        self.conn = None
        
        # Последние данные с timestamp
        self.last_distance_m: Optional[float] = None
        self.last_timestamp: float = 0.0
        self.lock = threading.Lock()
        self._running = True
        
    def run(self):
        if not HAS_PYMAVLINK:
            print("Ошибка: pymavlink не установлен")
            return
            
        try:
            print(f"Подключение к MAVLink дальномеру: {self.connection_str}")
            self.conn = mavutil.mavlink_connection(
                self.connection_str,
                baud=self.baudrate,
                source_system=1,
                source_component=191,
            )
        except Exception as e:
            print(f"Ошибка подключения MAVLink дальномера: {e}")
            return
        
        print("MAVLink rangefinder reader запущен")
        
        while self._running:
            try:
                msg = self.conn.recv_match(type='DISTANCE_SENSOR', blocking=True, timeout=0.1)
                if msg:
                    dist_cm = getattr(msg, 'current_distance', None)
                    if dist_cm is not None and dist_cm > 0:
                        with self.lock:
                            self.last_distance_m = dist_cm / 100.0
                            self.last_timestamp = time.perf_counter()
            except Exception as e:
                if self._running:
                    print(f"Ошибка чтения MAVLink: {e}")
                time.sleep(0.01)
        
        if self.conn:
            self.conn.close()
        print("MAVLink rangefinder reader остановлен")
    
    def stop(self):
        """Остановить поток."""
        self._running = False
    
    def get_fresh_value(self, max_age_s: float = 0.5) -> Optional[float]:
        """
        Получить значение если оно свежее (не старше max_age_s секунд).
        """
        with self.lock:
            if self.last_distance_m is None:
                return None
            age = time.perf_counter() - self.last_timestamp
            if age <= max_age_s:
                return self.last_distance_m
            return None
    
    def get_value_after(self, after_timestamp: float, timeout_s: float = 0.5) -> Optional[float]:
        """
        Ждать и получить значение, которое было получено ПОСЛЕ указанного timestamp.
        """
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            with self.lock:
                if self.last_timestamp > after_timestamp and self.last_distance_m is not None:
                    return self.last_distance_m
            time.sleep(0.01)
        return None


def format_value(value, fmt="{}", na="N/A"):
    """Форматирование значения с обработкой None."""
    if value is None:
        return na
    return fmt.format(value)


def pressure_to_altitude(pressure_hpa: float, sea_level_pressure: float = 1013.25) -> float:
    """Вычисление высоты из давления."""
    if pressure_hpa <= 0:
        return None
    return 44330.0 * (1.0 - (pressure_hpa / sea_level_pressure) ** 0.1903)


def calibrate_sea_level_pressure(pressure_hpa: float, known_altitude: float) -> float:
    """Вычисление давления на уровне моря из известной высоты."""
    if pressure_hpa <= 0:
        return 1013.25
    return pressure_hpa / ((1.0 - known_altitude / 44330.0) ** (1.0 / 0.1903))


def parse_serial_connection(conn_str: str):
    """Парсинг строки подключения serial порта."""
    if ":" in conn_str and not conn_str.startswith("udp"):
        parts = conn_str.rsplit(":", 1)
        return parts[0], int(parts[1])
    return conn_str, 115200


def run_test(
    mav_rangefinder_conn: str,
    mav_rangefinder_baud: int,
    mav_baro_url: str,
    lidar_port: str,
    lidar_baudrate: int,
    gpio_chip: str,
    gpio_line: int,
    gpio_active_high: bool,
    rate_hz: float,
    output_csv: str,
    max_count: int,
    ground_altitude: float,
    switch_delay_ms: float,
    enable_mav: bool = True,
    enable_lidar: bool = True,
    enable_gpio_switch: bool = True,
):
    """Основной цикл тестирования."""
    global running
    
    print("=" * 80)
    print("Тест синхронного чтения дальномеров и барометра")
    print("=" * 80)
    print(f"  MAVLink дальномер: {mav_rangefinder_conn} @ {mav_rangefinder_baud} {'[ВКЛЮЧЕН]' if enable_mav else '[ОТКЛЮЧЕН]'}")
    print(f"  MAVLink барометр:  {mav_baro_url}")
    print(f"  LIDAR2000 порт:    {lidar_port} {'[ВКЛЮЧЕН]' if enable_lidar else '[ОТКЛЮЧЕН]'}")
    print(f"  GPIO:              {gpio_chip} line {gpio_line} {'[переключение]' if enable_gpio_switch else '[без переключения]'}")
    print(f"  Частота опроса:    {rate_hz} Гц")
    print(f"  Задержка перекл.:  {switch_delay_ms} мс")
    print(f"  CSV файл:          {output_csv}")
    print(f"  Макс. измерений:   {max_count if max_count > 0 else 'бесконечно'}")
    print(f"  Высота местности:  {ground_altitude} м")
    print("=" * 80)
    
    # Инициализация GPIO
    gpio = GpioController(gpio_chip, gpio_line, gpio_active_high)
    gpio.open()
    
    # Если MAV включен - включаем его через GPIO при старте
    if enable_mav:
        gpio.set_mav_enabled(True)
        time.sleep(0.1)
    else:
        gpio.set_mav_enabled(False)
        time.sleep(0.5)
    
    # Инициализация MAVLink дальномера (в отдельном потоке)
    mav_reader = None
    if enable_mav:
        mav_reader = MavRangefinderReader(mav_rangefinder_conn, mav_rangefinder_baud)
        mav_reader.start()
        time.sleep(0.5)  # Даём время на подключение
    
    # Инициализация MAVLink барометра
    baro_conn = None
    if HAS_PYMAVLINK:
        try:
            print(f"Подключение к MAVLink барометру: {mav_baro_url}")
            baro_conn = mavutil.mavlink_connection(
                mav_baro_url,
                source_system=1,
                source_component=192,
            )
            print("Ожидание heartbeat от барометра...")
            hb = baro_conn.wait_heartbeat(timeout=5)
            if hb:
                print(f"Heartbeat получен от system {baro_conn.target_system}")
        except Exception as e:
            print(f"Ошибка подключения MAVLink барометра: {e}")
    
    # Инициализация LIDAR2000
    lidar = None
    if enable_lidar and HAS_LIDAR2000:
        try:
            print(f"Инициализация LIDAR2000: {lidar_port}")
            lidar = Lidar2000(
                port=lidar_port,
                baudrate=lidar_baudrate,
                timeout=0.5,
                validate_checksum=True,
            )
        except Exception as e:
            print(f"Ошибка инициализации LIDAR2000: {e}")
    elif not enable_lidar:
        print("LIDAR2000: отключен")
    
    # Калибровка барометра
    sea_level_pressure = 1013.25
    print("\nКалибровка барометра...")
    if baro_conn:
        for _ in range(50):
            msg = baro_conn.recv_match(type='SCALED_PRESSURE', blocking=True, timeout=0.1)
            if msg:
                press_abs = getattr(msg, 'press_abs', None)
                if press_abs:
                    sea_level_pressure = calibrate_sea_level_pressure(press_abs, ground_altitude)
                    print(f"  Текущее давление: {press_abs:.2f} hPa")
                    print(f"  Известная высота: {ground_altitude:.1f} м")
                    print(f"  Вычисленное P0:   {sea_level_pressure:.2f} hPa")
                    break
        else:
            print("  Давление не получено, используем P0 = 1013.25 hPa")
    
    # Открываем CSV файл
    csv_file = open(output_csv, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "timestamp",
        "datetime",
        "mav_distance_m",
        "lidar_distance_m",
        "baro_press_abs_hPa",
        "baro_temperature_C",
        "baro_relative_alt_m",
        "distance_diff_m",
    ])
    
    print("\nЗапуск сбора данных. Нажмите Ctrl+C для остановки.\n")
    
    period_s = 1.0 / rate_hz if rate_hz > 0 else 0.0
    switch_delay_s = switch_delay_ms / 1000.0
    count = 0
    start_time = time.time()
    
    # Последние значения барометра
    last_press_abs = None
    last_temp = None
    
    try:
        while running and (max_count == 0 or count < max_count):
            loop_start = time.perf_counter()
            count += 1
            
            timestamp = time.time()
            dt_str = datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            
            lidar_dist_m = None
            mav_dist_m = None
            
            if enable_gpio_switch:
                # === Режим с переключением GPIO ===
                
                # 1. Выключаем MAV дальномер
                gpio.set_mav_enabled(False)
                time.sleep(switch_delay_s)
                
                # 2. Читаем LIDAR2000
                if lidar and enable_lidar:
                    try:
                        measurement = lidar.single_measure()
                        if measurement.ok and measurement.distance_m is not None:
                            lidar_dist_m = measurement.distance_m
                    except (LidarTimeoutError, LidarError):
                        pass
                    except Exception as e:
                        print(f"Ошибка LIDAR2000: {e}")
                
                # 3. Включаем MAV дальномер
                gpio.set_mav_enabled(True)
                enable_time = time.perf_counter()
                time.sleep(switch_delay_s)
                
                # 4. Читаем MAV дальномер (из потока)
                if mav_reader and enable_mav:
                    mav_dist_m = mav_reader.get_value_after(enable_time, timeout_s=0.5)
            else:
                # === Режим без переключения GPIO ===
                
                # Читаем LIDAR2000
                if lidar and enable_lidar:
                    try:
                        measurement = lidar.single_measure()
                        if measurement.ok and measurement.distance_m is not None:
                            lidar_dist_m = measurement.distance_m
                    except (LidarTimeoutError, LidarError):
                        pass
                    except Exception as e:
                        print(f"Ошибка LIDAR2000: {e}")
                
                # Читаем MAV дальномер (последнее свежее значение)
                if mav_reader and enable_mav:
                    mav_dist_m = mav_reader.get_fresh_value(max_age_s=1.0)
            
            # === 5. Читаем барометр (в фоне, не блокирует) ===
            if baro_conn:
                msg = baro_conn.recv_match(type='SCALED_PRESSURE', blocking=False)
                if msg:
                    last_press_abs = getattr(msg, 'press_abs', last_press_abs)
                    temp_raw = getattr(msg, 'temperature', None)
                    if temp_raw is not None:
                        last_temp = temp_raw / 100.0
            
            # Вычисляем относительную высоту из давления
            baro_alt = None
            if last_press_abs is not None:
                baro_alt_abs = pressure_to_altitude(last_press_abs, sea_level_pressure)
                if baro_alt_abs is not None:
                    baro_alt = baro_alt_abs - ground_altitude
            
            # Разница между дальномерами
            diff_m = None
            if mav_dist_m is not None and lidar_dist_m is not None:
                diff_m = lidar_dist_m - mav_dist_m
            
            # Выводим в консоль
            parts = [
                f"№ - {count:>5}",
                f"time - {dt_str.split(' ')[1]}",
                f"MAV - {format_value(mav_dist_m, '{:>7.3f} м', '    N/A')}",
                f"UART - {format_value(lidar_dist_m, '{:>7.3f} м', '    N/A')}",
                f"diff - {format_value(diff_m, '{:>+7.3f} м', '     N/A')}",
                f"baro - {format_value(baro_alt, '{:>7.2f} м', '    N/A')}",
                f"press - {format_value(last_press_abs, '{:>8.2f} hPa', '     N/A')}",
                f"temp - {format_value(last_temp, '{:>5.1f} °C', '  N/A')}",
            ]
            print("; ".join(parts))
            
            # Записываем в CSV
            csv_writer.writerow([
                f"{timestamp:.6f}",
                dt_str,
                f"{mav_dist_m:.3f}" if mav_dist_m is not None else "",
                f"{lidar_dist_m:.3f}" if lidar_dist_m is not None else "",
                f"{last_press_abs:.2f}" if last_press_abs is not None else "",
                f"{last_temp:.2f}" if last_temp is not None else "",
                f"{baro_alt:.2f}" if baro_alt is not None else "",
                f"{diff_m:.3f}" if diff_m is not None else "",
            ])
            csv_file.flush()
            
            # Соблюдаем частоту
            if period_s > 0:
                elapsed = time.perf_counter() - loop_start
                sleep_time = period_s - elapsed
                print(f"Sleep time: {sleep_time}")
                if sleep_time > 0:
                    time.sleep(sleep_time)
                    
    except KeyboardInterrupt:
        pass
    finally:
        running = False
        csv_file.close()
        
        # Включаем MAV дальномер обратно (если был включен)
        if enable_mav:
            gpio.set_mav_enabled(True)
        gpio.close()
        
        if lidar:
            lidar.close()
        
        # Останавливаем поток MAVLink дальномера
        if mav_reader:
            mav_reader.stop()
            mav_reader.join(timeout=2.0)
        
        if baro_conn:
            baro_conn.close()
    
    # Статистика
    total_time = time.time() - start_time
    actual_rate = count / total_time if total_time > 0 else 0
    
    print("\n" + "=" * 80)
    print("Статистика:")
    print(f"  Всего записей: {count}")
    print(f"  Время работы: {total_time:.2f} сек")
    print(f"  Фактическая частота: {actual_rate:.2f} Гц")
    print(f"  Данные сохранены в: {output_csv}")
    print("=" * 80)


def main():
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    parser = argparse.ArgumentParser(
        description="Синхронное чтение дальномеров и барометра с переключением GPIO",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры:
  python rangefinder_barometer_test.py \\
      --mav-rangefinder /dev/ttyS5:115200 \\
      --mav-baro udpin:127.0.0.1:14551 \\
      --lidar-port /dev/ttyS7 \\
      --gpio-chip gpiochip0 \\
      --gpio-line 17

  # 100 измерений с частотой 5 Гц
  python rangefinder_barometer_test.py -r 5 -n 100
"""
    )
    parser.add_argument(
        "--mav-rangefinder",
        default="/dev/ttyS9:115200",
        help="MAVLink дальномер: порт:baudrate (по умолчанию: /dev/ttyS5:115200)"
    )
    parser.add_argument(
        "--mav-baro",
        default="udpin:127.0.0.1:14551",
        help="MAVLink барометр URL (по умолчанию: udpin:127.0.0.1:14551)"
    )
    parser.add_argument(
        "--lidar-port", "-l",
        default="/dev/ttyS7",
        help="Порт LIDAR2000 (по умолчанию: /dev/ttyS7)"
    )
    parser.add_argument(
        "--lidar-baudrate",
        type=int,
        default=115200,
        help="Baudrate LIDAR2000 (по умолчанию: 115200)"
    )
    parser.add_argument(
        "--gpio-chip",
        default="gpiochip4",
        help="GPIO chip (по умолчанию: gpiochip4)"
    )
    parser.add_argument(
        "--gpio-line",
        type=int,
        default=11,
        help="GPIO line для управления MAV дальномером (по умолчанию: 17)"
    )
    parser.add_argument(
        "--gpio-active-low",
        action="store_true",
        help="Инверсная логика GPIO (active low)"
    )
    parser.add_argument(
        "--switch-delay",
        type=float,
        default=50.0,
        help="Задержка после переключения GPIO в мс (по умолчанию: 50)"
    )
    parser.add_argument(
        "--rate", "-r",
        type=float,
        default=1.0,
        help="Частота опроса в Гц (по умолчанию: 5)"
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Имя CSV файла (по умолчанию: rangefinder_test_YYYYMMDD_HHMMSS.csv)"
    )
    parser.add_argument(
        "--count", "-n",
        type=int,
        default=0,
        help="Максимальное количество записей, 0 = бесконечно (по умолчанию: 0)"
    )
    parser.add_argument(
        "--ground-altitude", "-g",
        type=float,
        default=172.0,
        help="Высота местоположения над уровнем моря в метрах (по умолчанию: 172)"
    )
    parser.add_argument(
        "--no-mav",
        action="store_true",
        help="Отключить MAVLink дальномер"
    )
    parser.add_argument(
        "--no-lidar",
        action="store_true",
        help="Отключить LIDAR2000"
    )
    parser.add_argument(
        "--no-gpio-switch",
        action="store_true",
        help="Отключить переключение GPIO (MAV датчик всегда включен)"
    )
    
    args = parser.parse_args()
    
    # Парсим подключение к MAVLink дальномеру
    mav_rf_conn, mav_rf_baud = parse_serial_connection(args.mav_rangefinder)
    
    # Генерируем имя файла если не указано
    if args.output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = f"rangefinder_test_{timestamp}.csv"
    
    # Если MAV отключен - автоматически отключаем переключение GPIO
    enable_mav = not args.no_mav
    enable_gpio_switch = not args.no_gpio_switch
    if not enable_mav:
        enable_gpio_switch = False
    
    run_test(
        mav_rangefinder_conn=mav_rf_conn,
        mav_rangefinder_baud=mav_rf_baud,
        mav_baro_url=args.mav_baro,
        lidar_port=args.lidar_port,
        lidar_baudrate=args.lidar_baudrate,
        gpio_chip=args.gpio_chip,
        gpio_line=args.gpio_line,
        gpio_active_high=not args.gpio_active_low,
        rate_hz=args.rate,
        output_csv=args.output,
        max_count=args.count,
        ground_altitude=args.ground_altitude,
        switch_delay_ms=args.switch_delay,
        enable_mav=enable_mav,
        enable_lidar=not args.no_lidar,
        enable_gpio_switch=enable_gpio_switch,
    )


if __name__ == "__main__":
    main()
