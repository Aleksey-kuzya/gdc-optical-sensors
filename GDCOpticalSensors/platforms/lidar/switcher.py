"""
Контроллер переключения между MAVLink и UART лидарами.

Логика:
- Если MAVLink лидар показывает > threshold_cm: выключить MAV (GPIO), опрашивать UART
- Если UART лидар показывает < threshold_cm: включить MAV (GPIO), использовать MAV
"""

import time
from enum import Enum
from typing import Optional, Tuple

from GDCOpticalSensors.core.logger import get_logger, logging
from GDCOpticalSensors.platforms.types.data import RangefinderData

try:
    import gpiod
    HAS_GPIOD = True
    # Определяем версию gpiod API
    if hasattr(gpiod, 'LineSettings'):
        GPIOD_V2 = True
    else:
        GPIOD_V2 = False
except ImportError:
    HAS_GPIOD = False
    GPIOD_V2 = False

try:
    from GDCOpticalSensors.core.base.lidar2000 import (
        Lidar2000,
        LidarError,
        LidarTimeoutError,
    )
    HAS_LIDAR2000 = True
except ImportError:
    HAS_LIDAR2000 = False


class ActiveLidar(Enum):
    """Текущий активный лидар."""
    MAV = "mav"
    UART = "uart"


class LidarSwitchController:
    """
    Контроллер переключения между MAVLink и UART лидарами.
    
    Логика:
    - Если MAVLink лидар показывает > threshold_cm: выключить MAV (GPIO), опрашивать UART
    - Если UART лидар показывает < threshold_cm: включить MAV (GPIO), использовать MAV
    """

    def __init__(self, config):
        self.logger = get_logger("LidarSwitchController")
        self.logger.setLevel(logging.INFO)
        
        self._cfg_lidar = config.rangefinder.lidar2000
        self._cfg_gpio = config.rangefinder.mav_gpio
        self._cfg_switch = config.rangefinder.switcher
        self._cfg_selector = config.rangefinder.selector
        
        self._active = ActiveLidar.MAV
        self._gpio_chip = None
        self._gpio_line = None
        self._gpio_enabled = False
        self._uart_lidar = None
        
        # Для отслеживания состояния
        self._last_mav_data: Optional[Tuple[RangefinderData, float]] = None
        self._last_mav_time: float = 0.0  # Время последнего пакета от MAV
        self._last_uart_time: float = 0.0  # Время последнего опроса UART
        self._last_valid_uart_data: Optional[RangefinderData] = None  # Последнее валидное значение от UART
        self._last_switch_time = 0.0
        self._min_switch_interval_s = 1.0
        self._min_uart_interval_s = 0.1  # Минимум 50мс между опросами UART
        self._log_counter = 0
        self._log_every_n_messages = 10  # Логировать каждое N-ное сообщение (легко настроить)
        self._mav_timeout_s = self._cfg_switch.mav_timeout_ms / 1000.0
        
        # Защита от ложных срабатываний при переключении UART -> MAV
        self._uart_low_consecutive_count = 0  # Счетчик последовательных "малых" измерений
        self._uart_low_required_count = 5  # Требуется 5 измерений подряд для переключения

    def open(self):
        """Инициализация контроллера."""
        # Инициализация GPIO
        if self._cfg_gpio.enabled and HAS_GPIOD:
            try:
                if GPIOD_V2:
                    # gpiod v2.x API
                    from gpiod.line import Direction, Value
                    chip = gpiod.Chip(self._cfg_gpio.gpio_chip)
                    line_settings = gpiod.LineSettings(
                        direction=Direction.OUTPUT,
                        output_value=Value.ACTIVE if self._cfg_gpio.active_high else Value.INACTIVE
                    )
                    line_config = {self._cfg_gpio.gpio_line: line_settings}
                    self._gpio_line = chip.request_lines(
                        consumer="lidar_switcher",
                        config=line_config
                    )
                    self._gpio_chip = chip
                else:
                    # gpiod v1.x API
                    self._gpio_chip = gpiod.Chip(self._cfg_gpio.gpio_chip)
                    self._gpio_line = self._gpio_chip.get_line(self._cfg_gpio.gpio_line)
                    self._gpio_line.request(consumer="lidar_switcher", type=gpiod.LINE_REQ_DIR_OUT)
                
                self._gpio_enabled = True
                self.logger.info("GPIO открыт: %s line %d (API v%s)", 
                               self._cfg_gpio.gpio_chip, self._cfg_gpio.gpio_line, 
                               "2.x" if GPIOD_V2 else "1.x")
            except Exception as e:
                self.logger.error("Ошибка открытия GPIO: %s", e)
        elif self._cfg_gpio.enabled and not HAS_GPIOD:
            self.logger.warning("gpiod не установлен, GPIO управление недоступно")
        
        # Инициализация UART лидара
        if self._cfg_lidar.enabled and HAS_LIDAR2000:
            try:
                self._uart_lidar = Lidar2000(
                    port=self._cfg_lidar.device,
                    baudrate=self._cfg_lidar.baudrate,
                    timeout=self._cfg_lidar.timeout,
                    validate_checksum=self._cfg_lidar.validate_checksum,
                )
                self.logger.info("UART лидар инициализирован на %s", self._cfg_lidar.device)
            except Exception as e:
                self.logger.error("Ошибка инициализации UART лидара: %s", e)
        elif self._cfg_lidar.enabled and not HAS_LIDAR2000:
            self.logger.warning("Lidar2000 модуль недоступен")
        
        # Начальное состояние: MAV лидар включен
        self._set_mav_enabled(True)

    def close(self):
        """Закрытие контроллера."""
        if self._gpio_line:
            try:
                self._gpio_line.release()
            except Exception:
                pass
        if self._gpio_chip and GPIOD_V2:
            try:
                self._gpio_chip.close()
            except Exception:
                pass
        if self._uart_lidar:
            try:
                self._uart_lidar.close()
            except Exception:
                pass

    def _set_mav_enabled(self, enabled: bool):
        """Включить/выключить MAVLink лидар через GPIO."""
        if not self._gpio_enabled:
            return
        try:
            if GPIOD_V2:
                # gpiod v2.x API
                from gpiod.line import Value
                if self._cfg_gpio.active_high:
                    value = Value.ACTIVE if enabled else Value.INACTIVE
                else:
                    value = Value.INACTIVE if enabled else Value.ACTIVE
                self._gpio_line.set_value(self._cfg_gpio.gpio_line, value)
            else:
                # gpiod v1.x API
                value = 1 if enabled else 0
                if not self._cfg_gpio.active_high:
                    value = 1 - value
                self._gpio_line.set_value(value)
            
            self.logger.info("MAV лидар %s (GPIO)", "включен" if enabled else "выключен")
        except Exception as e:
            self.logger.error("Ошибка установки GPIO: %s", e)

    def _switch_to(self, lidar: ActiveLidar):
        """Переключиться на указанный лидар."""
        if self._active == lidar:
            return
        
        now = time.perf_counter()
        if now - self._last_switch_time < self._min_switch_interval_s:
            return  # Слишком быстрое переключение
        
        self._active = lidar
        self._last_switch_time = now
        
        if lidar == ActiveLidar.MAV:
            self.logger.info("Переключение на MAV лидар")
            self._set_mav_enabled(True)
        else:
            self.logger.info("Переключение на UART лидар")
            self._set_mav_enabled(False)

    def _request_uart_measurement(self) -> Optional[RangefinderData]:
        """Запросить одиночное измерение с UART лидара."""
        if not self._uart_lidar:
            return None
        
        # Rate limiting - не опрашиваем слишком часто
        now = time.perf_counter()
        if (now - self._last_uart_time) < self._min_uart_interval_s:
            return None
        self._last_uart_time = now
        
        try:
            measurement = self._uart_lidar.single_measure()
            if not measurement.ok or measurement.distance_m is None:
                # Если измерение не удалось, вернуть предыдущее валидное значение
                return self._last_valid_uart_data
            
            distance_cm = int(measurement.distance_m * 100)
            
            # Если пришёл 0, вернуть предыдущее валидное значение
            if distance_cm == 0:
                return self._last_valid_uart_data
            
            distance_cm = max(
                self._cfg_lidar.min_distance_cm,
                min(distance_cm, self._cfg_lidar.max_distance_cm)
            )
            
            # Создаём новые данные
            new_data = RangefinderData(
                time_usec=int(time.time() * 1e6),
                sensor_id=self._cfg_lidar.sensor_id,
                distance_cm=distance_cm,
                min_distance_cm=self._cfg_lidar.min_distance_cm,
                max_distance_cm=self._cfg_lidar.max_distance_cm,
                orientation=self._cfg_lidar.orientation,
                covariance=self._cfg_lidar.covariance,
                sensor_type=self._cfg_lidar.sensor_type,
                quality=self._cfg_lidar.signal_quality,
                source="lidar2000",
            )
            
            # Сохраняем как последнее валидное значение
            self._last_valid_uart_data = new_data
            return new_data
        except (LidarTimeoutError if HAS_LIDAR2000 else Exception):
            # При таймауте вернуть предыдущее валидное значение
            return self._last_valid_uart_data
        except (LidarError if HAS_LIDAR2000 else Exception) as e:
            self.logger.error("Ошибка UART лидара: %s", e)
            return self._last_valid_uart_data
        except Exception as e:
            self.logger.error("Неожиданная ошибка UART лидара: %s", e)
            return self._last_valid_uart_data

    def handle_mav_data(self, data: RangefinderData, arrival_ts: float) -> Optional[RangefinderData]:
        """
        Обработка данных от MAVLink лидара.
        
        Вызывается когда приходят данные от MAVLink optical flow.
        Реализует логику переключения MAV → UART при большой дистанции.
        
        Args:
            data: Данные от MAVLink дальномера
            arrival_ts: Время получения
            
        Returns:
            RangefinderData для отправки или None
        """
        self._log_counter += 1
        should_log = (self._log_counter % self._log_every_n_messages) == 0
        
        # Если автопереключение выключено - старая логика
        if not self._cfg_switch.enabled:
            # Просто пропускаем MAV данные если они ненулевые
            if data.source == "mav_of":
                self._last_mav_data = (data, arrival_ts)
                if data.distance_cm != 0:
                    if should_log:
                        self.logger.info("MAV лидар: distance_cm=%s (switcher disabled)", data.distance_cm)
                    return data
            return None
        
        # Автопереключение включено
        threshold_up = self._cfg_switch.switch_to_uart_threshold_cm
        threshold_down = self._cfg_switch.switch_to_mav_threshold_cm
        hysteresis = self._cfg_switch.hysteresis_cm
        
        if data.source == "mav_of":
            self._last_mav_data = (data, arrival_ts)
            self._last_mav_time = time.perf_counter()
            mav_distance = data.distance_cm
            
            if self._active == ActiveLidar.MAV:
                # Сейчас активен MAV лидар
                if mav_distance > threshold_up + hysteresis:
                    # MAV показывает далеко -> переключаемся на UART
                    self._switch_to(ActiveLidar.UART)
                    self._uart_low_consecutive_count = 0  # Сброс счетчика при переключении на UART
                    uart_data = self._request_uart_measurement()
                    if should_log:
                        self.logger.info("Переключение MAV->UART: mav=%s, uart=%s", 
                                       mav_distance, uart_data.distance_cm if uart_data else "N/A")
                    return uart_data if uart_data else None
                elif mav_distance == 0:
                    # MAV показывает 0 -> пробуем UART без переключения GPIO
                    uart_data = self._request_uart_measurement()
                    if uart_data:
                        if should_log:
                            self.logger.info("MAV=0, используем UART: %s", uart_data.distance_cm)
                        return uart_data
                    return None
                else:
                    # Продолжаем использовать MAV
                    if should_log:
                        self.logger.info("MAV лидар: distance_cm=%s", mav_distance)
                    return data
            else:
                # Сейчас активен UART лидар, но пришли данные от MAV
                # (MAV всё ещё шлёт данные даже когда выключен по GPIO?)
                uart_data = self._request_uart_measurement()
                if uart_data:
                    if uart_data.distance_cm < threshold_down - hysteresis:
                        # UART показывает близко -> увеличиваем счетчик
                        self._uart_low_consecutive_count += 1
                        
                        if self._uart_low_consecutive_count >= self._uart_low_required_count:
                            # 5 измерений подряд < порога -> переключаемся на MAV
                            self._switch_to(ActiveLidar.MAV)
                            self._uart_low_consecutive_count = 0  # Сброс счетчика
                            if should_log:
                                self.logger.info("Переключение UART->MAV: uart=%s (5 измерений < %s см)", 
                                               uart_data.distance_cm, threshold_down - hysteresis)
                            # Вернём MAV данные (они начнут приходить нормально)
                            return data if data.distance_cm != 0 else uart_data
                        else:
                            # Ещё не накопилось 5 измерений
                            if should_log:
                                self.logger.info("UART лидар: distance_cm=%s (счетчик низких: %d/5)", 
                                               uart_data.distance_cm, self._uart_low_consecutive_count)
                            return uart_data
                    else:
                        # UART показывает >= порога -> сброс счетчика
                        self._uart_low_consecutive_count = 0
                        if should_log:
                            self.logger.info("UART лидар: distance_cm=%s (счетчик сброшен)", uart_data.distance_cm)
                        return uart_data
                else:
                    # UART не ответил
                    self._uart_low_consecutive_count = 0  # Сброс счетчика
                    if should_log:
                        self.logger.warning("UART не ответил, возвращаемся на MAV")
                    self._switch_to(ActiveLidar.MAV)
                    return data if data.distance_cm != 0 else None
        
        return None

    def handle_mav_timeout(self) -> Optional[RangefinderData]:
        """
        Обработка таймаута MAVLink лидара - переход на UART.
        
        Вызывается периодически. Если MAVLink лидар не отвечает дольше таймаута,
        опрашивает UART лидар напрямую.
        
        Реализует логику переключения UART → MAV при малой дистанции.
        
        Returns:
            RangefinderData если есть данные от UART, иначе None
        """
        # UART лидар должен быть включен
        if not self._cfg_lidar.enabled or not self._uart_lidar:
            return None
        
        now = time.perf_counter()
        
        # Проверяем, не истёк ли таймаут MAVLink лидара
        mav_timed_out = (now - self._last_mav_time) > self._mav_timeout_s
        
        if mav_timed_out:
            # MAVLink лидар не отвечает - опрашиваем UART напрямую
            uart_data = self._request_uart_measurement()
            if uart_data:
                self._log_counter += 1
                should_log = (self._log_counter % self._log_every_n_messages) == 0
                
                # Логика переключения обратно на MAV
                if self._cfg_switch.enabled:
                    threshold_down = self._cfg_switch.switch_to_mav_threshold_cm
                    hysteresis = self._cfg_switch.hysteresis_cm
                    
                    if uart_data.distance_cm < threshold_down - hysteresis:
                        # UART показывает близко -> увеличиваем счетчик
                        self._uart_low_consecutive_count += 1
                        
                        if self._uart_low_consecutive_count >= self._uart_low_required_count:
                            # 5 измерений подряд < порога -> включаем MAV лидар
                            self._switch_to(ActiveLidar.MAV)
                            self._uart_low_consecutive_count = 0  # Сброс счетчика
                            if should_log:
                                self.logger.info("UART < %s см (5 измерений), включаем MAV лидар (GPIO)", 
                                               threshold_down - hysteresis)
                        elif should_log:
                            self.logger.info("UART < %s см (счетчик низких: %d/5)", 
                                           threshold_down - hysteresis, self._uart_low_consecutive_count)
                        # Продолжаем возвращать UART данные пока MAV не начнёт отвечать
                    else:
                        # UART показывает >= порога -> сброс счетчика
                        self._uart_low_consecutive_count = 0
                
                if should_log:
                    self.logger.info("MAV таймаут (%.1fs), UART: %s см, active=%s", 
                                   now - self._last_mav_time, uart_data.distance_cm, self._active.value)
                return uart_data
        
        return None

