"""
MavLinkFlightController - MAVLink implementation for flight controller.
"""

import time
from typing import Any, Dict, List, Tuple

from pymavlink import mavutil

from GDCOpticalSensors.config.optical_flow import OpticalFlowSyncConfigManager
from GDCOpticalSensors.core.base.mavlink import ThreadingMavLinkEntry
from GDCOpticalSensors.core.base.message import Message
from GDCOpticalSensors.platforms.mav.pymavlink import PyMavLinkEntry
from GDCOpticalSensors.platforms.types.data import CommandType, RangefinderData
from GDCOpticalSensors.core.logger import get_logger


class RangeSelector:
    """
    Выбор актуального дальномера:
    - если у MAVLink optical flow дальномер distance_cm != 0 -> берём его
    - если distance_cm == 0 -> берём UART-лидар (если есть валидный)
    - защита по свежести и качеству всё ещё учитывается.
    """

    def __init__(
        self,
        prefer_sensor_ids: List[int],
        max_age_s: float,
        min_quality: int,
    ):
        self._max_age_s = max_age_s
        self._min_quality = min_quality
        self._last_mav: Tuple[RangefinderData, float] | None = None
        self._last_uart: Tuple[RangefinderData, float] | None = None
        self._last_published: Tuple[int, int] | None = None
        self._prefer_sensor_ids = prefer_sensor_ids or []
        self.logger = get_logger("RangeSelector")
        self._log_counter = 0

    def update(
        self, data: RangefinderData, arrival_ts: float
    ) -> RangefinderData | None:
        now = time.perf_counter()

        if data.source == "mav_of":
            self._last_mav = (data, arrival_ts)
        else:
            self._last_uart = (data, arrival_ts)

        selected = self._select(now)
        if selected is None:
            return None

        if self._last_published is None or (
            selected.sensor_id != self._last_published[0]
            or selected.time_usec != self._last_published[1]
        ):
            self._last_published = (selected.sensor_id, selected.time_usec)
            return selected
        return None

    def _is_valid(self, item: Tuple[RangefinderData, float], now: float) -> bool:
        data, ts = item
        if now - ts > self._max_age_s:
            return False
        if data.quality is not None and data.quality < self._min_quality:
            return False
        return True

    def _select(self, now: float) -> RangefinderData | None:
        mav_valid = (
            self._last_mav if self._last_mav and self._is_valid(self._last_mav, now) else None
        )
        uart_valid = (
            self._last_uart if self._last_uart and self._is_valid(self._last_uart, now) else None
        )

        # Правило приоритета: ненулевой mav_of, иначе UART
        self._log_counter += 1
        should_log = (self._log_counter % 100) == 0
        
        if mav_valid and mav_valid[0].distance_cm != 0:
            if should_log:
                self.logger.error("distance from mav with distance_cm == {}".format(mav_valid[0].distance_cm))
            return mav_valid[0]
        if uart_valid:
            if should_log:
                self.logger.error("distance from uart with distance_cm == {}".format(uart_valid[0].distance_cm))
            return uart_valid[0]
        if mav_valid:
            if should_log:
                self.logger.error("distance from mav with distance_cm == 0")
            return mav_valid[0]
        return None


class MavLinkFlightController(PyMavLinkEntry, ThreadingMavLinkEntry):
    """MavLink flight controller."""

    def __init__(
        self,
        *args,
        **kwargs,
    ):
        """Initialize MavLinkFlightController.
        Args:
            *args: Additional arguments
            **kwargs: Additional keyword arguments
        """
        super().__init__(*args, **kwargs, heartbeat_wait=True)
        self._fc_online_last_time_s: float = None
        self._fc_online: bool = True
        self._heartbeat_timeout_s: float = 5.0
        self._previous_armed: bool = False
        self._armed: bool = False

        config = OpticalFlowSyncConfigManager.load()
        selector_cfg = config.rangefinder.selector
        self._range_selector = RangeSelector(
            prefer_sensor_ids=list(selector_cfg.prefer_sensor_ids),
            max_age_s=selector_cfg.max_age_ms / 1000.0,
            min_quality=selector_cfg.min_quality,
        )
        
        # Сохраняем конфиг лидара для использования min/max при отправке
        self._lidar_config = config.rangefinder.lidar2000

    def open(self):
        """Open the connection to the flight controller."""
        super().open()

        # Base callbacks
        self.add_callback(
            "heartbeat",
            1,
            self._send_heartbeat_callback,
        )
        self.add_mav_reader_callback(
            mavutil.mavlink.MAVLINK_MSG_ID_HEARTBEAT,
            10,
            self._handler_heartbeat_callback,
        )
        self.add_callback(
            "mailbox",
            200,
            self._mailbox_callback,
        )
        self.add_callback(
            "check_fc_online",
            1,
            self._check_fc_online,
        )
        self.add_callback(
            "optical_flow_control",
            2,
            self._optical_flow_control_callback,
        )

    @classmethod
    def get_config(cls) -> Dict[str, Any]:
        """Get configuration for flight controller."""
        return OpticalFlowSyncConfigManager.load().fc

    def _send_heartbeat_callback(self):
        """Send heartbeat to flight controller."""
        self._conn.mav.heartbeat_send(
            mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
            mavutil.mavlink.MAV_AUTOPILOT_INVALID,
            0,
            0,
            mavutil.mavlink.MAV_STATE_ACTIVE,
        )

    def _check_fc_online(self):
        """Check if flight controller is online."""
        is_online = self._fc_online_last_time_s is not None
        if is_online:
            dt = time.time() - self._fc_online_last_time_s
            is_online = dt < self._heartbeat_timeout_s

        if is_online != self._fc_online:
            self._fc_online = is_online
            status = "online" if is_online else "offline"
            self.logger.warning("Flight controller is {0}".format(status))

    def _optical_flow_control_callback(self):
        """Control optical flow."""
        if self._previous_armed != self._armed:
            self._previous_armed = self._armed
            if self._armed:
                cmd_type = CommandType.RESUME
            else:
                cmd_type = CommandType.SUSPEND
            self._mailbox.put_output(
                Message(type="command", data=cmd_type),
            )

    def _handler_heartbeat_callback(self, msg):
        """Handler heartbeat message from flight controller."""
        valid_id = mavutil.mavlink.MAVLINK_MSG_ID_HEARTBEAT
        if hasattr(msg, "id") and msg.id == valid_id:
            self._fc_online_last_time_s = time.time()

            # Check is vehicle is armed or disarmed
            if hasattr(msg, "base_mode"):
                if msg.base_mode == 209:
                    armed = True
                elif msg.base_mode == 81:
                    armed = False
                else:
                    return

                if armed != self._armed:
                    self._armed = armed
                    status = "ARMED" if armed else "DISARMED"
                    self.logger.info(f"Vehicle status changed: {status}")
            return

    def _mailbox_callback(self):
        """Handle mailbox message from flight controller."""
        msg = self._mailbox.get_input_wait()
        if msg is None:
            return
        msg_type = msg.get_type()
        # self.logger.info("input mailbox: {0}".format(msg_type))
        if msg_type == "rangefinder":
            self._handle_rangefinder(msg)
            return

        if msg_type in ["optical_flow", "optical_flow_camera"]:
            msg_to_mavlink = self._conn.mav.optical_flow_encode(
                time_usec=int(msg.get_timestamp() * 1e3),
                sensor_id=0,
                flow_x=int(msg.get_data().flow_x * 100),
                flow_y=int(msg.get_data().flow_y * 100),
                flow_comp_m_x=0,
                flow_comp_m_y=0,
                ground_distance=0,
                quality=245,
            )
            self._conn.mav.send(msg_to_mavlink)

    def _handle_rangefinder(self, msg: Message):
        """Обработка сообщений от нескольких дальномеров."""
        candidate = msg.get_data()
        
        # Проверяем, является ли это кортежем (RangefinderData, оригинальное_MAVLink_сообщение)
        # от optical flow устройства
        original_mav_msg = None
        if isinstance(candidate, tuple) and len(candidate) == 2:
            data, original_mav_msg = candidate
            if not isinstance(data, RangefinderData):
                # Если первый элемент не RangefinderData, попробуем конвертировать
                data = self._rangefinder_from_mavlink(candidate[0], msg.get_timestamp())
        elif isinstance(candidate, RangefinderData):
            data = candidate
        else:
            # Если это уже готовое MAVLink сообщение (старый формат)
            if hasattr(candidate, "msgname") and candidate.msgname == "DISTANCE_SENSOR":
                original_mav_msg = candidate
            data = self._rangefinder_from_mavlink(candidate, msg.get_timestamp())

        if data is None:
            self.logger.warning("Не удалось извлечь RangefinderData из сообщения")
            return

        self.logger.debug("Обработка rangefinder: source=%s, distance_cm=%s, sensor_id=%s", 
                         data.source, data.distance_cm, data.sensor_id)

        selected = self._range_selector.update(data, msg.get_timestamp())
        if selected is None:
            self.logger.debug("Селектор не выбрал источник (возможно, дубликат или нет валидных данных)")
            return

        # Если выбран источник от MAV optical flow и у нас есть оригинальное сообщение,
        # модифицируем min/max согласно логике и отправляем
        if selected.source == "mav_of" and original_mav_msg is not None:
            try:
                min_distance, max_distance = self._calculate_min_max_distances(selected)
                
                # Создаём новое сообщение с модифицированными min/max
                modified_msg = self._conn.mav.distance_sensor_encode(
                    time_boot_ms=original_mav_msg.time_boot_ms,
                    min_distance=min_distance,
                    max_distance=max_distance,
                    current_distance=original_mav_msg.current_distance,
                    type=original_mav_msg.type,
                    id=original_mav_msg.id,
                    orientation=original_mav_msg.orientation,
                    covariance=original_mav_msg.covariance,
                )
                self._conn.mav.send(modified_msg)
            except Exception as e:  # noqa: BLE001
                self.logger.error("Не удалось отправить модифицированное MAVLink сообщение: %s", e)
        else:
            # Для UART лидара или если нет оригинального сообщения - формируем новое
            self._send_rangefinder(selected)

    def _calculate_min_max_distances(self, data: RangefinderData) -> tuple[int, int]:
        """
        Вычисляет min/max расстояния с учётом конфига UART лидара.
        
        Если UART лидар включен - комбинирует min/max из конфига и из данных:
        - max = max(макс_конфиг_UART, макс_из_пакета)
        - min = min(мин_конфиг_UART, мин_из_пакета)
        Если UART лидар выключен - берёт min/max из данных источника.
        
        Возвращает кортеж (min_distance, max_distance) ограниченные до uint16 (0..65535).
        """
        if self._lidar_config.enabled:
            # Комбинируем: max берём больший, min берём меньший (более строгий)
            min_distance_cm = min(self._lidar_config.min_distance_cm, data.min_distance_cm)
            max_distance_cm = max(self._lidar_config.max_distance_cm, data.max_distance_cm)
        else:
            min_distance_cm = data.min_distance_cm
            max_distance_cm = data.max_distance_cm
        
        # Ограничиваем до uint16 (0..65535 см) согласно MAVLink спецификации
        min_distance = max(0, min(65535, int(min_distance_cm)))
        max_distance = max(0, min(65535, int(max_distance_cm)))
        
        return min_distance, max_distance

    def _rangefinder_from_mavlink(
        self, mav_msg, arrival_ts: float
    ) -> RangefinderData | None:
        if mav_msg is None:
            return None

        sensor_id = getattr(mav_msg, "id", getattr(mav_msg, "sensor_id", 0))
        time_usec = getattr(mav_msg, "time_usec", None)
        if time_usec is None and hasattr(mav_msg, "time_boot_ms"):
            time_usec = int(getattr(mav_msg, "time_boot_ms", 0) * 1000)
        if time_usec is None:
            time_usec = int(arrival_ts * 1e6)

        min_distance_cm = int(getattr(mav_msg, "min_distance", 1) or 1)
        max_distance_cm = int(getattr(mav_msg, "max_distance", 4000) or 4000)
        distance_cm = int(getattr(mav_msg, "current_distance", 0))
        distance_cm = max(min_distance_cm, min(distance_cm, max_distance_cm))

        return RangefinderData(
            time_usec=int(time_usec),
            sensor_id=int(sensor_id),
            distance_cm=distance_cm,
            min_distance_cm=min_distance_cm,
            max_distance_cm=max_distance_cm,
            orientation=int(getattr(mav_msg, "orientation", 0)),
            covariance=int(getattr(mav_msg, "covariance", 0)),
            sensor_type=int(getattr(mav_msg, "type", 0)),
            quality=getattr(
                mav_msg,
                "signal_quality",
                getattr(mav_msg, "quality", None),
            ),
            source=getattr(mav_msg, "source", None),
        )

    def _send_rangefinder(self, data: RangefinderData):
        try:
            # Ограничиваем time_boot_ms до uint32 (0..4294967295)
            # Если time_usec очень большой (абсолютное время), используем остаток от деления
            time_boot_ms_raw = data.time_usec // 1000
            # Используем битовую маску для uint32
            time_boot_ms = time_boot_ms_raw & 0xFFFFFFFF
            if time_boot_ms < 0:
                time_boot_ms = 0
            
            min_distance, max_distance = self._calculate_min_max_distances(data)
            current_distance = max(0, min(65535, int(data.distance_cm)))
            
            # Ограничиваем остальные параметры
            sensor_type = max(0, min(255, int(data.sensor_type)))
            sensor_id = max(0, min(255, int(data.sensor_id)))
            orientation = max(0, min(360, int(data.orientation)))  # MAV_SENSOR_ORIENTATION
            covariance = max(0, min(255, int(data.covariance)))
            
            self._conn.mav.distance_sensor_send(
                time_boot_ms=time_boot_ms,
                min_distance=min_distance,
                max_distance=max_distance,
                current_distance=current_distance,
                type=sensor_type,
                id=sensor_id,
                orientation=orientation,
                covariance=covariance,
            )
        except Exception as e:  # noqa: BLE001
            self.logger.error(
                "Не удалось отправить дальномер: %s. "
                "Данные: time_usec=%s, time_boot_ms_raw=%s, distance_cm=%s, min=%s, max=%s",
                e, data.time_usec, data.time_usec // 1000, data.distance_cm, 
                data.min_distance_cm, data.max_distance_cm
            )
