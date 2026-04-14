"""
MavLinkFlightController - MAVLink implementation for flight controller.
"""

import csv
import os
import time
from typing import Any, Dict

from pymavlink import mavutil

from GDCOpticalSensors.config.optical_flow import OpticalFlowSyncConfigManager
from GDCOpticalSensors.core.base.mavlink import (
    MavLinkEntry,
    ThreadingMavLinkEntry,
)
from GDCOpticalSensors.core.base.message import Message
from GDCOpticalSensors.platforms.lidar.switcher import (
    RangefinderFusionController,
)
from GDCOpticalSensors.platforms.mav.pymavlink import PyMavLinkEntry
from GDCOpticalSensors.platforms.types.data import (
    CommandType,
    GPSData,
    IMUData,
    LedControlInputData,
    PressureData,
    RangefinderData,
)
from GDCOpticalSensors.utils.csv_logs import (
    append_combined_csv_row_by_path,
    resolve_csv_log_path,
)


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
        # Извлекаем параметры, не передаваемые в MavLinkEntry, из kwargs перед
        # super()
        reconnect_enabled = kwargs.pop("reconnect_enabled", True)
        reconnect_timeout_s = kwargs.pop("reconnect_timeout_s", 3.0)
        reconnect_delay_s = kwargs.pop("reconnect_delay_s", 2.0)

        super().__init__(*args, **kwargs, heartbeat_wait=True)
        self._fc_online_last_time_s: float = None
        self._fc_online: bool = True
        self._heartbeat_timeout_s: float = 5.0
        self._previous_armed: bool = False
        self._armed: bool = False
        self._of_command_resend_period_s: float = 1.0
        self._last_of_command_type: CommandType | None = None
        self._last_of_command_sent_s: float | None = None
        self._last_optical_flow_x: int | None = None
        self._last_optical_flow_y: int | None = None
        self._last_optical_flow_quality: int | None = None
        self._last_optical_flow_time_usec: int | None = None
        self._last_optical_flow_sent_monotonic_s: float | None = None
        # Время от поступления кадра в алгоритм (launcher) до отправки на
        # полётник (мс)
        self._last_frame_to_fc_latency_ms: float | None = None

        self._config = OpticalFlowSyncConfigManager.load()
        self._record_only_when_armed = bool(
            getattr(self._config.kernel.video_recording, "only_when_armed", False)
        )
        try:
            self._frame_latency_csv_path = resolve_csv_log_path(
                self._config,
                "frame_latency",
            )
        except Exception as e:
            self.logger.warning("Frame CSV logging disabled: %s", e)
            self._frame_latency_csv_path = None
        try:
            self._rangefinder_debug_csv_path = resolve_csv_log_path(
                self._config,
                "rangefinder_debug",
            )
        except Exception as e:
            self.logger.warning("Rangefinder CSV logging disabled: %s", e)
            self._rangefinder_debug_csv_path = None
        try:
            self._led_control_csv_path = resolve_csv_log_path(
                self._config,
                "led_control",
            )
        except Exception as e:
            self.logger.warning("LED control CSV logging disabled: %s", e)
            self._led_control_csv_path = None
        try:
            self._combined_csv_path = resolve_csv_log_path(
                self._config,
                "combined",
            )
        except Exception as e:
            self.logger.warning("Combined CSV logging disabled: %s", e)
            self._combined_csv_path = None

        # Параметры переподключения
        self._reconnect_enabled: bool = reconnect_enabled
        self._reconnect_timeout_s: float = reconnect_timeout_s
        self._reconnect_delay_s: float = reconnect_delay_s
        self._last_reconnect_attempt_s: float = None
        self._fc_offline_start_s: float = None

        # Контроллер fusion дальномеров (short/long)
        self._rangefinder_controller = RangefinderFusionController(
            self._config
        )
        self._quality_cfg = self._config.kernel.quality
        self._mavlink_force_static_quality = bool(
            getattr(self._quality_cfg, "mavlink_force_static_value", False)
        )
        self._mavlink_static_quality = int(
            getattr(self._quality_cfg, "static_value", 245)
        )
        self._led_cfg = self._config.kernel.led_control
        self._led_enabled: bool = bool(self._led_cfg.enabled)
        self._led_mode_value: int | None = (
            int(self._led_cfg.mode_auto) if self._led_enabled else None
        )
        self._led_mode_last_time_s: float | None = (
            time.monotonic() if self._led_enabled else None
        )
        self._led_input_last_time_s: float | None = None
        self._led_q_illum: float | None = None
        self._led_q_illum_ema: float | None = None
        self._led_brightness_norm: float | None = None
        self._led_pi_integral: float = 0.0
        self._led_pi_last_time_s: float | None = None
        self._led_pi_debug: dict[str, float] | None = None
        self._led_hagl_m: float | None = None
        self._led_hagl_last_time_s: float | None = None
        self._is_landing: bool | None = None
        self._led_landing_state_last_time_s: float | None = None
        self._led_fc_mode_name: str | None = None
        self._led_fc_mode_last_time_s: float | None = None
        self._led_last_pwm_sent: int | None = None
        self._led_last_send_time_s: float | None = None
        self._led_mode_switch_reset_pending: bool = False

    def open(self):
        """Open the connection to the flight controller."""
        super().open()

        # Инициализация контроллера дальномеров (GPIO one-shot)
        self._rangefinder_controller.open()

        # Base callbacks
        self.add_callback(
            "heartbeat",
            1,
            self._send_heartbeat_callback,
        )
        self.add_mav_reader_callback(
            ("HEARTBEAT", mavutil.mavlink.MAVLINK_MSG_ID_HEARTBEAT),
            10,
            self._handler_heartbeat_callback,
        )
        self.add_mav_reader_callback(
            ("RAW_IMU", mavutil.mavlink.MAVLINK_MSG_ID_RAW_IMU),
            10,
            self._handler_imu_callback,
        )
        self.add_mav_reader_callback(
            ("GPS_RAW_INT", mavutil.mavlink.MAVLINK_MSG_ID_GPS_RAW_INT),
            10,
            self._handler_gps_callback,
        )
        self.add_mav_reader_callback(
            (
                "SCALED_PRESSURE",
                mavutil.mavlink.MAVLINK_MSG_ID_SCALED_PRESSURE,
            ),
            10,
            self._handler_pressure_callback,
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
        self.add_callback(
            "rangefinder_status_log",
            2,
            self._log_rangefinder_status,
        )
        if self._led_enabled:
            if not bool(
                getattr(self._led_cfg, "rc_mode_switch_enabled", False)
            ):
                named_value_int_id = getattr(
                    mavutil.mavlink, "MAVLINK_MSG_ID_NAMED_VALUE_INT", None
                )
                if named_value_int_id is not None:
                    self.add_mav_reader_callback(
                        ("NAMED_VALUE_INT", named_value_int_id),
                        10,
                        self._handler_named_value_int_callback,
                    )
            else:
                rc_channels_id = getattr(
                    mavutil.mavlink, "MAVLINK_MSG_ID_RC_CHANNELS", None
                )
                if rc_channels_id is not None:
                    self.add_mav_reader_callback(
                        ("RC_CHANNELS", rc_channels_id),
                        10,
                        self._handler_rc_channels_callback,
                    )

            extended_sys_state_id = getattr(
                mavutil.mavlink,
                "MAVLINK_MSG_ID_EXTENDED_SYS_STATE",
                None,
            )
            if extended_sys_state_id is not None:
                self.add_mav_reader_callback(
                    ("EXTENDED_SYS_STATE", extended_sys_state_id),
                    10,
                    self._handler_extended_sys_state_callback,
                )

            self.add_callback(
                "led_control",
                20,
                self._led_control_callback,
            )
            self.logger.info(
                "LED control enabled: servo=%s mode_name=%s",
                self._led_cfg.servo_number,
                self._led_cfg.mode_name,
            )

    @classmethod
    def get_config(cls) -> Dict[str, Any]:
        """Get configuration for flight controller."""
        return OpticalFlowSyncConfigManager.load().fc

    @MavLinkEntry.callback(5.0)
    def _send_heartbeat_callback(self):
        """Send heartbeat to flight controller."""
        self._conn.mav.heartbeat_send(
            mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
            mavutil.mavlink.MAV_AUTOPILOT_INVALID,
            0,
            0,
            mavutil.mavlink.MAV_STATE_ACTIVE,
        )

    @MavLinkEntry.callback(5.0)
    def _check_fc_online(self):
        """Check if flight controller is online and reconnect if needed."""
        # ВАЖНО: используем монотонные часы для измерения интервалов, чтобы
        # NTP/скачки системного времени не провоцировали ложный
        # offline/reconnect.
        current_time = time.monotonic()
        is_online = self._fc_online_last_time_s is not None
        if is_online:
            dt = current_time - self._fc_online_last_time_s
            is_online = dt < self._heartbeat_timeout_s

        if is_online != self._fc_online:
            self._fc_online = is_online
            status = "online" if is_online else "offline"
            self.logger.warning("Flight controller is {0}".format(status))

            # Запоминаем момент перехода в offline
            if not is_online:
                self._fc_offline_start_s = current_time
            else:
                # При восстановлении соединения сбрасываем таймеры
                self._fc_offline_start_s = None
                self._last_reconnect_attempt_s = None

        # Проверяем необходимость переподключения
        if not is_online and self._reconnect_enabled:
            self._try_reconnect(current_time)

    def _try_reconnect(self, current_time: float):
        """Попытка переподключения при потере соединения.

        Args:
            current_time: Текущее время в секундах.
        """
        # Проверяем, прошло ли достаточно времени с момента потери соединения
        if self._fc_offline_start_s is None:
            self._fc_offline_start_s = current_time
            return

        offline_duration = current_time - self._fc_offline_start_s
        if offline_duration < self._reconnect_timeout_s:
            return

        # Проверяем, прошла ли задержка с последней попытки переподключения
        if self._last_reconnect_attempt_s is not None:
            time_since_last_attempt = (
                current_time - self._last_reconnect_attempt_s
            )
            if time_since_last_attempt < self._reconnect_delay_s:
                return

        # Пытаемся переподключиться
        self._last_reconnect_attempt_s = current_time
        self.logger.warning(
            "No heartbeat for {0:.1f}s, "
            "attempting reconnect...".format(offline_duration),
        )

        if self.reconnect():
            self.logger.info("Reconnect initiated, waiting for heartbeat...")
            # Сбрасываем время offline для нового цикла ожидания
            self._fc_offline_start_s = current_time
        else:
            self.logger.error("Reconnect failed, will retry...")

    @MavLinkEntry.callback(5.0)
    def _optical_flow_control_callback(self):
        """Control optical flow."""
        now_s = time.monotonic()
        cmd_type = CommandType.RESUME if self._armed else CommandType.SUSPEND

        state_changed = self._previous_armed != self._armed
        periodic_due = (
            self._last_of_command_sent_s is None
            or now_s - self._last_of_command_sent_s
            >= self._of_command_resend_period_s
        )
        command_changed = cmd_type != self._last_of_command_type

        if state_changed or periodic_due or command_changed:
            self._previous_armed = self._armed
            self._mailbox.put_output(
                Message(type="command", data=cmd_type),
            )
            self._last_of_command_type = cmd_type
            self._last_of_command_sent_s = now_s

    @MavLinkEntry.callback(5.0)
    def _handler_heartbeat_callback(self, msg):
        """Handler heartbeat message from flight controller."""
        valid_id = mavutil.mavlink.MAVLINK_MSG_ID_HEARTBEAT
        if hasattr(msg, "id") and msg.id == valid_id:
            sysid = msg.get_srcSystem()
            compid = msg.get_srcComponent()
            if sysid != 1 or compid != 1:
                return

            # Монотонное время для watchdog'а/таймаутов
            self._fc_online_last_time_s = time.monotonic()
            if self._led_enabled:
                mode_name = str(mavutil.mode_string_v10(msg) or "").upper()
                if mode_name and mode_name != self._led_fc_mode_name:
                    self.logger.info("FC flight mode updated: %s", mode_name)
                self._led_fc_mode_name = mode_name
                self._led_fc_mode_last_time_s = self._fc_online_last_time_s

            # Check is vehicle is armed or disarmed
            if hasattr(msg, "base_mode"):
                if msg.base_mode & 0x80:
                    armed = True
                else:
                    armed = False

                if armed != self._armed:
                    self._armed = armed
                    status = "ARMED" if armed else "DISARMED"
                    self.logger.info(f"Vehicle status changed: {status}")
            return

    @MavLinkEntry.callback(5.0)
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

        if msg_type == "led_control_input":
            self._handle_led_control_input(msg)
            return

        if msg_type in ["optical_flow", "optical_flow_camera"]:
            self._process_optical_flow_message(msg)

    @MavLinkEntry.callback(5.0, False)
    def _handler_named_value_int_callback(self, msg):
        if not self._led_enabled:
            return
        if bool(getattr(self._led_cfg, "rc_mode_switch_enabled", False)):
            return

        name_raw = getattr(msg, "name", "")
        if isinstance(name_raw, bytes):
            name = name_raw.decode("utf-8", errors="ignore").rstrip("\x00")
        else:
            name = str(name_raw).rstrip("\x00")
        if name != self._led_cfg.mode_name:
            return

        value = int(getattr(msg, "value", 0))
        if value != self._led_mode_value:
            self.logger.info("LED mode updated: value=%s", value)
            self._reset_led_pi_state()
            self._led_mode_switch_reset_pending = True
        self._led_mode_value = value
        self._led_mode_last_time_s = time.monotonic()

    @MavLinkEntry.callback(5.0, False)
    def _handler_rc_channels_callback(self, msg):
        if not self._led_enabled:
            return
        if not bool(getattr(self._led_cfg, "rc_mode_switch_enabled", False)):
            return

        channel = int(getattr(self._led_cfg, "rc_mode_channel", 0))
        if channel <= 0:
            return
        pwm = getattr(msg, f"chan{channel}_raw", None)
        if pwm is None:
            return
        pwm = int(pwm)
        if pwm <= 0:
            return

        mapped_mode_value = self._mode_value_from_rc_pwm(pwm)
        if mapped_mode_value is None:
            return
        if mapped_mode_value != self._led_mode_value:
            self.logger.info(
                "LED mode updated from RC channel: chan=%s pwm=%s mode=%s",
                channel,
                pwm,
                self._mode_name_from_value(mapped_mode_value),
            )
            self._reset_led_pi_state()
            self._led_mode_switch_reset_pending = True
        self._led_mode_value = mapped_mode_value
        self._led_mode_last_time_s = time.monotonic()

    @MavLinkEntry.callback(5.0, False)
    def _handler_extended_sys_state_callback(self, msg):
        if not self._led_enabled:
            return

        landed_state = getattr(msg, "landed_state", None)
        if landed_state is None:
            return

        landing_value = getattr(
            mavutil.mavlink,
            "MAV_LANDED_STATE_LANDING",
            4,
        )
        self._is_landing = int(landed_state) == int(landing_value)
        self._led_landing_state_last_time_s = time.monotonic()

    def _handle_led_control_input(self, msg: Message):
        if not self._led_enabled:
            return

        data = msg.get_data()
        if not isinstance(data, LedControlInputData):
            return

        now = time.monotonic()
        self._led_input_last_time_s = now

        if data.q_illum is not None:
            q_illum = max(0.0, min(1.0, float(data.q_illum)))
            if self._led_q_illum_ema is None:
                self._led_q_illum_ema = q_illum
            else:
                alpha = float(self._led_cfg.q_illum_alpha)
                self._led_q_illum_ema = (
                    1.0 - alpha
                ) * self._led_q_illum_ema + alpha * q_illum
            self._led_q_illum = self._led_q_illum_ema

        if data.brightness_norm is not None:
            self._led_brightness_norm = max(
                0.0, min(1.0, float(data.brightness_norm))
            )

        if data.hagl_m is not None:
            self._led_hagl_m = float(data.hagl_m)
            self._led_hagl_last_time_s = now

        if data.is_landing is not None:
            self._is_landing = bool(data.is_landing)
            self._led_landing_state_last_time_s = now

    @MavLinkEntry.callback(5.0)
    def _led_control_callback(self):
        if not self._led_enabled:
            return

        now = time.monotonic()
        target_pwm, mode_name, reason = self._compute_led_target_pwm(now)
        if target_pwm is None:
            return

        need_send = (
            self._led_last_pwm_sent is None
            or target_pwm != self._led_last_pwm_sent
            or self._led_last_send_time_s is None
            or (now - self._led_last_send_time_s)
            >= (float(self._led_cfg.keepalive_ms) / 1000.0)
        )
        if not need_send:
            return

        is_keepalive = (
            self._led_last_pwm_sent is not None
            and target_pwm == self._led_last_pwm_sent
        )
        self._send_led_pwm(
            target_pwm,
            mode_name=mode_name,
            reason=reason,
            force_log=not is_keepalive or bool(self._led_cfg.log_keepalive),
        )
        self._led_last_pwm_sent = target_pwm
        self._led_last_send_time_s = now

    def _is_led_data_fresh(
        self,
        last_time_s: float | None,
        timeout_ms: int,
        now: float,
    ) -> bool:
        if last_time_s is None:
            return False
        if int(timeout_ms) <= 0:
            return True
        return (now - last_time_s) <= (float(timeout_ms) / 1000.0)

    def _mode_name_from_value(self, mode_value: int | None) -> str:
        if mode_value == int(self._led_cfg.mode_static):
            return "static"
        if mode_value == int(self._led_cfg.mode_auto):
            return "auto"
        if mode_value == int(self._led_cfg.mode_beacon):
            return "beacon"
        return "unknown"

    def _mode_value_from_rc_pwm(self, pwm: int) -> int | None:
        if pwm < 1250:
            return int(self._led_cfg.mode_static)
        if pwm < 1750:
            return int(self._led_cfg.mode_auto)
        return int(self._led_cfg.mode_beacon)

    def _beacon_pwm(self, now: float) -> int:
        freq_hz = max(0.1, float(self._led_cfg.beacon_hz))
        phase = (now * freq_hz) % 1.0
        return (
            int(self._led_cfg.beacon_pwm)
            if phase < 0.5
            else int(self._led_cfg.off_pwm)
        )

    def _clip_led_pwm(self, pwm: float) -> int:
        return int(max(0, min(20000, int(round(pwm)))))

    def _compute_led_target_pwm(
        self,
        now: float,
    ) -> tuple[int | None, str, str]:
        mode_name = self._mode_name_from_value(self._led_mode_value)
        if mode_name == "unknown":
            return (
                self._clip_led_pwm(self._led_cfg.off_pwm),
                "off",
                "unknown_mode",
            )
        if self._led_mode_switch_reset_pending:
            self._led_mode_switch_reset_pending = False
            self._reset_led_pi_state()
            return (
                self._clip_led_pwm(self._led_cfg.off_pwm),
                mode_name,
                "mode_switch_reset",
            )

        if mode_name == "static":
            target_pwm = int(self._led_cfg.static_pwm)
            return self._apply_led_rate_limit(target_pwm), mode_name, "ok"

        if mode_name == "beacon":
            target_pwm = self._beacon_pwm(now)
            return self._apply_led_rate_limit(target_pwm), mode_name, "ok"

        # AUTO mode
        if bool(getattr(self._led_cfg, "auto_require_armed", True)) and not bool(
            self._armed
        ):
            self._reset_led_pi_state()
            target_pwm = int(self._led_cfg.off_pwm)
            return (
                self._apply_led_rate_limit(target_pwm),
                mode_name,
                "auto_wait_armed",
            )

        # HAGL safety gate is applied only in AUTO mode.
        hagl_limit_m = float(
            max(0.0, getattr(self._led_cfg, "force_off_above_hagl_m", 0.0))
        )
        if hagl_limit_m > 0.0:
            hagl_timeout_ms = int(getattr(self._led_cfg, "hagl_timeout_ms", 1000))
            hagl_fresh = self._is_led_data_fresh(
                self._led_hagl_last_time_s,
                hagl_timeout_ms,
                now,
            )
            stale_action = str(
                getattr(self._led_cfg, "hagl_stale_action", "ignore")
            ).strip().lower()
            if stale_action not in {"ignore", "force_off"}:
                stale_action = "ignore"

            if not hagl_fresh:
                if stale_action == "force_off":
                    self._reset_led_pi_state()
                    return (
                        self._apply_led_rate_limit(int(self._led_cfg.off_pwm)),
                        mode_name,
                        "hagl_stale_force_off",
                    )
            elif self._led_hagl_m is not None and float(self._led_hagl_m) > hagl_limit_m:
                self._reset_led_pi_state()
                return (
                    self._apply_led_rate_limit(int(self._led_cfg.off_pwm)),
                    mode_name,
                    "hagl_force_off",
                )

        illum_fresh = self._is_led_data_fresh(
            self._led_input_last_time_s,
            int(self._led_cfg.illum_timeout_ms),
            now,
        )
        if not illum_fresh:
            self._reset_led_pi_state()
            target_pwm = int(
                getattr(self._led_cfg, "auto_no_illum_pwm", self._led_cfg.off_pwm)
            )
            return (
                self._apply_led_rate_limit(target_pwm),
                mode_name,
                "auto_no_illum",
            )

        brightness_norm = (
            max(0.0, min(1.0, float(self._led_brightness_norm)))
            if self._led_brightness_norm is not None
            else (
                max(0.0, min(1.0, float(self._led_q_illum)))
                if self._led_q_illum is not None
                else 1.0
            )
        )
        pwm_min = int(self._led_cfg.auto_pwm_min)
        pwm_max = int(self._led_cfg.auto_pwm_max)
        pwm_span = max(1.0, float(pwm_max - pwm_min))
        base_pwm = (
            float(self._led_last_pwm_sent)
            if self._led_last_pwm_sent is not None
            else float((pwm_min + pwm_max) / 2.0)
        )
        target_illum = max(0.0, min(1.0, float(self._led_cfg.illum_target_norm)))
        error = target_illum - brightness_norm
        if self._led_pi_last_time_s is None:
            dt_s = 0.05
        else:
            dt_s = max(0.0, min(0.5, now - self._led_pi_last_time_s))
        self._led_pi_last_time_s = now
        kp = max(0.0, float(self._led_cfg.pi_kp))
        ki = max(0.0, float(self._led_cfg.pi_ki))
        integral_prev = float(self._led_pi_integral)
        integral_next = integral_prev + error * dt_s
        i_limit = max(0.0, float(self._led_cfg.pi_integral_limit))
        if i_limit > 0.0:
            integral_next = max(-i_limit, min(i_limit, integral_next))

        # Anti-windup: on PWM saturation allow integral only if it helps
        # move output back from the saturated boundary.
        p_term = kp * error
        i_term_next = ki * integral_next
        delta_next = (p_term + i_term_next) * pwm_span
        target_next = base_pwm + delta_next
        at_high_limit = target_next >= float(pwm_max)
        at_low_limit = target_next <= float(pwm_min)
        if (at_high_limit and error > 0.0) or (at_low_limit and error < 0.0):
            self._led_pi_integral = integral_prev
        else:
            self._led_pi_integral = integral_next

        p_term = kp * error
        i_term = ki * self._led_pi_integral
        delta_pwm = (p_term + i_term) * pwm_span
        target_pwm = base_pwm + delta_pwm
        target_pwm = max(float(pwm_min), min(float(pwm_max), target_pwm))
        self._led_pi_debug = {
            "target_illum": float(target_illum),
            "illum_norm": float(brightness_norm),
            "error": float(error),
            "p_term": float(p_term),
            "i_term": float(i_term),
            "integral": float(self._led_pi_integral),
            "dt_s": float(dt_s),
            "base_pwm": float(base_pwm),
            "delta_pwm": float(delta_pwm),
            "target_pwm": float(target_pwm),
        }
        return self._apply_led_rate_limit(target_pwm), mode_name, "ok"

    def _apply_led_rate_limit(self, target_pwm: float) -> int:
        return self._clip_led_pwm(target_pwm)

    def _current_led_brightness_norm(self) -> float | None:
        if self._led_brightness_norm is not None:
            return max(0.0, min(1.0, float(self._led_brightness_norm)))
        if self._led_q_illum is not None:
            return max(0.0, min(1.0, float(self._led_q_illum)))
        return None

    def _reset_led_pi_state(self):
        self._led_pi_integral = 0.0
        self._led_pi_last_time_s = None
        self._led_pi_debug = None

    def _send_led_pwm(
        self,
        pwm: int,
        *,
        mode_name: str,
        reason: str,
        force_log: bool,
    ):
        target_system = int(getattr(self._conn, "target_system", 1) or 1)
        target_component = int(getattr(self._conn, "target_component", 1) or 1)
        self._conn.mav.command_long_send(
            target_system,
            target_component,
            mavutil.mavlink.MAV_CMD_DO_SET_SERVO,
            0,
            float(self._led_cfg.servo_number),
            float(pwm),
            0,
            0,
            0,
            0,
            0,
        )
        self._write_led_control_csv(
            mode_name=mode_name,
            reason=reason,
            pwm=pwm,
            target_system=target_system,
            target_component=target_component,
        )
        if force_log:
            brightness_norm = self._current_led_brightness_norm()
            if bool(getattr(self._led_cfg, "log_pi_debug", False)) and (
                mode_name == "auto"
            ):
                dbg = self._led_pi_debug or {}
                self.logger.info(
                    (
                        "LED pwm sent: mode=%s reason=%s servo=%s pwm=%s "
                        "Illum_norm=%s target=%s err=%s p=%s i=%s int=%s "
                        "dt=%s base_pwm=%s delta_pwm=%s target_pwm=%s"
                    ),
                    mode_name,
                    reason,
                    self._led_cfg.servo_number,
                    pwm,
                    (
                        "{0:.3f}".format(brightness_norm)
                        if brightness_norm is not None
                        else "n/a"
                    ),
                    "{0:.3f}".format(dbg.get("target_illum", float("nan"))),
                    "{0:.3f}".format(dbg.get("error", float("nan"))),
                    "{0:.4f}".format(dbg.get("p_term", float("nan"))),
                    "{0:.4f}".format(dbg.get("i_term", float("nan"))),
                    "{0:.4f}".format(dbg.get("integral", float("nan"))),
                    "{0:.3f}".format(dbg.get("dt_s", float("nan"))),
                    "{0:.1f}".format(dbg.get("base_pwm", float("nan"))),
                    "{0:.1f}".format(dbg.get("delta_pwm", float("nan"))),
                    "{0:.1f}".format(dbg.get("target_pwm", float("nan"))),
                )
            else:
                self.logger.info(
                    (
                        "LED pwm sent: mode=%s reason=%s servo=%s pwm=%s "
                        "Illum_norm=%s"
                    ),
                    mode_name,
                    reason,
                    self._led_cfg.servo_number,
                    pwm,
                    (
                        "{0:.3f}".format(brightness_norm)
                        if brightness_norm is not None
                        else "n/a"
                    ),
                )

    def _write_led_control_csv(
        self,
        *,
        mode_name: str,
        reason: str,
        pwm: int,
        target_system: int,
        target_component: int,
    ) -> None:
        path = getattr(self, "_led_control_csv_path", None)
        if not path:
            return
        if self._record_only_when_armed and not self._armed:
            return
        now_mono = time.monotonic()
        now_ns = time.time_ns()
        brightness_norm = self._current_led_brightness_norm()
        input_age_ms = (
            int((now_mono - self._led_input_last_time_s) * 1000.0)
            if self._led_input_last_time_s is not None
            else ""
        )
        dbg = self._led_pi_debug or {}
        try:
            need_header = (
                not os.path.exists(path) or os.path.getsize(path) == 0
            )
            with open(path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if need_header:
                    w.writerow(
                        [
                            "timestamp_ns",
                            "mode",
                            "reason",
                            "servo_number",
                            "pwm",
                            "illum_norm",
                            "armed",
                            "is_landing",
                            "fc_mode",
                            "hagl_m",
                            "input_age_ms",
                            "target_system",
                            "target_component",
                            "target_illum",
                            "error",
                            "p_term",
                            "i_term",
                            "integral",
                            "dt_s",
                            "base_pwm",
                            "delta_pwm",
                            "target_pwm",
                        ]
                    )
                w.writerow(
                    [
                        now_ns,
                        mode_name,
                        reason,
                        int(self._led_cfg.servo_number),
                        int(pwm),
                        (
                            "{0:.6f}".format(float(brightness_norm))
                            if brightness_norm is not None
                            else ""
                        ),
                        int(bool(self._armed)),
                        (
                            ""
                            if self._is_landing is None
                            else int(bool(self._is_landing))
                        ),
                        str(self._led_fc_mode_name or ""),
                        (
                            "{0:.3f}".format(float(self._led_hagl_m))
                            if self._led_hagl_m is not None
                            else ""
                        ),
                        input_age_ms,
                        int(target_system),
                        int(target_component),
                        dbg.get("target_illum", ""),
                        dbg.get("error", ""),
                        dbg.get("p_term", ""),
                        dbg.get("i_term", ""),
                        dbg.get("integral", ""),
                        dbg.get("dt_s", ""),
                        dbg.get("base_pwm", ""),
                        dbg.get("delta_pwm", ""),
                        dbg.get("target_pwm", ""),
                    ]
                )
            append_combined_csv_row_by_path(
                getattr(self, "_combined_csv_path", None),
                timestamp_ns=now_ns,
                source="led_control",
                payload={
                    "mode": mode_name,
                    "reason": reason,
                    "servo_number": int(self._led_cfg.servo_number),
                    "pwm": int(pwm),
                    "illum_norm": (
                        float(brightness_norm)
                        if brightness_norm is not None
                        else None
                    ),
                    "armed": int(bool(self._armed)),
                    "is_landing": (
                        int(bool(self._is_landing))
                        if self._is_landing is not None
                        else ""
                    ),
                    "fc_mode": str(self._led_fc_mode_name or ""),
                    "hagl_m": (
                        float(self._led_hagl_m)
                        if self._led_hagl_m is not None
                        else None
                    ),
                    "input_age_ms": input_age_ms,
                    "target_system": int(target_system),
                    "target_component": int(target_component),
                    "target_illum": dbg.get("target_illum", ""),
                    "error": dbg.get("error", ""),
                    "p_term": dbg.get("p_term", ""),
                    "i_term": dbg.get("i_term", ""),
                    "integral": dbg.get("integral", ""),
                    "dt_s": dbg.get("dt_s", ""),
                    "base_pwm": dbg.get("base_pwm", ""),
                    "delta_pwm": dbg.get("delta_pwm", ""),
                    "target_pwm": dbg.get("target_pwm", ""),
                },
            )
        except Exception as e:  # noqa: BLE001
            self.logger.debug("LED control CSV write skipped: %s", e)

    def _log_rangefinder_status(self):
        """Log full service diagnostics periodically in one message."""
        try:
            short_tr = self._rangefinder_controller._short
            long_tr = self._rangefinder_controller._long
            mode = self._rangefinder_controller._last_mode

            now_perf = time.perf_counter()
            now_mono = time.monotonic()

            if short_tr:
                s_age_ms = int((now_perf - short_tr.arrival_ts) * 1000)
                s_dist = int(short_tr.data.distance_cm)
                s_dist_str = f"{s_dist}"
                s_age_str = f"{s_age_ms}"
            else:
                s_dist_str = "----"
                s_age_str = "----"

            if long_tr:
                l_age_ms = int((now_perf - long_tr.arrival_ts) * 1000)
                l_dist = int(long_tr.data.distance_cm)
                l_dist_str = f"{l_dist}"
                l_age_str = f"{l_age_ms}"
            else:
                l_dist_str = "----"
                l_age_str = "----"

            if self._fc_online_last_time_s is not None:
                hb_age_ms = int(
                    (now_mono - self._fc_online_last_time_s) * 1000
                )
                hb_age_str = str(hb_age_ms)
            else:
                hb_age_str = "----"

            fc_online = (
                self._fc_online_last_time_s is not None
                and (now_mono - self._fc_online_last_time_s)
                < self._heartbeat_timeout_s
            )
            fc_status = "online" if fc_online else "offline"
            armed_status = "ARMED" if self._armed else "DISARMED"

            if self._fc_offline_start_s is not None:
                offline_for_ms_str = str(
                    int((now_mono - self._fc_offline_start_s) * 1000)
                )
            else:
                offline_for_ms_str = "----"

            if self._last_reconnect_attempt_s is not None:
                reconnect_age_ms_str = str(
                    int((now_mono - self._last_reconnect_attempt_s) * 1000)
                )
            else:
                reconnect_age_ms_str = "----"

            reconnect_enabled = (
                "enabled" if self._reconnect_enabled else "disabled"
            )

            if self._last_optical_flow_sent_monotonic_s is not None:
                of_age_ms_str = str(
                    int(
                        (now_mono - self._last_optical_flow_sent_monotonic_s)
                        * 1000
                    )
                )
            else:
                of_age_ms_str = "----"

            of_x_str = (
                str(self._last_optical_flow_x)
                if self._last_optical_flow_x is not None
                else "----"
            )
            of_y_str = (
                str(self._last_optical_flow_y)
                if self._last_optical_flow_y is not None
                else "----"
            )
            of_quality_str = (
                str(self._last_optical_flow_quality)
                if self._last_optical_flow_quality is not None
                else "----"
            )
            of_time_usec_str = (
                str(self._last_optical_flow_time_usec)
                if self._last_optical_flow_time_usec is not None
                else "----"
            )
            of_latency_ms_str = (
                f"{self._last_frame_to_fc_latency_ms: .1f}"
                if self._last_frame_to_fc_latency_ms is not None
                else "----"
            )

            self.logger.info(
                "SERVICE STATUS | FC: %s armed=%s hb_age=%s ms "
                "(timeout=%.1f s) offline_for=%s ms | "
                "Reconnect: %s timeout=%.1f s delay=%.1f s "
                "last_attempt_age=%s ms | "
                "RF: mode=%-7s short=%4s(age=%4s ms) "
                "long=%4s(age=%4s ms) | "
                "OF: x=%s y=%s q=%s t_usec=%s age=%s ms frame_to_fc=%s ms",
                fc_status,
                armed_status,
                hb_age_str,
                self._heartbeat_timeout_s,
                offline_for_ms_str,
                reconnect_enabled,
                self._reconnect_timeout_s,
                self._reconnect_delay_s,
                reconnect_age_ms_str,
                str(mode),
                s_dist_str,
                s_age_str,
                l_dist_str,
                l_age_str,
                of_x_str,
                of_y_str,
                of_quality_str,
                of_time_usec_str,
                of_age_ms_str,
                of_latency_ms_str,
            )
        except Exception as e:
            self.logger.error(f"Error logging rangefinder status: {e}")

    def _write_frame_latency_csv(
        self,
        frame_received_ns: int,
        processing_finished_ns: int | None,
        fc_received_ns: int,
        fc_sent_ns: int,
    ):
        """Пишет одну строку в CSV с временами по этапам пайплайна кадра."""
        path = self._frame_latency_csv_path
        if not path:
            return
        if self._record_only_when_armed and not self._armed:
            return
        processing_ms = (
            (processing_finished_ns - frame_received_ns) / 1e6
            if processing_finished_ns is not None
            else ""
        )
        transfer_ms = (
            (fc_received_ns - processing_finished_ns) / 1e6
            if processing_finished_ns is not None
            else ""
        )
        fc_ms = (fc_sent_ns - fc_received_ns) / 1e6
        total_ms = (fc_sent_ns - frame_received_ns) / 1e6
        try:
            need_header = (
                not os.path.exists(path) or os.path.getsize(path) == 0
            )
            with open(path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if need_header:
                    w.writerow(
                        [
                            "frame_received_ns",
                            "processing_finished_ns",
                            "fc_received_ns",
                            "fc_sent_ns",
                            "processing_ms",
                            "transfer_ms",
                            "fc_ms",
                            "total_ms",
                        ]
                    )
                w.writerow(
                    [
                        frame_received_ns,
                        (
                            processing_finished_ns
                            if processing_finished_ns is not None
                            else ""
                        ),
                        fc_received_ns,
                        fc_sent_ns,
                        processing_ms,
                        transfer_ms,
                        fc_ms,
                        total_ms,
                    ]
                )
            append_combined_csv_row_by_path(
                getattr(self, "_combined_csv_path", None),
                timestamp_ns=frame_received_ns,
                source="frame_latency",
                payload={
                    "processing_finished_ns": (
                        int(processing_finished_ns)
                        if processing_finished_ns is not None
                        else ""
                    ),
                    "fc_received_ns": int(fc_received_ns),
                    "fc_sent_ns": int(fc_sent_ns),
                    "processing_ms": processing_ms,
                    "transfer_ms": transfer_ms,
                    "fc_ms": fc_ms,
                    "total_ms": total_ms,
                },
            )
        except Exception as e:
            self.logger.debug("Frame latency CSV write skipped: %s", e)

    def _write_rangefinder_debug_csv(self, data: RangefinderData):
        """Пишет debug-строку по дальномеру в CSV (raw + fused)."""
        path = self._rangefinder_debug_csv_path
        if not path:
            return
        if self._record_only_when_armed and not self._armed:
            return
        try:
            now_mono = time.monotonic()
            now_perf = time.perf_counter()
            fc_online = (
                self._fc_online_last_time_s is not None
                and (now_mono - self._fc_online_last_time_s)
                < self._heartbeat_timeout_s
            )
            short_tr = self._rangefinder_controller._short
            long_tr = self._rangefinder_controller._long
            mode = self._rangefinder_controller._last_mode

            short_distance_cm = (
                int(short_tr.data.distance_cm) if short_tr is not None else ""
            )
            short_quality = (
                (
                    int(short_tr.data.quality)
                    if short_tr.data.quality is not None
                    else ""
                )
                if short_tr is not None
                else ""
            )
            short_age_ms = (
                int((now_perf - short_tr.arrival_ts) * 1000)
                if short_tr is not None
                else ""
            )
            short_fresh = (
                int(
                    self._rangefinder_controller._is_fresh(
                        short_tr,
                        now_perf,
                        kind="short",
                    )
                )
                if short_tr is not None
                else ""
            )

            long_distance_cm = (
                int(long_tr.data.distance_cm) if long_tr is not None else ""
            )
            long_quality = (
                (
                    int(long_tr.data.quality)
                    if long_tr.data.quality is not None
                    else ""
                )
                if long_tr is not None
                else ""
            )
            long_age_ms = (
                int((now_perf - long_tr.arrival_ts) * 1000)
                if long_tr is not None
                else ""
            )
            long_fresh = (
                int(
                    self._rangefinder_controller._is_fresh(
                        long_tr,
                        now_perf,
                        kind="long",
                    )
                )
                if long_tr is not None
                else ""
            )
            ts_ns = time.time_ns()
            mode_str = str(mode) if mode is not None else ""
            selected_quality = (
                int(data.quality) if data.quality is not None else ""
            )

            need_header = (
                not os.path.exists(path) or os.path.getsize(path) == 0
            )
            with open(path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if need_header:
                    w.writerow(
                        [
                            "timestamp_ns",
                            "mode",
                            "short_distance_cm",
                            "short_quality",
                            "short_age_ms",
                            "short_fresh",
                            "long_distance_cm",
                            "long_quality",
                            "long_age_ms",
                            "long_fresh",
                            "selected_distance_cm",
                            "selected_quality",
                            "selected_source",
                            "selected_sensor_id",
                            "selected_time_usec",
                            "selected_min_distance_cm",
                            "selected_max_distance_cm",
                            "armed",
                            "fc_online",
                        ]
                    )
                w.writerow(
                    [
                        ts_ns,
                        mode_str,
                        short_distance_cm,
                        short_quality,
                        short_age_ms,
                        short_fresh,
                        long_distance_cm,
                        long_quality,
                        long_age_ms,
                        long_fresh,
                        int(data.distance_cm),
                        selected_quality,
                        data.source or "",
                        int(data.sensor_id),
                        int(data.time_usec),
                        int(data.min_distance_cm),
                        int(data.max_distance_cm),
                        int(self._armed),
                        int(fc_online),
                    ]
                )
            append_combined_csv_row_by_path(
                getattr(self, "_combined_csv_path", None),
                timestamp_ns=ts_ns,
                source="rangefinder_debug",
                payload={
                    "mode": mode_str,
                    "short_distance_cm": short_distance_cm,
                    "short_quality": short_quality,
                    "short_age_ms": short_age_ms,
                    "short_fresh": short_fresh,
                    "long_distance_cm": long_distance_cm,
                    "long_quality": long_quality,
                    "long_age_ms": long_age_ms,
                    "long_fresh": long_fresh,
                    "selected_distance_cm": int(data.distance_cm),
                    "selected_quality": selected_quality,
                    "selected_source": data.source or "",
                    "selected_sensor_id": int(data.sensor_id),
                    "selected_time_usec": int(data.time_usec),
                    "selected_min_distance_cm": int(data.min_distance_cm),
                    "selected_max_distance_cm": int(data.max_distance_cm),
                    "armed": int(self._armed),
                    "fc_online": int(fc_online),
                },
            )
        except Exception as e:
            self.logger.debug("Rangefinder debug CSV write skipped: %s", e)

    @MavLinkEntry.callback(5.0, False)  # Explicitly disabled for this method
    def _process_optical_flow_message(self, msg):
        """Process optical flow message."""
        flow_x = int(msg.get_data().flow_x * 100)
        flow_y = int(msg.get_data().flow_y * 100)
        computed_quality = int(msg.get_data().quality)
        mavlink_quality = (
            self._mavlink_static_quality
            if self._mavlink_force_static_quality
            else computed_quality
        )
        # msg.get_timestamp() — time.time_ns() в launcher (системное время, ns)
        frame_entered_ns = msg.get_timestamp()
        time_usec = int(frame_entered_ns / 1000)  # ns → usec для MAVLink

        fc_received_ns = time.time_ns()
        processing_finished_ns = getattr(
            msg.get_data(), "processing_finished_time_ns", None
        )

        msg_to_mavlink = self._conn.mav.optical_flow_encode(
            time_usec=time_usec,
            sensor_id=0,
            flow_x=flow_x,
            flow_y=flow_y,
            flow_comp_m_x=0,
            flow_comp_m_y=0,
            ground_distance=0,
            quality=mavlink_quality,
        )
        self._conn.mav.send(msg_to_mavlink)

        fc_sent_ns = time.time_ns()
        # Задержка: от поступления кадра в алгоритм до выхода на полётник
        # (системное время, межпроцесс)
        self._last_frame_to_fc_latency_ms = (
            fc_sent_ns - frame_entered_ns
        ) / 1e6

        self._write_frame_latency_csv(
            frame_entered_ns,
            processing_finished_ns,
            fc_received_ns,
            fc_sent_ns,
        )

        self._last_optical_flow_x = flow_x
        self._last_optical_flow_y = flow_y
        self._last_optical_flow_quality = mavlink_quality
        self._last_optical_flow_time_usec = time_usec
        self._last_optical_flow_sent_monotonic_s = time.monotonic()

    def _handle_rangefinder(self, msg: Message):
        """Обработка сообщений от нескольких дальномеров."""
        candidate = msg.get_data()

        # Проверяем, является ли это кортежем (RangefinderData,
        # оригинальное_MAVLink_сообщение) от optical flow устройства
        original_mav_msg = None
        if isinstance(candidate, tuple) and len(candidate) == 2:
            data, original_mav_msg = candidate
            if not isinstance(data, RangefinderData):
                # Если первый элемент не RangefinderData, попробуем
                # конвертировать
                data = self._rangefinder_from_mavlink(
                    candidate[0], msg.get_timestamp()
                )
        elif isinstance(candidate, RangefinderData):
            data = candidate
        else:
            # Если это уже готовое MAVLink сообщение (старый формат)
            if (
                hasattr(candidate, "msgname")
                and candidate.msgname == "DISTANCE_SENSOR"
            ):
                original_mav_msg = candidate  # noqa: F841
            data = self._rangefinder_from_mavlink(
                candidate, msg.get_timestamp()
            )

        if data is None:
            self.logger.warning(
                "Не удалось извлечь RangefinderData из сообщения"
            )
            return

        # Используем контроллер fusion дальномеров
        selected = self._rangefinder_controller.handle_data(
            data, msg.get_timestamp()
        )
        if selected is None:
            return

        # Отправляем выбранные данные
        self._write_rangefinder_debug_csv(selected)
        self._send_rangefinder(selected)
        if self._led_enabled:
            self._led_hagl_m = float(selected.distance_cm) / 100.0
            self._led_hagl_last_time_s = time.monotonic()

    def _calculate_min_max_distances(
        self, data: RangefinderData
    ) -> tuple[int, int]:
        """Ограничивает min/max до uint16 согласно MAVLink."""
        min_distance = max(0, min(65535, int(data.min_distance_cm)))
        max_distance = max(0, min(65535, int(data.max_distance_cm)))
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
            # Если time_usec очень большой (абсолютное время), используем
            # остаток от деления
            time_boot_ms_raw = data.time_usec // 1000
            # Используем битовую маску для uint32
            time_boot_ms = time_boot_ms_raw & 0xFFFFFFFF
            if time_boot_ms < 0:
                time_boot_ms = 0

            min_distance, max_distance = self._calculate_min_max_distances(
                data
            )
            current_distance = max(0, min(65535, int(data.distance_cm)))

            # Ограничиваем остальные параметры
            sensor_type = max(0, min(255, int(data.sensor_type)))
            sensor_id = max(0, min(255, int(data.sensor_id)))
            orientation = max(
                0, min(360, int(data.orientation))
            )  # MAV_SENSOR_ORIENTATION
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
                "Данные: time_usec=%s, time_boot_ms_raw=%s, "
                "distance_cm=%s, min=%s, max=%s",
                e,
                data.time_usec,
                data.time_usec // 1000,
                data.distance_cm,
                data.min_distance_cm,
                data.max_distance_cm,
            )

    def close(self):
        if self._led_enabled and bool(self._led_cfg.shutdown_off_on_exit):
            try:
                if self.is_connected():
                    self._send_led_pwm(
                        self._clip_led_pwm(self._led_cfg.off_pwm),
                        mode_name="shutdown",
                        reason="shutdown_off_on_exit",
                        force_log=True,
                    )
            except Exception as e:
                self.logger.warning(
                    "Failed to send LED shutdown off command: %s", e
                )
        super().close()

    @MavLinkEntry.callback(5.0, False)
    def _handler_imu_callback(self, msg):
        """Handler IMU message from flight controller."""
        data = IMUData(
            time_usec=time.perf_counter_ns(),
            sensor_id=msg.id,
            accel_x=msg.xacc,
            accel_y=msg.yacc,
            accel_z=msg.zacc,
            gyro_x=msg.xgyro,
            gyro_y=msg.ygyro,
            gyro_z=msg.zgyro,
            mag_x=msg.xmag,
            mag_y=msg.ymag,
            mag_z=msg.zmag,
            temperature=msg.temperature,
        )
        self._mailbox.put_output(Message("imu_raw", data))

    @MavLinkEntry.callback(5.0, False)
    def _handler_gps_callback(self, msg):
        """Handler stats message from flight controller."""
        data = GPSData(
            time_usec=time.perf_counter_ns(),
            sensor_id=msg.id,
            lat=msg.lat,
            lon=msg.lon,
            alt=msg.alt,
            satellites_visible=msg.satellites_visible,
            fix_type=msg.fix_type,
            eph=msg.eph,
        )
        self._mailbox.put_output(Message("gps_raw", data))

    @MavLinkEntry.callback(5.0, False)
    def _handler_pressure_callback(self, msg):
        """Handler stats message from flight controller."""
        data = PressureData(
            time_usec=time.perf_counter_ns(),
            sensor_id=msg.id,
            press_abs=msg.press_abs,
            press_diff=msg.press_diff,
            temperature=msg.temperature,
        )
        self._mailbox.put_output(Message("pressure_raw", data))
