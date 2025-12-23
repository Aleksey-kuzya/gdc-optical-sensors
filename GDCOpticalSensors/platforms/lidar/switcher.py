"""
Контроллер слияния (fusion) показаний двух дальномеров.

Логика:
- short-range (обычно дальномер в OF по MAVLink) работает быстро, но до ~15м
- long-range (Lidar2000) работает далеко, но редко

Задача:
- ниже заданной высоты использовать short-range;
- начиная с заданной высоты плавно перейти на long-range;
- выше заданной высоты short-range полностью игнорировать;
- GPIO включить один раз и больше не выключать.
"""

import time
from dataclasses import dataclass
from typing import Optional, Tuple

from GDCOpticalSensors.core.logger import get_logger, logging
from GDCOpticalSensors.platforms.types.data import RangefinderData

@dataclass
class _TimedRange:
    data: RangefinderData
    arrival_ts: float


class RangefinderFusionController:
    """
    Контроллер fusion двух дальномеров.

    На вход принимает RangefinderData от разных источников через mailbox,
    на выход возвращает выбранное/слитое RangefinderData для отправки в FC.
    """

    def __init__(self, config):
        self.logger = get_logger("RangefinderFusionController")
        self.logger.setLevel(logging.INFO)
        
        self._cfg_selector = config.rangefinder.selector
        self._cfg_fusion = config.rangefinder.fusion
        
        self._short: Optional[_TimedRange] = None
        self._long: Optional[_TimedRange] = None

        self._log_counter = 0
        self._log_every_n_messages = 10  # Логировать каждое N-ное сообщение (легко настроить)
        self._dbg_last_print_ts = 0.0
        self._last_mode: str | None = None

    def open(self):
        """Инициализация контроллера fusion (без GPIO)."""

    def close(self):
        """Закрытие контроллера fusion."""

    def _max_age_s(self, kind: str) -> float:
        # kind: "short" | "long"
        selector_default = int(self._cfg_selector.max_age_ms)
        if kind == "short":
            v = int(getattr(self._cfg_fusion, "short_max_age_ms", 0) or 0)
        else:
            v = int(getattr(self._cfg_fusion, "long_max_age_ms", 0) or 0)

        if v <= 0:
            v = selector_default
        return max(0.0, v / 1000.0)

    def _is_fresh(self, tr: Optional[_TimedRange], now: float, *, kind: str) -> bool:
        if tr is None:
            return False
        max_age_s = self._max_age_s(kind)
        return (now - tr.arrival_ts) <= max_age_s

    def _is_quality_ok(self, data: RangefinderData) -> bool:
        if data.quality is None:
            return True
        return int(data.quality) >= int(self._cfg_selector.min_quality)

    def _classify_source(self, data: RangefinderData) -> str:
        # Явная маркировка источника предпочтительнее sensor_id.
        if getattr(data, "source", None) == "lidar2000":
            return "long"
        if getattr(data, "source", None) == "mav_of":
            return "short"

        # Фолбэк: prefer_sensor_ids[0] считаем long-range, prefer_sensor_ids[1] — short-range
        prefer = list(self._cfg_selector.prefer_sensor_ids or [])
        if len(prefer) >= 1 and int(data.sensor_id) == int(prefer[0]):
            return "long"
        if len(prefer) >= 2 and int(data.sensor_id) == int(prefer[1]):
            return "short"
        return "unknown"

    def _fuse(self, short: RangefinderData, long: RangefinderData) -> RangefinderData:
        # Плавное смешивание по высоте.
        # Решение о режиме/весе принимается по long-range (L).
        s = float(short.distance_cm)
        l = float(long.distance_cm)

        start = float(self._cfg_fusion.blend_start_cm)
        end = float(self._cfg_fusion.blend_end_cm)
        if end <= start:
            w = 1.0
        else:
            # ВЕС считаем по L, а не по S
            w = (l - start) / (end - start)
            w = 0.0 if w < 0.0 else (1.0 if w > 1.0 else w)

        fused = (1.0 - w) * s + w * l
        fused_cm = int(round(fused))

        # Собираем min/max из обоих датчиков
        min_cm = int(min(short.min_distance_cm, long.min_distance_cm))
        max_cm = int(max(short.max_distance_cm, long.max_distance_cm))
        fused_cm = max(min_cm, min(fused_cm, max_cm))

        return RangefinderData(
            time_usec=max(int(short.time_usec), int(long.time_usec)),
            sensor_id=int(long.sensor_id),  # считаем "итоговый" канал как long-range
            distance_cm=fused_cm,
            min_distance_cm=min_cm,
            max_distance_cm=max_cm,
            orientation=int(long.orientation),
            covariance=int(min(short.covariance, long.covariance)),
            sensor_type=int(long.sensor_type),
            quality=None,
            source="rangefinder_fused",
        )

    def _compute_blend_weight(self, l_cm: int) -> float:
        start = float(self._cfg_fusion.blend_start_cm)
        end = float(self._cfg_fusion.blend_end_cm)
        if end <= start:
            return 1.0
        w = (float(l_cm) - start) / (end - start)
        if w < 0.0:
            return 0.0
        if w > 1.0:
            return 1.0
        return w

    def _mode_from_long(self, l_cm: int) -> str:
        """Определяет режим по long-range значению."""
        if l_cm <= self._cfg_fusion.blend_start_cm:
            return "LOW"
        if l_cm >= self._cfg_fusion.short_range_off_cm:
            return "S_OFF"
        if l_cm >= self._cfg_fusion.blend_end_cm:
            return "LONG"
        return "BLEND"

    def _get_mode_change_reason(self, prev: str, new: str, short_ok: bool, long_ok: bool) -> str:
        """Определяет причину смены режима для логирования."""
        # Переходы из-за свежести данных
        if new == "ONLY_L" and not short_ok:
            return "short-range устарел"
        if new == "ONLY_S" and not long_ok:
            return "long-range устарел"
        if new == "NONE":
            return "оба датчика устарели"
        
        # Переходы когда оба датчика свежие — значит по высоте
        if short_ok and long_ok:
            l_cm = int(self._long.data.distance_cm) if self._long else 0
            blend_start = self._cfg_fusion.blend_start_cm
            blend_end = self._cfg_fusion.blend_end_cm
            short_off = self._cfg_fusion.short_range_off_cm
            
            if new == "LOW":
                if prev in ("ONLY_L", "ONLY_S", "NONE", "INIT"):
                    return f"оба свежие, L={l_cm}cm <= blend_start={blend_start}cm"
                return f"L={l_cm}cm упал ниже blend_start={blend_start}cm"
            if new == "BLEND":
                return f"L={l_cm}cm в зоне смешивания [{blend_start}..{blend_end}]cm"
            if new == "LONG":
                return f"L={l_cm}cm >= blend_end={blend_end}cm"
            if new == "S_OFF":
                return f"L={l_cm}cm >= short_off={short_off}cm, short игнорируется"
        
        # Восстановление данных
        if prev == "ONLY_L" and new == "LOW" and short_ok:
            return "short-range снова свежий"
        if prev == "ONLY_S" and new == "LOW" and long_ok:
            return "long-range снова свежий"
        
        return "неизвестно"

    def _run_mode_only_s(self, short: RangefinderData) -> tuple[Optional[RangefinderData], float | None]:
        return short, 0.0

    def _run_mode_only_l(self, long: RangefinderData) -> tuple[Optional[RangefinderData], float | None]:
        return long, 1.0

    def _run_mode_low(self, short: RangefinderData, long: RangefinderData) -> tuple[Optional[RangefinderData], float | None]:
        # low altitude: long suppressed logically
        return short, 0.0

    def _run_mode_long(self, long: RangefinderData) -> tuple[Optional[RangefinderData], float | None]:
        return long, 1.0

    def _run_mode_s_off(self, long: RangefinderData) -> tuple[Optional[RangefinderData], float | None]:
        # short полностью игнорируем
        return long, 1.0

    def _run_mode_blend(self, short: RangefinderData, long: RangefinderData) -> tuple[Optional[RangefinderData], float | None]:
        l_cm = int(long.distance_cm)
        fused = self._fuse(short=short, long=long)
        w = self._compute_blend_weight(l_cm)
        return fused, w

    def get_latest_readings(self) -> tuple[Optional[int], Optional[int]]:
        """Возвращает последние показания дальномеров (short, long)."""
        short_dist = int(self._short.data.distance_cm) if self._short else None
        long_dist = int(self._long.data.distance_cm) if self._long else None
        return short_dist, long_dist

    def _debug_line(
        self,
        *,
        now: float,
        mode: str,
        w: Optional[float],
        selected: Optional[RangefinderData],
        short_ok: bool,
        long_ok: bool,
    ) -> None:
        if not getattr(self._cfg_fusion, "debug_line_enabled", False):
            return

        period_s = max(0.01, int(getattr(self._cfg_fusion, "debug_line_period_ms", 200)) / 1000.0)
        if (now - self._dbg_last_print_ts) < period_s:
            return
        self._dbg_last_print_ts = now

        width = int(getattr(self._cfg_fusion, "debug_line_width", 160) or 160)
        width = max(60, min(width, 400))

        def fmt_sensor(tr: Optional[_TimedRange], ok: bool, tag: str) -> str:
            # Фиксированные поля по ширине.
            # tag:1, dist:4, age:4, ok:1, q:3
            if tr is None:
                return f"{tag}:{'----':>4}cm a:{'----':>4} o:0 q:{'---':>3}"
            age_ms = int(max(0.0, (now - tr.arrival_ts) * 1000.0))
            d = int(tr.data.distance_cm)
            q = tr.data.quality
            q_str = "---" if q is None else f"{int(q):3d}"
            return f"{tag}:{d:4d}cm a:{age_ms:4d} o:{1 if ok else 0} q:{q_str}"

        s_part = fmt_sensor(self._short, short_ok, "S")
        l_part = fmt_sensor(self._long, long_ok, "L")

        if w is None:
            w_part = "w:----"
        else:
            w_part = f"w:{w:0.2f}"

        if selected is None:
            out_part = "OUT:----cm src:none        "
        else:
            src = str(getattr(selected, "source", None) or "n/a")
            out_part = f"OUT:{int(selected.distance_cm):4d}cm src:{src:<12.12}"

        # mode фиксируем 9 символов
        line = f"{s_part} | {l_part} | {w_part} | mode:{mode:<9.9} | {out_part}"
        # Принудительно фиксируем длину строки (чтобы каждый вывод перетирал предыдущий)
        # line = (line[:width]).ljust(width)

        # Пишем в логгер (одной строкой фиксированной длины)
        self.logger.info("%s", line)

    def handle_data(self, data: RangefinderData, arrival_ts: float) -> Optional[RangefinderData]:
        """
        Обработка входного измерения (short/long) и выдача итогового измерения.

        Args:
            data: Данные от MAVLink дальномера
            arrival_ts: Время получения
            
        Returns:
            RangefinderData для отправки или None
        """
        self._log_counter += 1
        should_log = (self._log_counter % self._log_every_n_messages) == 0
        if not self._cfg_fusion.enabled:
            # Если fusion выключен — отдаём “лучший” по prefer_sensor_ids, но без смешивания.
            src = self._classify_source(data)
            if src == "short" and data.distance_cm != 0 and self._is_quality_ok(data):
                self._short = _TimedRange(data=data, arrival_ts=arrival_ts)
                now = time.perf_counter()
                self._debug_line(now=now, mode="SHORT", w=0.0, selected=data, short_ok=True, long_ok=False)
                return data
            if src == "long" and data.distance_cm != 0 and self._is_quality_ok(data):
                self._long = _TimedRange(data=data, arrival_ts=arrival_ts)
                now = time.perf_counter()
                self._debug_line(now=now, mode="LONG", w=1.0, selected=data, short_ok=False, long_ok=True)
                return data
            now = time.perf_counter()
            self._debug_line(now=now, mode="NONE", w=None, selected=None, short_ok=False, long_ok=False)
            return None

        src = self._classify_source(data)
        if not self._is_quality_ok(data) or data.distance_cm == 0:
            return None

        # Игнорируем long-range меньше заданного порога (считаем их ненадежными)
        long_min_valid = getattr(self._cfg_fusion, "long_min_valid_cm", 300)
        if src == "long" and data.distance_cm < long_min_valid:
            return None

        if src == "short":
            self._short = _TimedRange(data=data, arrival_ts=arrival_ts)
        elif src == "long":
            self._long = _TimedRange(data=data, arrival_ts=arrival_ts)
        else:
            # неизвестный источник — не вмешиваемся
            return None

        now = time.perf_counter()
        short_ok = self._is_fresh(self._short, now, kind="short")
        long_ok = self._is_fresh(self._long, now, kind="long")

        mode: str
        selected: Optional[RangefinderData]
        w: float | None

        if long_ok and not short_ok:
            mode = "ONLY_L"
            selected, w = self._run_mode_only_l(self._long.data)
        elif short_ok and not long_ok:
            mode = "ONLY_S"
            selected, w = self._run_mode_only_s(self._short.data)
        elif not short_ok and not long_ok:
            mode = "NONE"
            selected, w = None, None
        else:
            # оба свежие -> выбираем режим по long-range
            short = self._short.data
            long = self._long.data
            mode = self._mode_from_long(int(long.distance_cm))
            if mode == "LOW":
                selected, w = self._run_mode_low(short, long)
            elif mode == "S_OFF":
                selected, w = self._run_mode_s_off(long)
            elif mode == "LONG":
                selected, w = self._run_mode_long(long)
            else:  # BLEND
                selected, w = self._run_mode_blend(short, long)

        # Логируем смену режима (INFO), чтобы было видно переходы
        if mode != self._last_mode:
            prev = self._last_mode or "INIT"
            s_cm = "----" if self._short is None else f"{int(self._short.data.distance_cm):4d}"
            l_cm = "----" if self._long is None else f"{int(self._long.data.distance_cm):4d}"
            out_cm = "----" if selected is None else f"{int(selected.distance_cm):4d}"
            
            # Информация о возрасте данных и причине перехода
            s_age_ms = "----" if self._short is None else f"{int((now - self._short.arrival_ts) * 1000):4d}"
            l_age_ms = "----" if self._long is None else f"{int((now - self._long.arrival_ts) * 1000):4d}"
            s_max_age = int(self._max_age_s("short") * 1000)
            l_max_age = int(self._max_age_s("long") * 1000)
            
            # Определяем причину перехода
            reason = self._get_mode_change_reason(prev, mode, short_ok, long_ok)
            
            # Более подробный лог перехода в одну строку с фиксированной шириной
            self.logger.info(
                "RF MODE CHANGE: %-7s -> %-7s | "
                "Short: %4s (age=%4s/%4d ms, fresh=%s) | "
                "Long: %4s (age=%4s/%4d ms, fresh=%s) | "
                "Out: %4s | Reason: %s",
                prev,
                mode,
                s_cm,
                s_age_ms,
                s_max_age,
                "Y" if short_ok else "N",
                l_cm,
                l_age_ms,
                l_max_age,
                "Y" if long_ok else "N",
                out_cm,
                reason,
            )
            self._last_mode = mode

        if should_log:
            # Короткий лог о режиме без спама
            if mode == "ONLY_S" and self._short is not None:
                self.logger.debug("RF mode=%s short=%s", mode, self._short.data.distance_cm)
            elif mode == "ONLY_L" and self._long is not None:
                self.logger.debug("RF mode=%s long=%s", mode, self._long.data.distance_cm)
            elif mode in ("LOW", "BLEND", "LONG", "S_OFF") and self._short is not None and self._long is not None:
                self.logger.debug(
                    "RF mode=%s short=%s long=%s out=%s",
                    mode,
                    self._short.data.distance_cm,
                    self._long.data.distance_cm,
                    None if selected is None else selected.distance_cm,
                )

        self._debug_line(now=now, mode=mode, w=w, selected=selected, short_ok=short_ok, long_ok=long_ok)
        return selected

