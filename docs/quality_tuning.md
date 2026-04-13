## Настройка `kernel.quality` (illumination-based quality)

### Что это делает
`quality` (0..255), отправляемый в ArduPilot, теперь может вычисляться **по освещённости** кадра NV12 (Y-плоскость):
- при нормальной экспозиции и без клиппинга → `quality` ближе к 255
- при сильной темноте/пересвете/клиппинге → `quality` падает
- значение сглаживается **EMA**, чтобы не дёргалось от AEC/мерцания

Реализация: `GDCOpticalSensors/kernel/quality.py::compute_illum_quality()`.

### Где настраивается
Конфиг хранится в JSON (по умолчанию): `/etc/gdc/GDCOpticalSensors/config.json`.
Параметры: `kernel.quality.*` (см. модели в `GDCOpticalSensors/config/optical_flow.py`).

### Как включить/выключить динамический расчёт
- **Включить динамику**:
  - `kernel.quality.enabled = true`
- **Отключить динамику (вернуть константу)**:
  - `kernel.quality.enabled = false`
  - `kernel.quality.static_value = 245` (или любое 0..255)

Важно: в режиме `suspend` всегда используется `kernel.quality.static_value`.

### Рекомендуемый порядок тюнинга
1) **Стартуйте с дефолтов** и включённой динамики.
2) Проверьте, что `quality` меняется:
   - закройте/откройте объектив → `quality` должен падать/расти
   - направьте на яркий источник света → `quality` должен падать (из-за пересвета)
3) Если кажется, что качество “слишком злое” или “слишком доброе”, правьте параметры в порядке ниже:
   - `t_dark`, `t_bright` (клиппинг)
   - `mid_target`, `mid_tol` (желательная “середина” яркости)
   - `dark_tol`, `bright_tol` (сколько клиппинга терпим)
   - `roi_frac`, `subsample` (устойчивость/CPU)
   - `ema_alpha` (плавность)

### Параметры и как их понимать
#### `enabled`, `static_value`
- **`enabled`**: включить расчёт по освещённости.
- **`static_value`**: что отправлять, если `enabled=false` (и в `suspend`).

#### EMA сглаживание: `ema_alpha`, `ema_initial`
- **`ema_alpha`**: 0..1.
  - 0.1 → очень плавно, но с задержкой
  - 0.2 → хороший старт
  - 0.3+ → быстрее реагирует, но может дрожать
- **`ema_initial`**: стартовое значение EMA, обычно равно `static_value`.

#### ROI/производительность: `roi_frac`, `subsample`
- **`roi_frac`** (0.1..1.0): какая доля центра кадра анализируется.
  - 0.7 (дефолт) обычно лучше, чем 1.0: меньше влияние виньетки/краёв/неба
- **`subsample`** (1..16): берём каждый N-й пиксель.
  - 2 (дефолт) почти не влияет на точность illum-оценки, но снижает CPU
  - 1 если хочется максимальной стабильности на сложных сценах

#### Пороги клиппинга: `t_dark`, `t_bright`
Это “сколько пикселей ушло в ноль/потолок” по яркости.
- Дефолты рассчитаны под **video-range** (часто после декодера/конверта):
  - типичный рабочий диапазон Y: ~16..235
  - `t_dark=20`, `t_bright=231`

Если у вас **full-range** (0..255), можно начать с:
- `t_dark=8..12`
- `t_bright=245..250`

Признаки неправильного выбора:
- `quality` почти всегда низкий при нормальной картинке → пороги слишком строгие
- `quality` не падает при явном пересвете/темноте → пороги слишком мягкие

#### Целевая яркость: `mid_target`, `mid_tol`
Это штраф за “слишком темно/слишком светло” по **медиане** яркости ROI.
- `mid_target` — где хотим видеть медиану (примерно “середина”):
  - для video-range обычно 120–130
- `mid_tol` — насколько разрешаем отклоняться.
  - больше → мягче (quality реже падает)
  - меньше → строже

#### Допустимый клиппинг: `dark_tol`, `bright_tol`
- **`dark_tol`**: сколько тёмных пикселей можно терпеть.
- **`bright_tol`**: сколько ярких пикселей можно терпеть.

Обычно **пересвет** хуже для оптического потока (теряются градиенты), поэтому `bright_tol` часто делают меньше.

### Типовые пресеты
#### 1) Дефолт (video-range, сбалансировано)
```json
{
  "kernel": {
    "quality": {
      "enabled": true,
      "static_value": 245,
      "ema_alpha": 0.2,
      "ema_initial": 245.0,
      "illumination": {
        "roi_frac": 0.7,
        "subsample": 2,
        "t_dark": 20,
        "t_bright": 231,
        "mid_target": 126,
        "mid_tol": 90,
        "dark_tol": 0.20,
        "bright_tol": 0.05
      }
    }
  }
}
```

#### 2) Более “мягко” (реже роняет quality)
- увеличьте `mid_tol` (например до 110)
- увеличьте `dark_tol/bright_tol` (например 0.30/0.08)

#### 3) Более “строго” (быстрее роняет quality)
- уменьшите `mid_tol` (например до 70)
- уменьшите `bright_tol` (например до 0.03)

### Частые проблемы и что делать
- **`quality` дрожит**: уменьшить `ema_alpha` (0.1–0.15), можно поднять `subsample` до 3–4.
- **`quality` постоянно низкий в нормальных условиях**: проверьте full vs video range (пороги `t_dark/t_bright`), увеличьте `mid_tol`.
- **`quality` не реагирует на пересвет**: уменьшите `bright_tol` или опустите `t_bright`.
- **Сильное влияние фонаря/неба**: уменьшите `roi_frac` (например 0.6).

---

## Интеграция LED-подсветки (kernel.led_control)

Для управления подсветкой в `fc-process` теперь используется отдельный
канал `brightness_norm` (медиана Y по ROI, 0..1), который считается
параллельно quality:
- режим по умолчанию при старте сервиса: `AUTO`;
- источник переключения режима задается конфигом:
  - `rc_mode_switch_enabled=true` (по умолчанию) -> по уровню `RC_CHANNELS.chanN_raw`, где `N=rc_mode_channel`:
    `1000 -> static`, `1500 -> auto`, `2000 -> beacon`;
  - `rc_mode_switch_enabled=false` -> **однократный** `NAMED_VALUE_INT` по имени `kernel.led_control.mode_name` (по умолчанию `led_mode`);
- выбранный режим работает в виде latch: сохраняется до рестарта сервиса или до нового управляющего входа (`NAMED_VALUE_INT` или уровень RC-канала, если включен RC-режим);
- источник приема `NAMED_VALUE_INT` задается через `fc.url` (рекомендуемо `udpin:0.0.0.0:14551` для внешнего инжектора);
- `AUTO` использует свежий `brightness_norm` как обратную связь PI-регулятора PWM;
- `AUTO` может требовать `armed=true` через `auto_require_armed`
  (по умолчанию включено);
- если вход `brightness_norm` неактуален/отсутствует (`Illum_norm=n/a`),
  в `AUTO` применяется `auto_no_illum_pwm` (по умолчанию `0`);
- только в `AUTO` подсветка принудительно выключается (`off_pwm`),
  если `hagl_m > force_off_above_hagl_m`;
- высотный gate применяется только по свежему HAGL
  (`hagl_timeout_ms`), а поведение при устаревшем HAGL задается
  `hagl_stale_action`:
  - `ignore` — игнорировать высотный gate;
  - `force_off` — принудительно выключать LED (значение по умолчанию);

Минимальный пример:

```json
{
  "fc": {
    "url": "udpin:0.0.0.0:14551"
  },
  "kernel": {
    "led_control": {
      "enabled": true,
      "servo_number": 7,
      "rc_mode_switch_enabled": true,
      "rc_mode_channel": 9,
      "mode_name": "led_mode",
      "mode_static": 0,
      "mode_auto": 1,
      "mode_beacon": 2,
      "off_pwm": 0,
      "static_pwm": 14000,
      "beacon_pwm": 18000,
      "beacon_hz": 1.0,
      "auto_pwm_min": 3000,
      "auto_pwm_max": 20000,
      "auto_no_illum_pwm": 0,
      "auto_require_armed": true,
      "force_off_above_hagl_m": 15.0,
      "hagl_timeout_ms": 1000,
      "hagl_stale_action": "force_off",
      "illum_target_norm": 0.3,
      "pi_kp": 0.12,
      "pi_ki": 0.03,
      "pi_integral_limit": 1.2,
      "brightness": {
        "enabled": true,
        "roi_frac": 0.7,
        "subsample": 2,
        "y_min": 16,
        "y_max": 235,
        "ema_alpha": 0.2
      }
    }
  }
}
```

### Режимы LED: как пользоваться

- `static` — постоянный PWM `static_pwm`.
- `beacon` — мигание `beacon_pwm` с частотой `beacon_hz`.
- `auto` — PI-регулирование к `illum_target_norm` по `brightness_norm`.

Переключение режимов выполняется one-shot командой `NAMED_VALUE_INT`:
значение режима достаточно отправить несколько раз (обычно 3) для
надежности доставки, постоянная отправка не требуется.

### Переключение режимов без инжектора

Ниже пример прямой отправки `NAMED_VALUE_INT` через `pymavlink`.
Актуально, когда `rc_mode_switch_enabled=false`.
По умолчанию используются значения:
- `static = 0`
- `auto = 1`
- `beacon = 2`
- имя поля: `led_mode` (`kernel.led_control.mode_name`)

Пример: переключить в `beacon` (3 отправки для надежности):

```bash
python3 - <<'PY'
from pymavlink import mavutil
import time

endpoint = "udpout:192.168.69.15:14551"
mode_name = b"led_mode"
mode_value = 2  # static=0, auto=1, beacon=2

m = mavutil.mavlink_connection(endpoint, source_system=201, source_component=1)
t0 = time.monotonic()
for _ in range(3):
    t_ms = int((time.monotonic() - t0) * 1000) & 0xFFFFFFFF
    m.mav.named_value_int_send(t_ms, mode_name, int(mode_value))
    time.sleep(0.05)
print("sent led_mode =", mode_value)
PY
```

Аналогично:
- `mode_value = 0` -> `static`
- `mode_value = 1` -> `auto`
- `mode_value = 2` -> `beacon`

### Практическая проверка режимов

Примеры с инжектором:

```bash
python3 /home/rtim/led_control_script/injector.py \
  --endpoint "udpout:192.168.69.15:14551" \
  --mode static \
  --mode-burst-count 3 \
  --rate-hz 10
```

```bash
python3 /home/rtim/led_control_script/injector.py \
  --endpoint "udpout:192.168.69.15:14551" \
  --mode beacon \
  --mode-burst-count 3 \
  --rate-hz 10
```

```bash
python3 /home/rtim/led_control_script/injector.py \
  --endpoint "udpout:192.168.69.15:14551" \
  --mode auto \
  --mode-burst-count 3 \
  --landing \
  --rate-hz 10
```

Просмотр логов LED и статуса триггера:

```bash
sudo journalctl -u gdc-optical-sensors.service -f -o cat \
  | grep -E "LED pwm sent|mode=auto|reason=auto_wait_armed|armed="
```

Ожидаемое поведение для `AUTO`:
- `DISARMED` + `auto_require_armed=true` -> `pwm=off_pwm`;
- `ARMED` -> активное PI-регулирование PWM при свежем входе;
- при `Illum_norm=n/a` -> `pwm=auto_no_illum_pwm` (по умолчанию `0`);
- высотный guard `force_off_above_hagl_m` действует всегда.

---

## Настройка `kernel.algorithm.flow_model` (legacy vs similarity)

### Что это делает
- `legacy_mean` (дефолт): текущее MAD + weighted-mean усреднение.
- `similarity`: линейный fit модели
  `u = a_x + s*x - omega*y`, `v = a_y + omega*x + s*y`.
- В FC по-прежнему уходят только компоненты translation:
  `roll_vector <- a_x`, `pitch_vector <- a_y`.
- `s`, `omega`, `FOE`, `fit_rmse`, `fit_inlier_ratio` публикуются как
  диагностика в `optical_flow_metrics`.

### Безопасный rollout
1. Оставить `enabled=false` (или `type=legacy_mean`) для штатного полета.
2. Включить `similarity` сначала для записи/аналитики логов.
3. Сравнить latency и устойчивость с baseline.
4. После валидации включать в боевой профиль.

### Минимальный пример конфига
```json
{
  "kernel": {
    "algorithm": {
      "flow_model": {
        "enabled": true,
        "type": "similarity",
        "center_mode": "image_center",
        "min_points": 8,
        "s_min_for_foe": 0.001,
        "robust": {
          "enabled": true,
          "method": "irls_huber",
          "irls_iters": 2,
          "huber_delta": 1.5
        }
      }
    }
  }
}
```

### Параметры тюнинга
- `min_points`:
  - слишком мало -> риск вырожденного решения;
  - практический старт: `8..12`.
- `robust.irls_iters`:
  - `1` почти как WLS;
  - `2..3` обычно достаточно;
  - больше 3 редко дает выгоду, но увеличивает CPU.
- `robust.huber_delta`:
  - меньше -> агрессивнее режет выбросы;
  - больше -> мягче, ближе к WLS;
  - старт: `1.0..2.0 px/frame`.
- `s_min_for_foe`:
  - порог валидности FOE, чтобы не делить на малый `s`;
  - старт: `1e-3`.

### Как интерпретировать метрики
- `model_s`:
  - `>0` expansion, `<0` contraction;
  - близко к нулю -> слабая scale-компонента.
- `model_omega`:
  - оценка вращения поля в плоскости изображения.
- `model_fit_rmse`:
  - ошибка аппроксимации модели (меньше лучше).
- `model_fit_inlier_ratio`:
  - доля согласованных точек (ближе к 1 лучше).
- `model_foe_x/model_foe_y`:
  - валидны только при `|s| >= s_min_for_foe`.

### CSV-лог LED-контроллера

Для записи телеметрии LED в отдельный CSV-файл:
- `csv_logs.enabled = true`
- `csv_logs.led_control_enabled = true`
- `csv_logs.led_control_filename = "led_control.csv"` (или свое имя)

В `led_control.csv` пишутся: `mode`, `reason`, `pwm`, `illum_norm`,
`armed`, `is_landing`, `fc_mode`, `hagl_m` и PI-диагностика
(`target_illum`, `error`, `p_term`, `i_term`, `integral`, `dt_s`,
`base_pwm`, `delta_pwm`, `target_pwm`).
