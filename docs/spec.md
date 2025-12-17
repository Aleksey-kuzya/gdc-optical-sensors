## Спецификация CV-алгоритма Optical Flow (текущее состояние кода)

### Область действия
Этот документ фиксирует **фактическое поведение текущей реализации** вычисления optical flow и публикации результатов.

- **CV ядро**: `GDCOpticalSensors/kernel/optical_flow.py` (`class OpticalFlow`)
- **Контур исполнения/публикации**: `GDCOpticalSensors/launcher/optical_flow.py` (`optical_flow_loop`)
- **Форматы сообщений**: `GDCOpticalSensors/platforms/types/data.py`
- **Отрисовка/стрим/рекордер**: `GDCOpticalSensors/utils/debugger.py`

Цель: обеспечить **стабильную частоту публикации** результатов (в FC/метрики/видеострим) даже при деградации трекинга точек.

---

### Термины и единицы измерения
- **Кадр**: изображение в формате NV12, полученное из `VideoInput.get_frame()`.
- **timestamp_ns**: монотонное время `time.perf_counter_ns()` в наносекундах, используется для синхронизации/PTS/оценки лага.
- **capture_time_s**: монотонное время `time.perf_counter()` в секундах, используется в CV ядре для расчёта `dt_s`.
- **dt_s**: интервал времени между соседними кадрами, сек.
- **flow (в ядре)**: оценка среднего смещения в пикселях (после фильтрации выбросов), приведённая к масштабу “после resize” и затем масштабированная назад по `scale_factor`.

Важно: в `OpticalFlowMetricsData.time_usec` и в метаданных `Message(...)` сейчас передаётся **timestamp_ns**, несмотря на название `time_usec`.

---

### Входы и выходы

#### Входы CV ядра
Функции:
- `OpticalFlow.pre_process(gray: np.ndarray) -> np.ndarray`
- `OpticalFlow.process(curr_image_grey: np.ndarray, capture_time_s: float) -> (flow_points, flow_vectors_x, flow_vectors_y, dt_s)`

Требования к входу `process()`:
- `curr_image_grey` — `np.uint8`, 2D (grayscale).
- `capture_time_s` — время кадра в **секундах** (`time.perf_counter()`).

#### Выходы CV ядра (`process`)
Возвращаемые значения:
- `flow_points`: `np.ndarray` формы `(N, 1, 2)` или пустой массив.
- `flow_vectors_x`: `np.ndarray` формы `(N,)` или пустой массив.
- `flow_vectors_y`: `np.ndarray` формы `(N,)` или пустой массив.
- `dt_s`: `float` (сек). На первом кадре `0.0`.

Гарантии:
- Реализация может вернуть **пустые массивы** при деградации (нет corners/нет валидных треков); это не является исключением.

#### Выходы контура публикации (launcher)
`optical_flow_loop` публикует три типа данных:
- `OpticalFlowData` в канал `"optical_flow_camera"` (для FC)
- `OpticalFlowMetricsData` в канал `"optical_flow_metrics"`
- `OpticalFlowStreamData` в канал `"optical_flow_stream"` (для стрима/рекордера)

Ключевой контракт (после изменения): **публикация НЕ пропускается из‑за пустых точек**.

---

### Режимы работы и контракт частоты

#### Suspended
В `optical_flow_loop` переменная `suspended` стартует как `True`.
- До получения команды `CommandType.RESUME` CV не выполняется.
- Публикуется нулевой flow и пустые массивы точек.
- `OpticalFlowStreamData.mode = "suspend"`, `quality = 245`.

#### Track / No features / Fallback / Init
После вызова `process()` лаунчер вычисляет:
- `features_count = len(flow_points)`
- `dt_s` из `_dt`
- `fallback_status = of.get_fallback_status()`

Определение `mode`:
- `init`: `dt_s <= 1e-6` и `features_count == 0`
- `fallback`: `features_count == 0` и `consecutive_failures > 0`
- `track`: `features_count > 0`
- `no_features`: иначе (точек нет, но fallback ещё не активен)

Определение `quality`:
- `quality` вычисляется **по освещённости** кадра (а не по количеству точек):
  - источник: `GDCOpticalSensors/kernel/quality.py::compute_illum_quality()`
  - вход: NV12 кадр (используется Y-плоскость, центральный ROI, субдискретизация)
  - метрики: медиана яркости `P50` + доли клиппинга в тенях/светах
  - выход: `illum_quality` в диапазоне `0..255`
  - сглаживание: EMA по времени в `launcher/optical_flow.py`:
    - `illum_q_ema = (1-alpha)*illum_q_ema + alpha*illum_q_raw`, `alpha≈0.2`
  - итог: `quality = round(illum_q_ema)` (int 0..255)
  - параметры берутся из конфига: `kernel.quality.*` (см. `GDCOpticalSensors/config/optical_flow.py`)
  - отключение динамики:
    - если `kernel.quality.enabled = false`, то `quality` фиксируется в `kernel.quality.static_value` (по умолчанию 245)

Контракт частоты:
- Даже при `mode in {fallback, no_features, init}` отправка сообщений продолжается на каждой итерации цикла.

---

### Алгоритм CV ядра (по шагам)

#### 1) Предобработка
`pre_process`: Gaussian Blur с ядром `(3, 3)`.

#### 2) ROI и масштаб
В начале `process()`:
- Выполняется center-crop по `crop_factor`.
- Выполняется resize по `scale_factor`.

Параметры:
- `self.crop_factor` (по умолчанию 1.0)
- `self.scale_factor` (по умолчанию 1.0)

#### 3) Инициализация
Если `prev_image` отсутствует:
- сохраняется `prev_image = curr_image_grey` и `prev_image_time = capture_time_s`
- возвращаются пустые массивы и `dt_s = 0.0`

#### 4) Поиск и управление features
- Хранятся `tracked_features` и `feature_lifetime`.
- Новые features ищутся `cv2.goodFeaturesToTrack(self.prev_image, mask=None, **feature_params)` только при `need_new_features=True`.

Условия `need_new_features` (текущее поведение):
- если `tracked_features is None` -> True
- иначе, если `feature_lifetime % feature_search_interval == 0` и `len(tracked_features) < min_features_threshold`:
  - вводится задержка “подумать 2 секунды”: `dt_features` через `time.perf_counter()`
  - только если прошло >2.0 сек, тогда `need_new_features=True`
- иначе -> False

`feature_params` выбираются адаптивно по `consecutive_failures`:
- `0` -> `base_feature_params`
- `1..2` -> `relaxed_feature_params`
- `>=3` -> экстренный режим (maxCorners=500, qualityLevel=0.001, minDistance=5, blockSize=3)

#### 5) LK трекинг
Вычисляется KLT:
- `cv2.calcOpticalFlowPyrLK(prev, curr, corners0, None, winSize=(21,21), maxLevel=3, criteria=(COUNT|EPS, 30, 0.01))`
- если `np.sum(st) < 10` выполняется повторный вызов (с теми же параметрами)

#### 6) Reverse-flow check (опционально)
Если `rev_flow_enabled=True`:
- рассчитывается обратный KLT для валидных точек
- точка сохраняется, если:
  - forward `st==1`
  - reverse `stRev==1`
  - расстояние `||p0 - p0_back|| <= 0.5`

#### 7) Обновление состояния и dt
- `dt_s = capture_time_s - prev_image_time`
- `prev_image` обновляется текущим кадром

#### 8) Отбор валидных точек
- `good_new = corners1[st==1]`, `good_old = corners0[st==1]`, `good_errors = err[st==1]`
- Если `good_new` пустой:
  - увеличивается `consecutive_failures`
  - при наличии истории используется предсказание `_get_predicted_flow(dt_s)` и возвращаются пустые массивы
  - иначе сбрасываются features и возвращаются пустые массивы

#### 9) Оценка flow
- `flow_vectors = (good_new - good_old)`
- веса: `weights = 1/(err + 1e-6)`
- выбросы фильтруются по MAD отдельно по x и y:
  - `valid_x = |x - median_x| <= outlier_threshold * mad_x`
  - `valid_y = |y - median_y| <= outlier_threshold * mad_y`
- итоговые `flow_x, flow_y` = взвешенное среднее по валидным точкам, либо медиана
- масштабирование назад:
  - `flow_x *= (1/scale_factor) * amplification_factor`
  - `flow_y *= (1/scale_factor) * amplification_factor`

#### 10) Возврат точек/векторов
- `scaled_good_new = good_new * (1/scale_factor)`
- `flow_vectors_x = flow_vectors[:,0] * (1/scale_factor)`
- `flow_vectors_y = flow_vectors[:,1] * (1/scale_factor)`

---

### Публикация в FC (нормализация)
В `launcher/optical_flow.py`:
- `rate_hz = 1/dt_s` (если `dt_s>0`), иначе `dst_fps` из конфига
- нормализация:
  - `roll_vector = of.get_roll_vector() * rate_hz / (width/2)`
  - `pitch_vector = of.get_pitch_vector() * rate_hz / (height/2)`

Примечание: поля `OpticalFlowData.flow_x/flow_y` объявлены как `int`, но фактически передаются float.

---

### Известные ограничения/несоответствия (фиксируем как факт)
- **Координаты точек при crop_factor < 1.0**:
  - CV ядро делает center-crop, но при возврате точек **не добавляет offset** `(start_x, start_y)`.
  - Потребители (`draw_optical_flow_vectors`) рисуют точки на полном кадре `width x height`, что при crop даст смещение.
  - Рекомендация для текущего состояния: держать `crop_factor = 1.0` либо исправить маппинг координат (TODO).
- **Поля времени**:
  - `OpticalFlowStreamData.timestamp_ns` — ns (корректно).
  - `OpticalFlowMetricsData.time_usec` по названию microseconds, но сейчас туда кладётся ns.

---

### Критерии приёмки текущего контракта
- При любом поведении CV (0 точек, fallback, init) процесс **не должен пропускать публикацию**.
- `dt_s` должен быть в секундах и быть согласованным между кадрами.
- `mode` и `quality` должны отражать деградацию трекинга без влияния на частоту выдачи.

---

### Частичный добор точек (реализовано)
После успешного LK-трекинга, если число выживших треков низкое, ядро **додетектит** новые точки на текущем кадре и добавляет их к `tracked_features` для следующей итерации.

Цель: снизить частоту полного re-init при деградации, поддерживая “пул” треков без резких провалов.

Текущее поведение (факт реализации):
- Добор включён: `feature_topup_enabled = True`.
- Если `len(tracked_features) < feature_topup_min_count` (по умолчанию 60), выполняется детект новых точек.
- Цель — довести до `feature_target_count` (по умолчанию 100), но не добавлять больше `feature_topup_max_add` за кадр (по умолчанию 40).
- Детект выполняется на **текущем кадре** (который уже сохранён в `prev_image`), с **маской** вокруг существующих точек:
  - вокруг каждой существующей точки рисуется “запретная” область радиуса `max(feature_topup_min_distance_px, feature_params.minDistance)` (по умолчанию ~12px).
- Важно: добавленные точки **не участвуют в расчёте flow текущего кадра** (у них нет соответствия в prev), а используются со следующего кадра.
