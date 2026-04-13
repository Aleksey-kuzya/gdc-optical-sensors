# Разбор OF-пайплайна в gdc-optical-sensors

Документ описывает текущую реализацию расчета optical flow, поиска и
отслеживания фичей между кадрами в `gdc-optical-sensors`.

## Короткие ответы на вопросы

- Да, в ядре используется OpenCV Lucas-Kanade:
  `cv2.calcOpticalFlowPyrLK`.
- Да, есть параметр, настраивающий число уровней пирамиды LK:
  `kernel.algorithm.lk.max_level`.
- Дополнительно есть отдельный параметр уровней для retry LK:
  `kernel.algorithm.lk.retry_max_level`.

## Где в коде это реализовано

- Ядро OF и трекинг:
  `GDCOpticalSensors/kernel/optical_flow.py`
- Конфиг алгоритма:
  `GDCOpticalSensors/config/optical_flow.py`
- Цикл обработки кадров и публикация в mailbox:
  `GDCOpticalSensors/launcher/optical_flow.py`

## Полная цепочка расчета optical flow

Ниже дан фактический порядок этапов для каждого кадра.

```mermaid
flowchart TD
    frameNV12[Frame NV12 from VideoInput]
    toGray[Convert NV12 to Gray]
    preProcess[GaussianBlur pre_process]
    processStart[OpticalFlow.process]
    firstFrameCheck{First frame?}
    detectOrReuse[Get or detect features]
    noCorners{No corners?}
    lkForward[LK forward calcOpticalFlowPyrLK]
    lkRetry[Optional LK retry]
    revCheck[Optional reverse-flow check]
    validMask[Keep st==1 points]
    trackerUpdate[FeatureTracker.update_after_lk]
    vectors[Build flow vectors good_new-good_old]
    madFilter[MAD outlier filter and weighted mean]
    amp[Apply amplification_factor]
    divergence[Compute radial divergence]
    publish[Publish optical_flow_camera and metrics]

    frameNV12 --> toGray --> preProcess --> processStart
    processStart --> firstFrameCheck
    firstFrameCheck -->|yes| publish
    firstFrameCheck -->|no| detectOrReuse --> noCorners
    noCorners -->|yes| publish
    noCorners -->|no| lkForward --> lkRetry --> revCheck --> validMask
    validMask --> trackerUpdate --> vectors --> madFilter --> amp --> divergence --> publish
```

## Детально по шагам

### 1) Получение кадра и pre-process

В `launcher/optical_flow.py`:

1. Кадр приходит как NV12.
2. Преобразуется в серый (`cv2.COLOR_YUV2GRAY_NV12`).
3. Прогоняется через `of.pre_process()`:
   - в ядре это `cv2.GaussianBlur(...)`;
   - одновременно сохраняются тайминги pre-process.

### 2) Старт `OpticalFlow.process()`

В `OpticalFlow.process()`:

- Инициализируются тайминги и технические счетчики.
- Если это первый кадр:
  - он просто запоминается как `prev_image`;
  - flow не считается (возвращаются пустые массивы).

### 3) Поиск или переиспользование фичей

Этап `FeatureTracker.get_or_detect(prev_image)`:

- Если треков нет или пришло время пересканировать:
  - вызывается `cv2.goodFeaturesToTrack(...)`;
  - параметры детектора берутся из адаптивной логики
    (`base/relaxed/emergency` по числу сбоев).
- Иначе используется текущий пул `tracked_features`.

Если после этого `corners0` пустой:

- либо включается fallback-предикция из истории;
- либо выполняется reset трекера и возврат пустого результата.

### 4) LK трекинг между кадрами

#### Forward LK (основной)

Вызывается:

- `cv2.calcOpticalFlowPyrLK(prev_image, curr_image, corners0, ...)`.

Параметры задаются в `_lk_params()`:

- `winSize = lk.win_size`
- `maxLevel = lk.max_level`
- `criteria = (COUNT|EPS, lk.max_iterations, lk.epsilon)`

#### Retry LK (опциональный)

Если `lk.retry_enabled=true` и валидных точек мало:

- выполняется повторный `calcOpticalFlowPyrLK` с облегченной конфигурацией:
  - `maxLevel = lk.retry_max_level`
  - `max_iterations = lk.retry_max_iterations`.

Используется только если retry дал больше валидных точек, чем базовый прогон.

#### Reverse-flow check (опциональный)

Если `rev_flow_enabled=true`:

- выполняется обратный LK (`curr -> prev`) на валидных точках;
- точка подтверждается, если обратное смещение не превышает
  `rev_flow_dist_threshold`.

Это дополнительная фильтрация некорректных треков.

### 5) Обновление трекера и top-up

После LK берутся только точки со статусом `st == 1`.

Если валидные точки есть:

- `FeatureTracker.update_after_lk(...)` обновляет пул треков;
- работает state machine (`STABLE/DEGRADED/RECOVERING`);
- при необходимости включается top-up:
  - по недобору количества;
  - по деградации пространственного покрытия;
  - c budget-aware ограничением;
  - опционально с tiled detection.

Если валидных точек нет:

- fallback из истории или reset (по настройкам fallback).

### 6) Построение векторов и робастная агрегация

Вектора считаются как:

- `flow_vectors = good_new - good_old`.

Далее применяется ветка агрегации по `kernel.algorithm.flow_model.type`:

- `legacy_mean` (поведение по умолчанию):
  - `_filter_outliers_and_average(...)`;
  - MAD-фильтрация выбросов по X и Y;
  - усреднение inlier-векторов с весами `1/(LK error + eps)`.
- `similarity` (опционально, при `flow_model.enabled=true`):
  - оценивается линейная модель:
    - `u = a_x + s*x - ω*y`
    - `v = a_y + ω*x + s*y`
  - сначала WLS с весами `1/(LK error + eps)`;
  - затем опционально IRLS-Huber (`flow_model.robust.*`);
  - если точек недостаточно/решение вырождено — fallback на `legacy_mean`.

Для `optical_flow_camera` в FC передаются:

- `roll_vector <- a_x` (или legacy `flow_x`),
- `pitch_vector <- a_y` (или legacy `flow_y`).

После этого применяется:

- `amplification_factor`.

### 7) Divergence и диагностические метрики similarity

Вычисляется в `_compute_flow_divergence(...)`:

- берется радиальная проекция векторов относительно центра кадра;
- затем деление на расстояние до центра;
- MAD-фильтрация по divergence.

Важно:

- в текущей реализации нет вычитания среднего движения
  (`flows - mean_flow`) перед радиальной проекцией.

Для `similarity` дополнительно формируются диагностические метрики:

- `s` — изотропный scale (expansion/contraction),
- `omega` — in-plane rotation,
- `fit_rmse`, `fit_inlier_ratio`,
- derived `FOE`:
  - `foe_x = -a_x / s`,
  - `foe_y = -a_y / s`,
  - вычисляется только при `|s| >= s_min_for_foe`.

`FOE` на этом этапе не используется в контуре управления и публикуется только
как диагностика.

### 8) Публикация результатов

`launcher` публикует в mailbox:

- `optical_flow_camera` (основной поток в FC),
- `optical_flow_metrics` (расширенные метрики),
- `optical_flow_stream` (для стрима/записи при включении),
- CSV debug (`kernel_latency`, `flow_vectors`, `quality_breakdown`) при
  активированных флагах.

## Ключевые параметры конфига (LK и feature tracking)

Путь в конфиге: `kernel.algorithm.*`

### Lucas-Kanade (`kernel.algorithm.lk`)

- `win_size`: окно LK (например `(21, 21)`).
- `max_level`: максимальный уровень пирамиды LK.
- `max_iterations`: число итераций в criteria.
- `epsilon`: точность останова в criteria.
- `retry_enabled`: включение retry LK.
- `retry_min_valid_points`: порог для retry.
- `retry_max_level`: уровень пирамиды для retry.
- `retry_max_iterations`: итерации для retry.

### Базовые фичи (`kernel.algorithm.feature_detection`)

- `max_corners`
- `quality_level`
- `min_distance`
- `block_size`

### Трекинг и восстановление (`kernel.algorithm.tracking`)

- `min_features_threshold`
- `search_interval`
- `topup_enabled`
- `topup_target_count`
- `topup_min_count`
- `topup_max_add`
- `topup_budget_ms`
- `topup_tiled_detection`
- `topup_tile_grid`
- `topup_spread_enabled`
- `topup_min_coverage_ratio`
- `radius_prune_enabled`
- `radius_prune_radius_px`

### Валидация и фильтрация (`kernel.algorithm`)

- `rev_flow_enabled`
- `rev_flow_dist_threshold`
- `outlier_threshold` (MAD)
- `amplification_factor`

### Similarity model (`kernel.algorithm.flow_model`)

- `enabled`: включение model-based агрегации.
- `type`: `legacy_mean` или `similarity`.
- `center_mode`: `image_center` или `principal_point`
  (пока как диагностический центр).
- `min_points`: минимальное число точек для fit.
- `s_min_for_foe`: минимальный `|s|` для валидного `FOE`.
- `robust.enabled`: включение IRLS.
- `robust.method`: `irls_huber` или `none`.
- `robust.irls_iters`: число итераций IRLS.
- `robust.huber_delta`: порог Huber в px/frame.

### Fallback (`kernel.algorithm.fallback`)

- `max_consecutive_failures`
- `max_history_size`
- `recovery_frames`

## Практические комментарии для тюнинга надежности

- Если много ложных треков:
  - уменьшать `rev_flow_dist_threshold`,
  - усиливать `outlier_threshold` только аккуратно.
- Если не хватает точек:
  - повышать `max_corners`, снижать `quality_level`,
  - корректировать top-up параметры (`topup_*`).
- Если latency растет:
  - уменьшать `max_level`,
  - при необходимости отключать `retry_enabled`.
- Если flow дергается:
  - смотреть `outlier_threshold`, `rev_flow_enabled`,
  - и отдельно стабилизацию выхода в `flow_stabilization`.
