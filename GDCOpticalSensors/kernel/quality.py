"""
Модуль оценки качества кадра для optical flow.

Содержит функции для вычисления пригодности изображения
на основе освещённости, контраста и других метрик.
"""

import numpy as np


def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def compute_illum_quality(
    frame_nv12: np.ndarray,
    height: int,
    width: int,
    roi_frac: float = 0.7,
    subsample: int = 2,
    t_dark: int = 20,
    t_bright: int = 231,
    mid_target: int = 126,
    mid_tol: int = 90,
    dark_tol: float = 0.20,
    bright_tol: float = 0.05,
) -> int:
    """
    Вычисляет оценку освещённости кадра по Y-плоскости NV12.

    Возвращает качество 0..255:
      - 255 = идеальная освещённость (медиана ~mid_target, нет клиппинга)
      - 0 = очень плохая (слишком темно/светло или много клиппинга)

    Args:
        frame_nv12: NV12-кадр как np.ndarray формы (height*3//2, width)
        height: высота Y-плоскости (не всего NV12-буфера)
        width: ширина кадра
        roi_frac: доля центра кадра для анализа (0..1)
        subsample: шаг субдискретизации (2 = каждый 2-й пиксель)
        t_dark: порог "тёмного" пикселя (video range ~20)
        t_bright: порог "яркого" пикселя (video range ~231)
        mid_target: целевая медиана яркости
        mid_tol: допуск отклонения медианы от mid_target
        dark_tol: макс. допустимая доля тёмных пикселей
        bright_tol: макс. допустимая доля ярких пикселей

    Returns:
        int: качество освещённости 0..255
    """
    # Извлекаем Y-плоскость (первые height строк)
    y_plane = frame_nv12[:height, :width]

    # ROI: центр кадра
    margin_y = int(height * (1 - roi_frac) / 2)
    margin_x = int(width * (1 - roi_frac) / 2)
    y_roi = y_plane[margin_y : height - margin_y, margin_x : width - margin_x]

    # Субдискретизация для экономии CPU
    y_sampled = y_roi[::subsample, ::subsample].ravel()

    if y_sampled.size == 0:
        return 0

    # Гистограмма 256 бинов
    hist, _ = np.histogram(y_sampled, bins=256, range=(0, 256))
    total = y_sampled.size

    # Кумулятивная сумма для перцентилей
    cumsum = np.cumsum(hist)

    # P50 (медиана)
    p50_idx = np.searchsorted(cumsum, total * 0.5)
    p50 = int(p50_idx)

    # Доля клиппинга
    dark_count = int(cumsum[t_dark]) if t_dark < 256 else 0
    bright_count = int(total - cumsum[t_bright - 1]) if t_bright > 0 else 0
    dark_frac = dark_count / total
    bright_frac = bright_count / total

    # Скоринг
    q_mid = clamp01(1.0 - abs(p50 - mid_target) / mid_tol)
    q_clip = clamp01(1.0 - dark_frac / dark_tol) * clamp01(
        1.0 - bright_frac / bright_tol
    )
    illum_quality = int(round(255 * q_mid * q_clip))

    return illum_quality


def compute_brightness_norm(
    frame_nv12: np.ndarray,
    height: int,
    width: int,
    roi_frac: float = 0.7,
    subsample: int = 2,
    y_min: int = 16,
    y_max: int = 235,
    bright_percentile: float = 90.0,
    bright_weight: float = 0.7,
    median_weight: float = 0.3,
) -> float:
    """
    Вычисляет нормализованную яркость кадра (0..1) по Y-плоскости.

    Это отдельная метрика для прикладной логики (например, LED), не связанная
    с quality-гейтами optical flow. Метрика является смешанной:
    комбинация яркого перцентиля ROI и медианы ROI.
    """
    y_plane = frame_nv12[:height, :width]

    margin_y = int(height * (1 - roi_frac) / 2)
    margin_x = int(width * (1 - roi_frac) / 2)
    y_roi = y_plane[margin_y : height - margin_y, margin_x : width - margin_x]

    y_sampled = y_roi[::subsample, ::subsample].ravel()
    if y_sampled.size == 0:
        return 0.0

    y_lo = float(min(y_min, y_max))
    y_hi = float(max(y_min, y_max))
    if y_hi - y_lo <= 1e-6:
        return 0.0

    y_med = float(np.median(y_sampled))
    p = float(np.clip(bright_percentile, 50.0, 100.0))
    y_bright = float(np.percentile(y_sampled, p))

    med_norm = clamp01((y_med - y_lo) / (y_hi - y_lo))
    bright_norm = clamp01((y_bright - y_lo) / (y_hi - y_lo))

    w_bright = max(0.0, float(bright_weight))
    w_med = max(0.0, float(median_weight))
    w_sum = w_bright + w_med
    if w_sum <= 1e-6:
        return med_norm

    return clamp01((w_bright * bright_norm + w_med * med_norm) / w_sum)


def compute_coverage_ratio(
    flow_points: np.ndarray,
    width: int,
    height: int,
    grid_rows: int = 6,
    grid_cols: int = 8,
) -> float:
    """
    Оценивает пространственное покрытие фичей: доля занятых клеток grid.
    """
    if (
        flow_points is None
        or len(flow_points) == 0
        or width <= 0
        or height <= 0
    ):
        return 0.0

    pts = np.asarray(flow_points).reshape(-1, 2)
    if pts.size == 0:
        return 0.0

    cell_w = max(1.0, float(width) / float(grid_cols))
    cell_h = max(1.0, float(height) / float(grid_rows))
    occupied = set()

    for x, y in pts:
        if x < 0 or y < 0 or x >= width or y >= height:
            continue
        c = int(x // cell_w)
        r = int(y // cell_h)
        c = min(max(c, 0), grid_cols - 1)
        r = min(max(r, 0), grid_rows - 1)
        occupied.add((r, c))

    total = grid_rows * grid_cols
    return float(len(occupied)) / float(total) if total > 0 else 0.0


def compute_temporal_quality(
    curr_flow_x: float,
    curr_flow_y: float,
    prev_flow_x: float,
    prev_flow_y: float,
    dt_s: float,
    jerk_ref: float,
) -> float:
    """
    q_temporal = 1 / (1 + |Δflow|/dt / jerk_ref).
    Чем выше рывок, тем ниже качество.
    """
    if dt_s <= 1e-6 or jerk_ref <= 1e-6:
        return 1.0
    dfx = curr_flow_x - prev_flow_x
    dfy = curr_flow_y - prev_flow_y
    jerk = float(np.sqrt(dfx * dfx + dfy * dfy) / dt_s)
    return float(1.0 / (1.0 + jerk / jerk_ref))


def weighted_geometric_mean(components: dict, weights: dict) -> float:
    """
    Взвешенное геометрическое среднее для компонентов 0..1.
    Компоненты с нулевым весом игнорируются.
    """
    weighted_sum = 0.0
    weight_total = 0.0
    for key, value in components.items():
        w = float(weights.get(key, 0.0))
        if w <= 0.0:
            continue
        v = clamp01(float(value))
        # epsilon, чтобы log не уходил в -inf
        weighted_sum += w * np.log(max(v, 1e-6))
        weight_total += w
    if weight_total <= 0.0:
        return 0.0
    return float(np.exp(weighted_sum / weight_total))


def apply_quality_hard_gates(
    q: float,
    *,
    track_ratio: float,
    inlier_ratio: float,
    coverage_ratio: float,
    consistency: float,
    features_count: int,
    gates,
    consistency_min_override: float | None = None,
) -> float:
    """
    Применяет hard-gates: при провале любого порога quality опускается в 0.
    """
    if track_ratio < float(gates.min_track_ratio):
        return 0.0
    if inlier_ratio < float(gates.min_inlier_ratio):
        return 0.0
    if coverage_ratio < float(gates.min_coverage_ratio):
        return 0.0
    min_consistency = (
        float(gates.min_consistency)
        if consistency_min_override is None
        else float(consistency_min_override)
    )
    if consistency < min_consistency:
        return 0.0
    if int(gates.min_features_count) > 0 and features_count < int(
        gates.min_features_count
    ):
        return 0.0
    return clamp01(q)
