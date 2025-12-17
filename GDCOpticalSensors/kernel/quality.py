"""
Модуль оценки качества кадра для optical flow.

Содержит функции для вычисления пригодности изображения
на основе освещённости, контраста и других метрик.
"""

import numpy as np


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
    def clamp01(x: float) -> float:
        return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)

    q_mid = clamp01(1.0 - abs(p50 - mid_target) / mid_tol)
    q_clip = clamp01(1.0 - dark_frac / dark_tol) * clamp01(
        1.0 - bright_frac / bright_tol
    )
    illum_quality = int(round(255 * q_mid * q_clip))

    return illum_quality
