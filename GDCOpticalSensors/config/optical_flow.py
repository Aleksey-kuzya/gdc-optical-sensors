"""
GDCOpticalSensors.config.optical_flow

This module contains the configuration for the OpticalFlow.
"""

from typing import Optional, Tuple, Type

from pydantic import BaseModel, Field, model_validator

from GDCOpticalSensors.config.manager import (
    AsyncConfigManager,
    SyncConfigManager,
)


class VideoInputConfig(BaseModel):
    """Video configuration."""

    device: str = "/dev/video0"
    width: int = 640
    height: int = 480
    src_fps: int = 90
    dst_fps: int = 60


class VideoRecordingConfig(BaseModel):
    """Video recording configuration."""

    enabled: bool = False
    output_directory: str = "/media/gdc-optical-sensors/data"
    max_storage_size_mb: int = 8096  # Maximum storage size in MB
    color_format: str = "NV12"
    chunk_rotation_enabled: bool = Field(
        default=True,
        description=(
            "Включить Python-ротацию файлов записи: каждые "
            "chunk_duration_s секунд закрывать/открывать новый mp4."
        ),
    )
    chunk_duration_s: int = Field(
        default=30,
        ge=1,
        description="Длительность сегмента записи в секундах.",
    )
    debug_logging: bool = Field(
        default=False,
        description=(
            "Включить подробные логи процесса записи видео: старт/стоп, "
            "счетчик принятых кадров и коды возврата gstshim_push_frame."
        ),
    )
    only_when_armed: bool = Field(
        default=False,
        description=(
            "Записывать CSV-логи и видео только в состоянии ARMED "
            "(при DISARMED запись пропускается)."
        ),
    )


class VideoStreamConfig(BaseModel):
    """Video output configuration."""

    enabled: bool = Field(
        default=False,
        description=(
            "Включить процесс видеострима (Sib5xVideoStream) "
            "и публикацию потока в mediamtx."
        ),
    )
    mode: str = Field(
        default="rtsp",
        description=(
            "Куда выводить видеопоток: 'shm' (shmsink), 'rtsp' (publish в "
            "mediamtx через rtspclientsink) или 'window' "
            "(локальное OpenCV окно)"
        ),
    )
    socket_path: str = "/tmp/gst_shm_stream"
    dst_fps: int = 60
    max_lag_s: float = Field(
        default=0.5,
        description=(
            "Максимально допустимый лаг кадра (сек) относительно текущего "
            "времени; при превышении будет лог и сброс накопившейся очереди."
        ),
    )

    # RTSP publish (mode='rtsp')
    rtsp_url: str = "rtsp://127.0.0.1:8554/optical"
    rtsp_protocols: str = "udp"
    h264_bitrate: int = 250_000  # bits/s
    h264_gop: int = 60


class IlluminationQualityConfig(BaseModel):
    """Параметры оценки освещённости (illum_quality) по NV12 Y-плоскости."""

    roi_frac: float = Field(
        default=0.95,
        ge=0.1,
        le=1.0,
        description="Доля центра кадра (0..1) для анализа освещённости.",
    )
    subsample: int = Field(
        default=3,
        ge=1,
        le=16,
        description=(
            "Субдискретизация по пикселям (1=без, 2=каждый 2-й и т.д.)."
        ),
    )

    # Пороги клиппинга в видеодиапазоне (часто после декодера: 16..235)
    t_dark: int = Field(
        default=20,
        ge=0,
        le=255,
        description=(
            "Порог тёмных пикселей (Y<=t_dark считается тенью/клиппингом)."
        ),
    )
    t_bright: int = Field(
        default=231,
        ge=0,
        le=255,
        description=(
            "Порог ярких пикселей (Y>=t_bright считается светом/клиппингом)."
        ),
    )

    # Целевой уровень яркости (медиана) и допуск
    mid_target: int = Field(
        default=126,
        ge=0,
        le=255,
        description=(
            "Целевая медиана яркости (P50) для нормальной освещённости."
        ),
    )
    mid_tol: int = Field(
        default=90,
        ge=1,
        le=255,
        description=(
            "Допуск отклонения медианы от mid_target (чем больше, тем мягче)."
        ),
    )

    # Допустимые доли клиппинга
    dark_tol: float = Field(
        default=0.20,
        ge=0.0,
        le=1.0,
        description=(
            "Максимально допустимая доля тёмных пикселей "
            "(иначе quality падает)."
        ),
    )
    bright_tol: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description=(
            "Максимально допустимая доля ярких пикселей "
            "(иначе quality падает)."
        ),
    )


class CompositeQualityWeightsConfig(BaseModel):
    """Веса компонентов составного quality (геометрическое среднее)."""

    illum: float = Field(
        default=1.0,
        ge=0.0,
        description=(
            "Вес компонента q_illum (освещённость/клиппинг). "
            "Больше вес -> сильнее влияние качества освещения на q_total."
        ),
    )
    track: float = Field(
        default=6.0,
        ge=0.0,
        description=(
            "Вес компонента q_track = tracked_features / target_features. "
            "Больше вес -> сильнее штраф за малое число валидно трекаемых "
            "фичей (от максимально возможного)."
        ),
    )
    inlier: float = Field(
        default=3.0,
        ge=0.0,
        description=(
            "Вес компонента q_inlier = inlier_count / flow_vectors_count "
            "Больше вес -> сильнее штраф за большое количество фичей не"
            "прошедших MAD фильтрацию (по отклонению от медианных значений"
            "векторов по x и y)."
        ),
    )
    consistency: float = Field(
        default=3.0,
        ge=0.0,
        description=(
            "Вес компонента q_consistency (согласованность векторов потока). "
            "Больше вес -> сильнее штраф при большом разбросе векторов фичей "
            "по амплитуде/направлению среди прошедших MAD фильтрацию."
        ),
    )
    coverage: float = Field(
        default=4.0,
        ge=0.0,
        description=(
            "Вес компонента "
            "q_coverage = occupied_grid_cells / total_grid_cells. "
            "Больше вес -> сильнее влияние пространственного покрытия кадра "
            "фичами при трекинге."
        ),
    )
    temporal: float = Field(
        default=6.0,
        ge=0.0,
        description=(
            "Вес компонента q_temporal (штраф за рывок |Δflow|/dt). "
            "Больше вес -> выше штраф за сильные рывки общего потока."
        ),
    )


class CompositeQualityComponentsConfig(BaseModel):
    """Включение/отключение расчета отдельных компонентов quality."""

    illum: bool = Field(
        default=False,
        description=(
            "Считать q_illum (освещённость). "
            "False: компонент исключается из q_total."
        ),
    )
    track: bool = Field(
        default=True,
        description=(
            "Считать q_track (tracked/target). "
            "False: компонент исключается из q_total."
        ),
    )
    inlier: bool = Field(
        default=True,
        description=(
            "Считать q_inlier (доля inlier после reverse-check/MAD). "
            "False: компонент исключается из q_total."
        ),
    )
    consistency: bool = Field(
        default=True,
        description=(
            "Считать q_consistency (согласованность inlier-векторов). "
            "False: компонент исключается из q_total."
        ),
    )
    coverage: bool = Field(
        default=True,
        description=(
            "Считать q_coverage (пространственное покрытие фичами). "
            "False: компонент исключается из q_total."
        ),
    )
    temporal: bool = Field(
        default=True,
        description=(
            "Считать q_temporal (штраф за |Δflow|/dt). "
            "False: компонент исключается из q_total."
        ),
    )


class CompositeQualityCoverageConfig(BaseModel):
    """Параметры q_coverage по сетке занятых клеток."""

    grid_rows: int = Field(default=6, ge=1, le=32)
    grid_cols: int = Field(default=8, ge=1, le=32)


class CompositeQualityTemporalConfig(BaseModel):
    """Параметры q_temporal на основе штрафа за рывок."""

    jerk_ref: float = Field(
        default=10.0,
        ge=0.1,
        description=(
            "Опорное значение |Δflow|/dt. Выше — q_temporal стремится к 0."
        ),
    )


class CompositeQualityConsistencyObservabilityConfig(BaseModel):
    """Параметры валидности q_consistency при малом движении."""

    enabled: bool = Field(
        default=True,
        description=(
            "Включить оценку наблюдаемости движения для q_consistency. "
            "При малом |v_mean| компонент плавно ослабляется к нейтральному 1.0."
        ),
    )
    mean_abs_low: float = Field(
        default=0.10,
        ge=0.0,
        description=(
            "Нижний порог |v_mean| (px/frame): ниже него observability=0 "
            "и q_consistency становится нейтральным."
        ),
    )
    mean_abs_high: float = Field(
        default=0.70,
        ge=0.0,
        description=(
            "Верхний порог |v_mean| (px/frame): выше него observability=1 "
            "и q_consistency используется в полном объеме."
        ),
    )
    scale_gate_min_consistency: bool = Field(
        default=True,
        description=(
            "Плавно масштабировать порог min_consistency как "
            "min_consistency_eff = observability * min_consistency."
        ),
    )


class CompositeQualityGatesConfig(BaseModel):
    """Hard-gates для безопасного занижения quality.

    Важно: если любая метрика ниже своего минимума, итоговый q_total
    принудительно становится 0 (жёсткое отсечение).
    """

    min_track_ratio: float = Field(
        default=0.08,
        ge=0.0,
        le=1.0,
        description=(
            "Минимум для q_track = tracked_features / target_features. "
            "Если q_track < порога, quality=0."
        ),
    )
    min_inlier_ratio: float = Field(
        default=0.10,
        ge=0.0,
        le=1.0,
        description=(
            "Минимум для q_inlier = inlier_count / flow_vectors_count "
            "(после reverse-check/MAD). Если q_inlier < порога, quality=0."
        ),
    )
    min_coverage_ratio: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description=(
            "Минимум для q_coverage = occupied_grid_cells / total_grid_cells. "
            "Если покрытие кадра ниже порога, quality=0."
        ),
    )
    min_consistency: float = Field(
        default=0.08,
        ge=0.0,
        le=1.0,
        description=(
            "Минимум для q_consistency (0..1): оценка согласованности "
            "векторов потока, где 1=стабильно, 0=сильный разброс. "
            "Если q_consistency < порога, quality=0."
        ),
    )
    # При значении <= 0 gate отключается.
    min_features_count: int = Field(
        default=12,
        ge=0,
        description=(
            "Минимальное абсолютное число трекаемых фичей (tracked_count). "
            "Если tracked_count < порога, quality=0. "
            "Установить 0 для отключения этого gate."
        ),
    )


class QualityConfig(BaseModel):
    """Настройки качества (поле quality), публикуемого в FC."""

    enabled: bool = Field(
        default=False,
        description="Включить динамический расчёт quality по освещённости.",
    )
    static_value: int = Field(
        default=245,
        ge=0,
        le=255,
        description=(
            "Константный quality, если enabled=false (и для режима suspend)."
        ),
    )
    mavlink_force_static_value: bool = Field(
        default=True,
        description=(
            "Принудительно отправлять в MAVLink поле quality из static_value, "
            "даже если динамический/составной quality включён. "
            "Внутренний расчёт и CSV-логи quality при этом продолжаются."
        ),
    )

    ema_alpha: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Коэффициент EMA для сглаживания illum_quality.",
    )
    ema_initial: float = Field(
        default=245.0,
        description=(
            "Начальное значение EMA для illum_quality при старте процесса."
        ),
    )

    illumination: IlluminationQualityConfig = Field(
        default_factory=IlluminationQualityConfig
    )
    composite_enabled: bool = Field(
        default=True,
        description=(
            "Использовать составной quality_total "
            "(illum + track/inlier/consistency/coverage/temporal)."
        ),
    )
    composite_weights: CompositeQualityWeightsConfig = Field(
        default_factory=CompositeQualityWeightsConfig
    )
    composite_components: CompositeQualityComponentsConfig = Field(
        default_factory=CompositeQualityComponentsConfig
    )
    composite_coverage: CompositeQualityCoverageConfig = Field(
        default_factory=CompositeQualityCoverageConfig
    )
    composite_temporal: CompositeQualityTemporalConfig = Field(
        default_factory=CompositeQualityTemporalConfig
    )
    composite_consistency_observability: (
        CompositeQualityConsistencyObservabilityConfig
    ) = Field(default_factory=CompositeQualityConsistencyObservabilityConfig)
    composite_gates: CompositeQualityGatesConfig = Field(
        default_factory=CompositeQualityGatesConfig
    )


class LedBrightnessConfig(BaseModel):
    """Параметры отдельного канала яркости кадра для LED-контроллера."""

    enabled: bool = Field(
        default=True,
        description=(
            "Включить отдельный расчет brightness_norm (0..1) для AUTO LED."
        ),
    )
    roi_frac: float = Field(
        default=0.95,
        ge=0.1,
        le=1.0,
        description="Доля центра кадра для оценки яркости.",
    )
    subsample: int = Field(
        default=3,
        ge=1,
        le=16,
        description="Субдискретизация яркости (1=без пропуска, 2=каждый 2-й).",
    )
    y_min: int = Field(
        default=16,
        ge=0,
        le=255,
        description="Нижняя граница Y для нормализации brightness_norm.",
    )
    y_max: int = Field(
        default=235,
        ge=0,
        le=255,
        description="Верхняя граница Y для нормализации brightness_norm.",
    )
    bright_percentile: float = Field(
        default=70.0,
        ge=50.0,
        le=100.0,
        description=(
            "Яркий перцентиль Y в ROI (например 90=P90) для учета "
            "наиболее ярких и контрастных областей."
        ),
    )
    bright_weight: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description=(
            "Вес яркого перцентиля в смешанном brightness_norm. "
            "Выше значение => сильнее влияние ярких зон кадра."
        ),
    )
    median_weight: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
        description=(
            "Вес медианы ROI в смешанном brightness_norm. "
            "Служит стабилизатором против одиночных бликов."
        ),
    )
    ema_alpha: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="EMA alpha для сглаживания brightness_norm.",
    )


class LedControlConfig(BaseModel):
    """LED landing light control parameters."""

    enabled: bool = Field(
        default=True,
        description=(
            "Enable integrated LED control in flight controller process."
        ),
    )
    servo_number: int = Field(default=7, ge=1, le=32)

    off_pwm: int = Field(default=0, ge=0, le=20000)
    static_pwm: int = Field(default=14000, ge=0, le=20000)
    beacon_pwm: int = Field(default=18000, ge=0, le=20000)
    beacon_hz: float = Field(default=1.0, ge=0.1, le=20.0)

    auto_pwm_min: int = Field(default=1150, ge=0, le=20000)
    auto_pwm_max: int = Field(default=20000, ge=0, le=20000)
    force_off_above_hagl_m: float = Field(
        default=15.0,
        ge=0.0,
        le=1000.0,
        description=(
            "Force LED off (off_pwm) in AUTO mode when measured HAGL "
            "from rangefinder is above this threshold in meters. "
            "Set to 0 to disable."
        ),
    )
    auto_no_illum_pwm: int = Field(
        default=0,
        ge=0,
        le=20000,
        description=(
            "PWM applied in AUTO mode when brightness input is stale/missing "
            "(e.g. Illum_norm=n/a in eco suspend)."
        ),
    )
    auto_require_armed: bool = Field(
        default=True,
        description=(
            "Require vehicle armed state for AUTO mode output. "
            "If true and vehicle is disarmed, AUTO sends off_pwm."
        ),
    )
    hagl_timeout_ms: int = Field(
        default=1000,
        ge=50,
        description=(
            "Max age of HAGL data (ms) for force_off_above_hagl_m gate. "
            "If stale, behavior is controlled by hagl_stale_action."
        ),
    )
    hagl_stale_action: str = Field(
        default="force_off",
        description=(
            "Behavior when HAGL is stale for force_off gate: "
            "'ignore' or 'force_off'."
        ),
    )
    illum_target_norm: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Target normalized frame brightness for AUTO PI loop.",
    )
    pi_kp: float = Field(
        default=0.004,
        ge=0.0,
        le=5.0,
        description="Proportional gain of AUTO brightness PI regulator.",
    )
    pi_ki: float = Field(
        default=0.0015,
        ge=0.0,
        le=5.0,
        description="Integral gain of AUTO brightness PI regulator.",
    )
    pi_integral_limit: float = Field(
        default=0.05,
        ge=0.0,
        le=20.0,
        description="Absolute clamp limit for AUTO PI integral term.",
    )
    rc_mode_switch_enabled: bool = Field(
        default=True,
        description=(
            "Use FC RC_CHANNELS level on rc_mode_channel to select LED mode "
            "(1000=static, 1500=auto, 2000=beacon) instead of NAMED_VALUE_INT."
        ),
    )
    rc_mode_channel: int = Field(
        default=9,
        ge=1,
        le=18,
        description=(
            "1-based RC channel number used for LED mode switch in "
            "RC_CHANNELS message."
        ),
    )
    mode_name: str = Field(default="led_mode")
    mode_static: int = Field(default=0)
    mode_auto: int = Field(default=1)
    mode_beacon: int = Field(default=2)

    illum_timeout_ms: int = Field(default=1000, ge=50)
    keepalive_ms: int = Field(default=500, ge=50)
    mailbox_rate_hz: float = Field(
        default=25.0,
        ge=1.0,
        le=60.0,
        description=(
            "Rate for publishing led_control_input from optical flow loop."
        ),
    )

    brightness: LedBrightnessConfig = Field(
        default_factory=LedBrightnessConfig
    )
    q_illum_alpha: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="EMA alpha for q_illum smoothing in LED controller.",
    )
    shutdown_off_on_exit: bool = Field(
        default=True,
        description="Send off_pwm on process/service shutdown.",
    )
    log_keepalive: bool = Field(
        default=True,
        description="Log keepalive DO_SET_SERVO transmissions.",
    )
    log_pi_debug: bool = Field(
        default=False,
        description="Log intermediate PI controller values in AUTO mode.",
    )


class FeatureDetectionConfig(BaseModel):
    """Parameters for corner detection via goodFeaturesToTrack."""

    max_corners: int = Field(
        default=100, ge=10, description="Maximum number of corners"
    )
    quality_level: float = Field(
        default=0.05, ge=0.001, le=1.0, description="Quality level threshold"
    )
    min_distance: int = Field(
        default=15, ge=1, description="Minimum distance between corners"
    )
    block_size: int = Field(
        default=9, ge=3, description="Block size for corner detection"
    )


class LucasKanadeConfig(BaseModel):
    """Parameters for Lucas-Kanade optical flow calculation."""

    win_size: tuple[int, int] = Field(
        default=(21, 21), description="Window size for LK tracking"
    )
    max_level: int = Field(
        default=3, ge=0, description="Maximum pyramid level"
    )
    max_iterations: int = Field(
        default=30, ge=1, description="Maximum LK iterations"
    )
    epsilon: float = Field(
        default=0.01, ge=0.0001, description="Convergence criterion"
    )
    retry_enabled: bool = Field(
        default=False,
        description=(
            "Enable retry with reduced parameters "
            "when too few points tracked. "
            "Disabled by default as it often doubles latency without benefit."
        ),
    )
    retry_min_valid_points: int = Field(
        default=10,
        ge=1,
        description="Minimum valid points before considering retry",
    )
    retry_max_level: int = Field(
        default=2,
        ge=0,
        description="Reduced pyramid level for retry (cheaper computation)",
    )
    retry_max_iterations: int = Field(
        default=15,
        ge=1,
        description="Reduced max iterations for retry (cheaper computation)",
    )


class FeatureTrackingConfig(BaseModel):
    """Parameters for stable feature tracking."""

    min_features_threshold: int = Field(
        default=10, ge=1, description="Minimum features to continue tracking"
    )
    search_interval: int = Field(
        default=60, ge=1, description="Frames between feature re-search"
    )
    topup_enabled: bool = Field(
        default=True, description="Enable feature top-up detection"
    )
    topup_target_count: int = Field(
        default=100, ge=10, description="Target number of features after LK"
    )
    topup_min_count: int = Field(
        default=60, ge=10, description="Minimum features to trigger top-up"
    )
    topup_max_add: int = Field(
        default=40, ge=1, description="Maximum features to add per frame"
    )
    topup_min_distance_px: int = Field(
        default=12, ge=1, description="Min distance around existing features"
    )
    topup_budget_ms: float = Field(
        default=2.5,
        ge=0.5,
        description=(
            "Time budget for top-up operations per frame (ms). "
            "Limits how many features can be added based on recent timing."
        ),
    )
    topup_adaptive_limit: bool = Field(
        default=True,
        description=(
            "Enable adaptive limiting of top-up count based on time budget. "
            "When enabled, reduces topup_max_add dynamically if previous "
            "top-up exceeded budget."
        ),
    )
    topup_tiled_detection: bool = Field(
        default=False,
        description=(
            "Enable tile-based feature detection for top-up. "
            "Spreads detection cost across multiple frames for linear latency."
        ),
    )
    topup_tile_grid: Tuple[int, int] = Field(
        default=(4, 4),
        description=(
            "Grid size (rows, cols) for tiled detection. "
            "4x4 = 16 tiles, full coverage every 16 frames at 60 FPS."
        ),
    )
    topup_spread_enabled: bool = Field(
        default=True,
        description=(
            "Enable top-up trigger by spatial coverage degradation, "
            "not only by absolute feature count."
        ),
    )
    topup_min_coverage_ratio: float = Field(
        default=0.40,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum occupied grid-cell ratio for tracked features. "
            "If lower, top-up is triggered even when feature count is enough."
        ),
    )
    topup_coverage_grid: Tuple[int, int] = Field(
        default=(6, 8),
        description=(
            "Grid size (rows, cols) used to estimate feature spatial coverage "
            "for top-up-by-spread."
        ),
    )
    topup_coverage_max_add: int = Field(
        default=24,
        ge=1,
        description=(
            "Maximum extra points requested by coverage-based top-up "
            "per frame."
        ),
    )
    radius_prune_enabled: bool = Field(
        default=True,
        description=(
            "Enable pruning of dense feature clusters by pixel radius."
        ),
    )
    radius_prune_radius_px: int = Field(
        default=14,
        ge=1,
        description=(
            "If another feature is within this radius, one of dense points "
            "can be pruned."
        ),
    )
    radius_prune_max_per_frame: int = Field(
        default=12,
        ge=1,
        description=("Maximum number of dense features removed per frame."),
    )
    radius_prune_min_keep: int = Field(
        default=30,
        ge=1,
        description=(
            "Minimum number of tracked features to keep after radius pruning."
        ),
    )


class FallbackConfig(BaseModel):
    """Parameters for fallback (prediction) mode."""

    max_consecutive_failures: int = Field(
        default=5,
        ge=1,
        description="Max consecutive failures before giving up",
    )
    max_history_size: int = Field(
        default=10, ge=1, description="Max history entries for prediction"
    )
    recovery_frames: int = Field(
        default=3, ge=1, description="Frames for recovery after failure"
    )


class FlowModelRobustConfig(BaseModel):
    """Robust fitting settings for optical-flow model estimation."""

    enabled: bool = Field(
        default=True,
        description="Enable robust reweighting for flow model fit.",
    )
    method: str = Field(
        default="irls_huber",
        description="Robust fitting method: 'irls_huber' or 'none'.",
    )
    irls_iters: int = Field(
        default=2,
        ge=0,
        le=10,
        description="Number of IRLS iterations for robust fit.",
    )
    huber_delta: float = Field(
        default=1.2,
        ge=0.01,
        description="Huber threshold in pixels/frame for IRLS weights.",
    )
    trim_keep_ratio: float = Field(
        default=0.8,
        ge=0.1,
        le=1.0,
        description="Keep this fraction of lowest residual points.",
    )


class FlowModelCompareConfig(BaseModel):
    """Shadow/parallel model calculation and CSV logging options."""

    enabled: bool = Field(
        default=False,
        description=(
            "Enable parallel calculation of additional flow models for "
            "in-flight comparison."
        ),
    )
    compute_legacy: bool = Field(
        default=False,
        description=(
            "Compute legacy_mean model in parallel (if not active model)."
        ),
    )
    compute_similarity: bool = Field(
        default=False,
        description=(
            "Compute similarity model in parallel (if not active model)."
        ),
    )
    log_legacy_csv: bool = Field(
        default=False,
        description="Write legacy_mean comparison metrics to flow_vectors CSV.",
    )
    log_similarity_csv: bool = Field(
        default=False,
        description="Write similarity comparison metrics to flow_vectors CSV.",
    )


class FlowModelConstrainedFoeConfig(BaseModel):
    """Constrained-FOE two-step solver settings."""

    enabled: bool = Field(
        default=True,
        description=(
            "Enable constrained FOE solver to estimate tx/ty directly."
        ),
    )
    lambda_center: float = Field(
        default=0.03,
        ge=0.0,
        description="Regularization weight for ||foe-center||^2.",
    )
    lambda_prev: float = Field(
        default=0.12,
        ge=0.0,
        description="Regularization weight for ||foe-foe_prev||^2.",
    )
    lambda_s_temporal: float = Field(
        default=0.08,
        ge=0.0,
        description="Soft temporal prior weight for scale s.",
    )
    max_foe_step_px: float = Field(
        default=8.0,
        ge=0.0,
        description="Maximum FOE displacement per frame (pixels).",
    )
    gn_iters: int = Field(
        default=1,
        ge=0,
        le=3,
        description="Gauss-Newton refinement iterations after WLS init.",
    )


class FlowModelObservabilityConfig(BaseModel):
    """Observability gates for switching cruise/descent behaviour."""

    s_observable_min: float = Field(
        default=0.0012,
        ge=0.0,
        description=(
            "Minimum |s| to allow FOE release and GN refinement."
        ),
    )
    inlier_ratio_min: float = Field(
        default=0.45,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum inlier ratio required for descent/transition mode."
        ),
    )


class FlowModelSlopeConfig(BaseModel):
    """Lightweight slope correction settings."""

    enabled: bool = Field(
        default=True,
        description=(
            "Enable lightweight slope correction in similarity model."
        ),
    )
    include_omega: bool = Field(
        default=True,
        description=(
            "Estimate in-plane rotation omega when inliers are sufficient."
        ),
    )
    min_inliers_for_omega: int = Field(
        default=24,
        ge=4,
        description="Minimum inlier count for omega estimation.",
    )


class FlowModelConfig(BaseModel):
    """Aggregation model for sparse flow vectors."""

    enabled: bool = Field(
        default=False,
        description=(
            "Enable model-based aggregation. When false, legacy_mean is used."
        ),
    )
    type: str = Field(
        default="legacy_mean",
        description=(
            "Flow aggregation model: 'legacy_mean' or 'similarity'."
        ),
    )
    center_mode: str = Field(
        default="image_center",
        description=(
            "Center used for derived diagnostics: "
            "'image_center' or 'principal_point'."
        ),
    )
    robust: FlowModelRobustConfig = Field(
        default_factory=FlowModelRobustConfig
    )
    constrained_foe: FlowModelConstrainedFoeConfig = Field(
        default_factory=FlowModelConstrainedFoeConfig
    )
    observability: FlowModelObservabilityConfig = Field(
        default_factory=FlowModelObservabilityConfig
    )
    slope: FlowModelSlopeConfig = Field(
        default_factory=FlowModelSlopeConfig
    )
    compare: FlowModelCompareConfig = Field(
        default_factory=FlowModelCompareConfig
    )
    min_points: int = Field(
        default=8,
        ge=3,
        description="Minimum number of points required for model fitting.",
    )
    s_min_for_foe: float = Field(
        default=1e-3,
        ge=0.0,
        description=(
            "Minimum |s| for valid derived FOE from similarity parameters."
        ),
    )


class OpticalFlowAlgorithmConfig(BaseModel):
    """Complete algorithm configuration for OpticalFlow kernel."""

    gaussian_blur_kernel: tuple[int, int] = Field(
        default=(3, 3), description="Gaussian blur kernel size"
    )
    amplification_factor: float = Field(
        default=1.0, ge=0.0, description="Flow amplification factor"
    )
    outlier_threshold: float = Field(
        default=2.5, ge=0.0, description="MAD threshold for outlier filtering"
    )
    rev_flow_enabled: bool = Field(
        default=True, description="Enable reverse flow validation"
    )
    rev_flow_dist_threshold: float = Field(
        default=0.5,
        ge=0.0,
        description="Distance threshold for reverse flow check",
    )

    feature_detection: FeatureDetectionConfig = Field(
        default_factory=FeatureDetectionConfig
    )
    lk: LucasKanadeConfig = Field(default_factory=LucasKanadeConfig)
    tracking: FeatureTrackingConfig = Field(
        default_factory=FeatureTrackingConfig
    )
    fallback: FallbackConfig = Field(default_factory=FallbackConfig)
    flow_model: FlowModelConfig = Field(default_factory=FlowModelConfig)


class FlowOutputStabilizationConfig(BaseModel):
    """Стабилизация выходных векторов оптического потока."""

    enabled: bool = Field(
        default=True,
        description=(
            "Включить стабилизацию расчёта скорости (dt) и EMA-сглаживание "
            "выходных roll/pitch векторов."
        ),
    )
    use_fixed_dt: bool = Field(
        default=False,
        description=(
            "Использовать фиксированный dt вместо измеренного по "
            "времени кадра. Полезно в симуляторе для устранения джиттера 1/dt."
        ),
    )
    fixed_dt_s: float = Field(
        default=1.0 / 60.0,
        ge=1e-4,
        description=(
            "Фиксированный dt в секундах (если use_fixed_dt=true). "
            "Например для 60 FPS: 1/60."
        ),
    )
    dt_ema_alpha: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description=(
            "Коэффициент EMA для dt (используется, когда use_fixed_dt=false)."
        ),
    )
    dt_min_s: float = Field(
        default=1.0 / 200.0,
        ge=1e-4,
        description=(
            "Нижний предел dt после стабилизации. Ограничивает всплески 1/dt."
        ),
    )
    dt_max_s: float = Field(
        default=1.0 / 15.0,
        ge=1e-4,
        description=(
            "Верхний предел dt после стабилизации. Ограничивает провалы 1/dt."
        ),
    )
    flow_ema_alpha: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description=(
            "Коэффициент EMA для финальных roll/pitch векторов "
            "перед отправкой."
        ),
    )


class OpticalFlowKernelConfig(BaseModel):
    """Optical flow kernel configuration."""

    video_output_enable: bool = False
    debugger_enable: bool = False
    eco_mode: bool = Field(
        default=True,
        description=(
            "Eco mode enabled by default: suspend command stops algorithm "
            "(sends zeros). When eco_mode=False: algorithm continues working "
            "even when suspended."
        ),
    )

    video_input: VideoInputConfig = Field(default_factory=VideoInputConfig)
    video_output: VideoStreamConfig = Field(default_factory=VideoStreamConfig)
    video_recording: VideoRecordingConfig = Field(
        default_factory=VideoRecordingConfig
    )
    quality: QualityConfig = Field(default_factory=QualityConfig)
    led_control: LedControlConfig = Field(default_factory=LedControlConfig)
    algorithm: OpticalFlowAlgorithmConfig = Field(
        default_factory=OpticalFlowAlgorithmConfig
    )
    flow_stabilization: FlowOutputStabilizationConfig = Field(
        default_factory=FlowOutputStabilizationConfig
    )


class MavLinkFCConfig(BaseModel):
    """MavLink configuration."""

    name: str = "zhuk"
    url: str = "udpin:0.0.0.0:14551"

    # Параметры переподключения
    reconnect_enabled: bool = Field(
        default=True,
        description=(
            "Включить автоматическое переподключение при потере соединения."
        ),
    )
    reconnect_timeout_s: float = Field(
        default=3.0,
        ge=1.0,
        description=(
            "Время в секундах без heartbeat, после которого происходит "
            "переподключение."
        ),
    )
    reconnect_delay_s: float = Field(
        default=2.0,
        ge=0.5,
        description="Задержка между попытками переподключения.",
    )


class MavLinkOFConfig(BaseModel):
    """
    Настройки MAVLink OF (внешний UART-датчик optical flow / rangefinder).
    """

    enabled: bool = Field(
        default=True,
        description=(
            "Включить процесс of-upixel-process (чтение OPTICAL_FLOW / "
            "DISTANCE_SENSOR по UART). При false процесс не стартует."
        ),
    )
    name: str = "of"
    # temporary disable and set random path to serial
    device: Tuple[str, int] = ("/dev/ttyS9", 115200)


class RangefinderSelectorConfig(BaseModel):
    """Алгоритм выбора дальномера."""

    prefer_sensor_ids: list[int] = Field(default_factory=lambda: [10, 0])
    max_age_ms: int = 500
    min_quality: int = 0


class MavLidarGpioConfig(BaseModel):
    """Настройки GPIO для управления MAVLink лидаром."""

    enabled: bool = True
    gpio_chip: str = "/dev/gpiochip4"
    gpio_line: int = 11
    active_high: bool = True  # True = HIGH включает лидар


class Lidar2000Config(BaseModel):
    """Настройки UART лидарного дальномера Lidar2000."""

    enabled: bool = True
    device: str = "/dev/ttyS7"
    baudrate: int = 115200
    timeout: float = 0.5
    validate_checksum: bool = True

    sensor_id: int = 10
    sensor_type: int = 0  # MAV_DISTANCE_SENSOR_UNKNOWN
    min_distance_cm: int = 20
    max_distance_cm: int = 200000
    orientation: int = 25  # MAV_SENSOR_ROTATION_PITCH_270 (смотрит вниз)
    covariance: int = 0
    signal_quality: int = 255
    publish_rate_hz: float = 20.0


class RangefinderSwitchConfig(BaseModel):
    """Настройки автоматического переключения между лидарами."""

    enabled: bool = False
    switch_to_uart_threshold_cm: int = 500  # > 5м -> UART лидар
    switch_to_mav_threshold_cm: int = 500  # < 5м -> MAVLink лидар
    hysteresis_cm: int = (
        50  # Гистерезис для предотвращения частых переключений
    )
    mav_timeout_ms: int = (
        1000  # Если MAV лидар не шлёт данные дольше - используем UART
    )


class RangefinderFusionConfig(BaseModel):
    """
    Настройки слияния (fusion) двух дальномеров по высоте.

    Идея:
    - ниже blend_start_cm используем short-range (обычно OF/MAV);
    - в диапазоне [blend_start_cm; blend_end_cm] плавно переходим на long-range
      (Lidar2000);
    - выше short_range_off_cm short-range полностью игнорируется.
    """

    enabled: bool = True
    blend_start_cm: int = 500
    blend_end_cm: int = 750
    short_range_off_cm: int = 850

    # Таймауты "свежести" по источникам. Если =0, берём selector.max_age_ms.
    # Важно: long-range обычно низкочастотный, поэтому по умолчанию даём ему
    # больший TTL.
    short_max_age_ms: int = 0
    long_max_age_ms: int = 5000

    # В зоне смешивания, если один из источников протух — не смешиваем, берём
    # доступный.
    require_both_for_blend: bool = True

    # Минимальная дистанция для long-range (см), ниже которой показания
    # игнорируются как недостоверные (шум, отражения).
    long_min_valid_cm: int = 300

    # Отладочный вывод одной строкой фиксированной длины (обновляется через
    # '\r')
    debug_line_enabled: bool = False
    debug_line_period_ms: int = 200
    debug_line_width: int = 160


class RangefinderConfig(BaseModel):
    """Общий конфиг дальномеров."""

    selector: RangefinderSelectorConfig = Field(
        default_factory=RangefinderSelectorConfig
    )
    lidar2000: Lidar2000Config = Field(default_factory=Lidar2000Config)
    mav_gpio: MavLidarGpioConfig = Field(default_factory=MavLidarGpioConfig)
    switcher: RangefinderSwitchConfig = Field(
        default_factory=RangefinderSwitchConfig
    )
    fusion: RangefinderFusionConfig = Field(
        default_factory=RangefinderFusionConfig
    )


class CsvLogsConfig(BaseModel):
    """Унифицированные настройки CSV-логов для optical flow."""

    enabled: bool = Field(
        default=False,
        description=(
            "Включить запись CSV-логов (latency + flow vectors) в директорию "
            "с таймстемпом."
        ),
    )
    root_dir: str = Field(
        default="/opt",
        description=(
            "Корневая директория логов. Будет создана подпапка сервиса и "
            "подпапка с таймстемпом."
        ),
    )
    app_subdir: str = Field(
        default="gdc-optical-sensors",
        description=(
            "Путь внутри root_dir для CSV-логов сервиса optical flow."
        ),
    )
    timestamp_format: str = Field(
        default="%Y%m%d_%H%M%S",
        description="Формат timestamp подпапки CSV-логов (strftime).",
    )
    max_storage_size_mb: int = Field(
        default=1024,
        ge=1,
        description=(
            "Максимальный суммарный размер директории CSV-сессий (МБ). "
            "При превышении выполняется удаление старых сессий."
        ),
    )
    cleanup_check_period_s: int = Field(
        default=10,
        ge=1,
        description=(
            "Период (сек) между проверками лимита размера CSV-сессий "
            "для онлайн-очистки."
        ),
    )
    performance_metrics_enabled: bool = Field(
        default=False,
        description=(
            "Включить CSV-логи метрик производительности "
            "(frame latency + kernel latency)."
        ),
    )
    flow_vectors_enabled: bool = Field(
        default=False,
        description="Включить CSV-лог векторов оптического потока.",
    )
    quality_breakdown_enabled: bool | None = Field(
        default=False,
        description=(
            "Включить CSV-лог breakdown качества. "
            "Если null, используется performance_metrics_enabled."
        ),
    )
    rangefinder_debug_enabled: bool | None = Field(
        default=False,
        description=(
            "Включить CSV-лог debug дальномера. "
            "Если null, используется performance_metrics_enabled."
        ),
    )
    led_control_enabled: bool | None = Field(
        default=False,
        description=(
            "Включить CSV-лог управления LED-подсветкой "
            "(режим/причина/PWM/Illum_norm/PI debug)."
        ),
    )
    combined_enabled: bool = Field(
        default=False,
        description=(
            "Включить объединенный CSV-лог: все включенные CSV-источники "
            "пишутся в один файл с единым timestamp_ns."
        ),
    )
    chunk_with_video_enabled: bool = Field(
        default=False,
        description=(
            "Писать CSV-логи в chunk-папки, синхронные ротации видео. "
            "Для каждого видео-чанка создается отдельная папка с логами."
        ),
    )
    frame_latency_filename: str = Field(
        default="frame_latency.csv",
        description="Имя CSV-файла latency этапа кадр->FC.",
    )
    kernel_latency_filename: str = Field(
        default="kernel_latency.csv",
        description="Имя CSV-файла latency этапов ядра optical flow.",
    )
    flow_vectors_filename: str = Field(
        default="flow_vectors.csv",
        description="Имя CSV-файла c векторами оптического потока.",
    )
    quality_breakdown_filename: str = Field(
        default="quality_breakdown.csv",
        description="Имя CSV-файла с декомпозицией quality по компонентам.",
    )
    rangefinder_debug_filename: str = Field(
        default="rangefinder_debug.csv",
        description="Имя CSV-файла с телеметрией дальномера (debug).",
    )
    led_control_filename: str = Field(
        default="led_control.csv",
        description="Имя CSV-файла с логом управления LED-подсветкой.",
    )
    combined_filename: str = Field(
        default="combined_logs.csv",
        description="Имя объединенного CSV-файла всех включенных источников.",
    )
    # DEPRECATED: используйте root_dir.
    root_directory: Optional[str] = Field(
        default=None,
        description="Legacy fallback для совместимости со старыми конфигами.",
    )
    # DEPRECATED: используйте app_subdir.
    service_subdirectory: Optional[str] = Field(
        default=None,
        description="Legacy fallback для совместимости со старыми конфигами.",
    )


class SimulationMapConfig(BaseModel):
    """Настройки карты/текстуры для 3D-симуляции."""

    texture_path: str = Field(
        default="",
        description=(
            "Путь к текстуре карты (PNG/JPG). "
            "Если пусто, используется процедурная шахматная текстура."
        ),
    )
    size_m: float = Field(
        default=100.0,
        ge=1.0,
        description=(
            "Размер карты в метрах " "(квадратная плоскость size_m x size_m)."
        ),
    )
    tile_repeat: int = Field(
        default=10,
        ge=1,
        description=(
            "Количество повторений текстуры по каждой оси. "
            "Увеличивает детализацию для оптического потока."
        ),
    )
    grid_enabled: bool = Field(
        default=True,
        description="Включить отрисовку метровой сетки с координатами.",
    )
    meters_per_grid_line: Optional[float] = Field(
        default=None,
        description=(
            "Шаг сетки в метрах. Если None, вычисляется автоматически "
            "как size_m / (tile_repeat * 4)."
        ),
    )
    grid_pattern_strength: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description=(
            "Интенсивность шахматного паттерна (0=без паттерна, 1=максимум)."
        ),
    )
    noise_enabled: bool = Field(
        default=True,
        description=(
            "Включить процедурный шум текстуры для добавления "
            "деталей поверхности."
        ),
    )
    grid_coordinates_enabled: bool = Field(
        default=True,
        description=(
            "Включить отрисовку координат в центре каждого "
            "квадрата сетки (формат: x; y)."
        ),
    )


class SimulationCameraConfig(BaseModel):
    """Настройки виртуальной камеры для симуляции."""

    fov_deg: float = Field(
        default=60.0,
        ge=10.0,
        le=180.0,
        description="Угол обзора камеры (FOV) в градусах.",
    )
    width: int = Field(
        default=640,
        ge=64,
        description="Ширина рендера в пикселях.",
    )
    height: int = Field(
        default=480,
        ge=64,
        description="Высота рендера в пикселях.",
    )
    fps: int = Field(
        default=60,
        ge=1,
        le=240,
        description="Целевой FPS рендера камеры.",
    )
    near_clip: float = Field(
        default=0.1,
        ge=0.01,
        description="Ближняя плоскость отсечения (м).",
    )
    far_clip: float = Field(
        default=1000.0,
        ge=1.0,
        description="Дальняя плоскость отсечения (м).",
    )
    rotation_deg: int = Field(
        default=0,
        description=(
            "Поворот выходного кадра в градусах. "
            "Рекомендуемые значения: 0, 90, 180, 270 (или эквивалентные "
            "отрицательные, например -90)."
        ),
    )


class SimulationSensorNoiseConfig(BaseModel):
    """Настройки шума для симулируемых датчиков."""

    rangefinder_noise_cm: float = Field(
        default=2.0,
        ge=0.0,
        description="Стандартное отклонение шума дальномера (см).",
    )
    rangefinder_delay_ms: float = Field(
        default=10.0,
        ge=0.0,
        description="Задержка дальномера (мс).",
    )
    imu_accel_noise: float = Field(
        default=0.01,
        ge=0.0,
        description="Шум акселерометра (м/с^2).",
    )
    imu_gyro_noise: float = Field(
        default=0.001,
        ge=0.0,
        description="Шум гироскопа (рад/с).",
    )
    imu_delay_ms: float = Field(
        default=5.0,
        ge=0.0,
        description="Задержка IMU (мс).",
    )


class SimulationPhysicsConfig(BaseModel):
    """Настройки физики симуляции."""

    gravity: float = Field(
        default=9.81,
        ge=0.0,
        description="Ускорение свободного падения (м/с^2).",
    )
    physics_hz: int = Field(
        default=240,
        ge=60,
        description="Частота шага физического движка (Гц).",
    )
    max_velocity_ms: float = Field(
        default=20.0,
        ge=1.0,
        description="Максимальная скорость камеры/дрона (м/с).",
    )
    max_acceleration_ms2: float = Field(
        default=10.0,
        ge=1.0,
        description="Максимальное ускорение (м/с^2).",
    )


class SimulationSITLConfig(BaseModel):
    """Настройки интеграции с ArduPilot SITL."""

    enabled: bool = Field(
        default=True,
        description=(
            "Запускать ArduPilot SITL автоматически при старте симуляции."
        ),
    )
    ardupilot_path: str = Field(
        default="",
        description=(
            "Путь к директории ardupilot "
            "(содержит Tools/autotest/sim_vehicle.py). "
            "Если пусто, используется переменная ARDUPILOT_HOME "
            "или ищется в PATH."
        ),
    )
    vehicle: str = Field(
        default="copter",
        description="Тип транспорта: copter, plane, rover и т.д.",
    )
    frame: str = Field(
        default="quad",
        description="Тип рамы (quad, hexa, octa и т.д.).",
    )
    speedup: int = Field(
        default=1,
        ge=1,
        le=10,
        description="Ускорение симуляции SITL (1 = реальное время).",
    )
    instance: int = Field(
        default=0,
        ge=0,
        description=(
            "Номер экземпляра SITL " "(для нескольких одновременных запусков)."
        ),
    )
    mavlink_port_in: int = Field(
        default=14551,
        ge=1024,
        le=65535,
        description="UDP-порт для входящих сообщений от SITL к OF-сервису.",
    )
    mavlink_port_out: int = Field(
        default=14550,
        ge=1024,
        le=65535,
        description="UDP-порт для исходящих сообщений к SITL.",
    )
    extra_args: str = Field(
        default="",
        description=(
            "Дополнительные аргументы командной строки для sim_vehicle.py."
        ),
    )
    mission_file: str = Field(
        default="",
        description=(
            "Путь к файлу миссии для загрузки по MAVLink при старте SITL "
            "Относительно корня проекта, "
            "например GDCOpticalSensors/utils/mission/mission_loiter.plan. "
            "Пусто — не загружать."
        ),
    )


class SimulationInitialStateConfig(BaseModel):
    """Начальное состояние дрона в симуляции."""

    position_x_m: float = Field(
        default=0.0,
        description="Начальная X-позиция (м).",
    )
    position_y_m: float = Field(
        default=0.0,
        description="Начальная Y-позиция (м).",
    )
    altitude_m: float = Field(
        default=5.0,
        ge=0.1,
        description="Начальная высота над плоскостью (м).",
    )
    yaw_deg: float = Field(
        default=0.0,
        description="Начальный курс (градусы, 0=север).",
    )


class SimulationConfig(BaseModel):
    """
    Настройки 3D-симуляции для тестирования оптического потока без реального
    оборудования.

    Если enabled=True, вместо реальной камеры/датчиков используется
    виртуальный рендер и синтетические данные сенсоров.
    """

    enabled: bool = Field(
        default=False,
        description=(
            "Включить режим симуляции. При enabled=True вместо "
            "реальной камеры "
            "используется виртуальный рендер, а реальные датчики отключаются."
        ),
    )
    engine: str = Field(
        default="pybullet",
        description=(
            "Движок симуляции: 'pybullet' (лёгкий, кросс-платформенный) или "
            "'opencv' (только рендер без физики, для простых тестов)."
        ),
    )
    map: SimulationMapConfig = Field(default_factory=SimulationMapConfig)
    camera: SimulationCameraConfig = Field(
        default_factory=SimulationCameraConfig
    )
    sensors: SimulationSensorNoiseConfig = Field(
        default_factory=SimulationSensorNoiseConfig
    )
    physics: SimulationPhysicsConfig = Field(
        default_factory=SimulationPhysicsConfig
    )
    sitl: SimulationSITLConfig = Field(default_factory=SimulationSITLConfig)
    initial_state: SimulationInitialStateConfig = Field(
        default_factory=SimulationInitialStateConfig
    )


class Config(BaseModel):
    """Optical flow configuration."""

    kernel: OpticalFlowKernelConfig = Field(
        default_factory=OpticalFlowKernelConfig,
    )
    fc: MavLinkFCConfig = Field(default_factory=MavLinkFCConfig)
    of: MavLinkOFConfig = Field(default_factory=MavLinkOFConfig)
    rangefinder: RangefinderConfig = Field(default_factory=RangefinderConfig)
    csv_logs: CsvLogsConfig = Field(default_factory=CsvLogsConfig)
    simulation: SimulationConfig = Field(default_factory=SimulationConfig)

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_kernel_fc(cls, data):
        """
        Backward-compatible normalization for misplaced fc config.

        Some old/manual configs put `fc` inside `kernel`. We normalize this
        by copying `kernel.fc` to root `fc` when root `fc` is absent.
        """
        if not isinstance(data, dict):
            return data

        root_fc = data.get("fc")
        kernel = data.get("kernel")
        kernel_fc = kernel.get("fc") if isinstance(kernel, dict) else None
        if root_fc is None and isinstance(kernel_fc, dict):
            data["fc"] = kernel_fc
        return data


class OpticalFlowConfigManager(AsyncConfigManager):
    """Optical flow configuration manager (async)."""

    @classmethod
    def get_config_type(cls) -> Type[BaseModel]:
        """Get config type."""
        return Config


class OpticalFlowSyncConfigManager(SyncConfigManager):
    """Optical flow configuration manager (sync)."""

    @classmethod
    def get_config_type(cls) -> Type[BaseModel]:
        """Get config type."""
        return Config
