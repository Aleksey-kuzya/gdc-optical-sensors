"""
This module contains the code for the OpticalFlowLauncher class.
"""

import multiprocessing as mp
import os
import sys
import time

import cv2
import numpy as np

from GDCOpticalSensors.config.optical_flow import OpticalFlowSyncConfigManager
from GDCOpticalSensors.core.base.mail import MailBox, MailServiceThread
from GDCOpticalSensors.core.base.message import Message
from GDCOpticalSensors.core.base.process import Process
from GDCOpticalSensors.core.logger import get_logger
from GDCOpticalSensors.kernel.latency_csv import (
    write_kernel_latency_row,
    write_quality_debug_row,
)
from GDCOpticalSensors.kernel.optical_flow import OpticalFlow
from GDCOpticalSensors.kernel.quality import (
    apply_quality_hard_gates,
    compute_coverage_ratio,
    compute_illum_quality,
    compute_temporal_quality,
    weighted_geometric_mean,
)
from GDCOpticalSensors.platforms.lidar.lidar2000 import lidar2000_loop
from GDCOpticalSensors.platforms.mav.flight_controller import (
    MavLinkFlightController,
)
from GDCOpticalSensors.platforms.mav.optical_flow import MavLinkOpticalFlow
from GDCOpticalSensors.platforms.types.data import (
    CommandType,
    OpticalFlowData,
    OpticalFlowMetricsData,
    OpticalFlowStreamData,
)
from GDCOpticalSensors.platforms.video.gst import (
    CvGstVideoInputV4l2 as RealVideoInput,
)
from GDCOpticalSensors.platforms.video.sim import (
    CameraState,
    create_sim_video_input_from_config,
    SimVideoInput,
)
from GDCOpticalSensors.utils.csv_logs import (
    prepare_csv_logs_session,
    resolve_csv_log_path,
)
from GDCOpticalSensors.utils.debugger import (
    Sib5xStatsMiner,
    Sib5xVideoRecorder,
    Sib5xVideoStream,
)
from GDCOpticalSensors.utils.session_manager import SessionDirectoryManager


def _write_flow_vectors_debug(
    path: str,
    timestamp_ns: int,
    flow_points: np.ndarray,
    flow_vectors_x: np.ndarray,
    flow_vectors_y: np.ndarray,
    divergence: float,
    roll_vector: float,
    pitch_vector: float,
    dt_s: float,
    active_model_metrics: dict | None = None,
    compare_model_metrics: dict | None = None,
    log_legacy_csv: bool = False,
    log_similarity_csv: bool = False,
):
    """Write flow metrics to CSV file for debugging."""
    try:
        import csv

        n_pts = 0
        if flow_vectors_x is not None and len(flow_vectors_x) > 0:
            n_pts = len(flow_vectors_x)

        need_header = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if need_header:
                writer.writerow(
                    [
                        "ts_ns",
                        "dt_s",
                        "div",
                        "roll",
                        "pitch",
                        "n_pts",
                        "active_model",
                        "active_flow_x",
                        "active_flow_y",
                        "active_mode",
                        "legacy_flow_x",
                        "legacy_flow_y",
                        "legacy_inlier_ratio",
                        "similarity_ax",
                        "similarity_ay",
                        "similarity_tx",
                        "similarity_ty",
                        "similarity_s",
                        "similarity_omega",
                        "similarity_foe_x",
                        "similarity_foe_y",
                        "similarity_mode",
                        "similarity_inlier_ratio",
                        "similarity_rmse",
                    ]
                )
            active_model_metrics = active_model_metrics or {}
            compare_model_metrics = compare_model_metrics or {}
            legacy = compare_model_metrics.get("legacy_mean")
            similarity = compare_model_metrics.get("similarity")
            if not log_legacy_csv:
                legacy = None
            if not log_similarity_csv:
                similarity = None
            writer.writerow(
                [
                    timestamp_ns,
                    f"{dt_s: .6f}",
                    f"{divergence: .6f}",
                    f"{roll_vector: .6f}",
                    f"{pitch_vector: .6f}",
                    n_pts,
                    str(active_model_metrics.get("model_type", "legacy_mean")),
                    f"{float(active_model_metrics.get('t_x', active_model_metrics.get('a_x', 0.0))): .6f}",
                    f"{float(active_model_metrics.get('t_y', active_model_metrics.get('a_y', 0.0))): .6f}",
                    str(active_model_metrics.get("mode", "")),
                    (
                        f"{float(legacy.get('t_x', legacy.get('a_x', 0.0))): .6f}"
                        if legacy is not None
                        else ""
                    ),
                    (
                        f"{float(legacy.get('t_y', legacy.get('a_y', 0.0))): .6f}"
                        if legacy is not None
                        else ""
                    ),
                    (
                        f"{float(legacy.get('fit_inlier_ratio', 0.0)): .6f}"
                        if legacy is not None
                        else ""
                    ),
                    (
                        f"{float(similarity.get('a_x', 0.0)): .6f}"
                        if similarity is not None
                        else ""
                    ),
                    (
                        f"{float(similarity.get('a_y', 0.0)): .6f}"
                        if similarity is not None
                        else ""
                    ),
                    (
                        f"{float(similarity.get('t_x', similarity.get('a_x', 0.0))): .6f}"
                        if similarity is not None
                        else ""
                    ),
                    (
                        f"{float(similarity.get('t_y', similarity.get('a_y', 0.0))): .6f}"
                        if similarity is not None
                        else ""
                    ),
                    (
                        f"{float(similarity.get('s', 0.0)): .6f}"
                        if similarity is not None
                        else ""
                    ),
                    (
                        f"{float(similarity.get('omega', 0.0)): .6f}"
                        if similarity is not None
                        else ""
                    ),
                    (
                        f"{float(similarity.get('foe_x', 0.0)): .6f}"
                        if similarity is not None
                        and similarity.get("foe_x") is not None
                        else ""
                    ),
                    (
                        f"{float(similarity.get('foe_y', 0.0)): .6f}"
                        if similarity is not None
                        and similarity.get("foe_y") is not None
                        else ""
                    ),
                    (
                        str(similarity.get("mode", ""))
                        if similarity is not None
                        else ""
                    ),
                    (
                        f"{float(similarity.get('fit_inlier_ratio', 0.0)): .6f}"
                        if similarity is not None
                        else ""
                    ),
                    (
                        f"{float(similarity.get('fit_rmse', 0.0)): .6f}"
                        if similarity is not None
                        else ""
                    ),
                ]
            )
    except Exception:
        pass  # Silent fail for debug logging


def optical_flow_loop(
    start_event: mp.Event,
    stop_event: mp.Event,
    mailbox: MailBox,
):
    """Optical flow loop.
    Args:
        start_event: Start event
        stop_event: Stop event
        mailbox: Mailbox
    """
    logger = get_logger("OpticalFlowLoop")
    config_full = OpticalFlowSyncConfigManager.load()
    config = config_full.kernel

    try:
        kernel_csv_path = resolve_csv_log_path(
            config_full,
            "kernel_latency",
        )
        flow_debug_path = resolve_csv_log_path(
            config_full,
            "flow_vectors",
        )
        quality_debug_path = resolve_csv_log_path(
            config_full,
            "quality_breakdown",
        )
        if kernel_csv_path is not None or flow_debug_path is not None:
            logger.info(
                "CSV logs enabled: kernel_latency=%s, flow_vectors=%s, "
                "quality=%s",
                kernel_csv_path or "disabled",
                flow_debug_path or "disabled",
                quality_debug_path or "disabled",
            )
    except Exception as e:
        logger.warning("CSV logging disabled due to setup error: %s", e)
        kernel_csv_path = None
        flow_debug_path = None
        quality_debug_path = None

    # Open video input (real or simulated)
    sim_enabled = getattr(config_full.simulation, "enabled", False)
    if sim_enabled:
        logger.info("Simulation mode ENABLED - using virtual camera")
        video_input = create_sim_video_input_from_config(config_full)
        width = config_full.simulation.camera.width
        height = config_full.simulation.camera.height
        fps = config_full.simulation.camera.fps
    else:
        video_input = RealVideoInput(**dict(config.video_input))
        width = config.video_input.width
        height = config.video_input.height
        fps = config.video_input.dst_fps
    video_input.open()
    qcfg = config.quality
    mavlink_force_static_quality = bool(
        getattr(qcfg, "mavlink_force_static_value", False)
    )
    mavlink_static_quality = int(getattr(qcfg, "static_value", 245))

    # When video stream/recording is disabled in simulation mode, we can
    # render grayscale directly and skip the BGR->NV12->Gray roundtrip.
    need_nv12_for_stream = config.video_output_enable and (
        getattr(config.video_output, "enabled", True)
        or config.video_recording.enabled
    )
    use_grayscale_shortcut = (
        sim_enabled
        and isinstance(video_input, SimVideoInput)
        and not need_nv12_for_stream
    )
    if use_grayscale_shortcut:
        logger.info("Grayscale shortcut enabled (no NV12 roundtrip)")

    # Open optical flow with algorithm config
    of = OpticalFlow(config.algorithm)

    start_event.set()

    logger.info("Optical Flow Loop started")

    it = 0
    debug_period_s = 1
    start_time = time.perf_counter()
    loop_started_time_s = start_time
    suspended = True
    eco_mode = config.eco_mode
    last_frame_received_time_s: float | None = None
    last_frame_gap_ms: float = 0.0
    max_frame_gap_ms: float = 0.0

    # quality: либо динамика по освещённости, либо константа из конфига
    static_quality: int = int(qcfg.static_value)

    # EMA для сглаживания illum_quality (избегаем дёрганья от AEC/мерцания)
    illum_q_ema: float = float(qcfg.ema_initial)
    illum_ema_alpha: float = float(qcfg.ema_alpha)
    illum_cfg = qcfg.illumination
    comp_cfg = qcfg.composite_components
    prev_roll_vector: float | None = None
    prev_pitch_vector: float | None = None
    last_quality_breakdown = {
        "quality": static_quality,
        "mav_sent_quality": (
            mavlink_static_quality
            if mavlink_force_static_quality
            else static_quality
        ),
        "q_total": float(static_quality) / 255.0,
        "q_total_raw": float(static_quality) / 255.0,
        "q_illum": float(static_quality) / 255.0,
        "q_track": 0.0,
        "q_inlier": 0.0,
        "q_consistency": 0.0,
        "q_coverage": 0.0,
        "q_temporal": 1.0,
        "mode": "init",
    }

    def _log_periodic_status(
        now_s: float,
        roll_vector: float,
        pitch_vector: float,
        divergence: float,
        is_suspended: bool,
    ):
        nonlocal it, start_time, max_frame_gap_ms
        end_time = time.perf_counter()
        if end_time - start_time > debug_period_s:
            logger.info(
                "FPS: {0:4.1f}; "
                "Roll: {1:+5.3f}; "
                "Pitch: {2:+5.3f}; "
                "Div: {3:+.4f}; "
                "Frame gap last/max: {4:5.1f}/{5:5.1f} ms; "
                "Uptime: {6:6.1f} s; "
                "Suspended: {7}; "
                "Q={8:3d} qT={9:0.3f} qI={10:0.3f} "
                "qTr={11:0.3f} qIn={12:0.3f} qCs={13:0.3f} "
                "qCv={14:0.3f} qTp={15:0.3f} mode={16}".format(
                    it / (end_time - start_time),
                    roll_vector,
                    pitch_vector,
                    divergence,
                    last_frame_gap_ms,
                    max_frame_gap_ms,
                    now_s - loop_started_time_s,
                    is_suspended,
                    int(last_quality_breakdown["quality"]),
                    float(last_quality_breakdown["q_total"]),
                    float(last_quality_breakdown["q_illum"]),
                    float(last_quality_breakdown["q_track"]),
                    float(last_quality_breakdown["q_inlier"]),
                    float(last_quality_breakdown["q_consistency"]),
                    float(last_quality_breakdown["q_coverage"]),
                    float(last_quality_breakdown["q_temporal"]),
                    str(last_quality_breakdown["mode"]),
                ),
            )
            start_time = end_time
            it = 0
            max_frame_gap_ms = 0.0

    try:
        while not stop_event.is_set():
            latest_command = None
            latest_sim_state = None
            while True:
                msg = mailbox.get_input()
                if msg is None:
                    break
                msg_type = msg.get_type()
                if msg_type == "command":
                    latest_command = msg.get_data()
                elif msg_type == "sim_state":
                    latest_sim_state = msg.get_data()

            if latest_command == CommandType.SUSPEND and not suspended:
                logger.info("Optical flow suspended")
                suspended = True
                of.reset_state()
            elif latest_command == CommandType.RESUME and suspended:
                logger.info("Optical flow resumed")
                suspended = False

            if (
                sim_enabled
                and latest_sim_state is not None
                and isinstance(video_input, SimVideoInput)
            ):
                if isinstance(latest_sim_state, CameraState):
                    video_input.update_camera_state(latest_sim_state)

            if use_grayscale_shortcut:
                gray = video_input.get_frame_grayscale()
                frame = None
            else:
                frame = video_input.get_frame()
            of_received_timestamp_ns = time.time_ns()
            current_frame_time_s = of_received_timestamp_ns / 1e9
            if last_frame_received_time_s is not None:
                frame_gap_s = max(
                    0.0, current_frame_time_s - last_frame_received_time_s
                )
                last_frame_gap_ms = frame_gap_s * 1000.0
                max_frame_gap_ms = max(max_frame_gap_ms, last_frame_gap_ms)
            else:
                last_frame_gap_ms = 0.0
            last_frame_received_time_s = current_frame_time_s

            capture_time_s = time.perf_counter()

            if suspended and eco_mode:
                roll_vector = 0.0
                pitch_vector = 0.0
                last_quality_breakdown.update(
                    {
                        "quality": static_quality,
                        "q_total": float(static_quality) / 255.0,
                        "q_total_raw": float(static_quality) / 255.0,
                        "q_illum": float(static_quality) / 255.0,
                        "q_track": 0.0,
                        "q_inlier": 0.0,
                        "q_consistency": 0.0,
                        "q_coverage": 0.0,
                        "q_temporal": 1.0,
                        "mode": "suspend",
                    }
                )

                processing_finished_time_ns = time.time_ns()
                data = OpticalFlowData(
                    time_usec=0,
                    sensor_id=0,
                    flow_x=roll_vector,
                    flow_y=pitch_vector,
                    flow_comp_m_x=0,
                    flow_comp_m_y=0,
                    ground_distance=0,
                    quality=static_quality,
                    processing_finished_time_ns=processing_finished_time_ns,
                )
                msg = Message(
                    "optical_flow_camera",
                    data,
                    of_received_timestamp_ns,
                )
                mailbox.put_output(msg)

                # Keep video stream/recorder alive in suspend: send raw frame
                # with zero flow and empty vectors.
                should_send_stream = config.video_output_enable and (
                    getattr(config.video_output, "enabled", True)
                    or config.video_recording.enabled
                )
                if should_send_stream:
                    mailbox.put_output(
                        Message(
                            "optical_flow_stream",
                            OpticalFlowStreamData(
                                timestamp_ns=of_received_timestamp_ns,
                                frame=frame,
                                roll_vector=roll_vector,
                                pitch_vector=pitch_vector,
                                flow_points=np.array([]),
                                flow_vectors_x=np.array([]),
                                flow_vectors_y=np.array([]),
                                divergence=0.0,
                                dt_s=0.0,
                                quality=static_quality,
                                mode="suspend",
                                armed=False,
                            ),
                            of_received_timestamp_ns,
                        )
                    )
                it += 1
                _log_periodic_status(
                    current_frame_time_s,
                    roll_vector,
                    pitch_vector,
                    0.0,
                    suspended,
                )
                continue

            if not use_grayscale_shortcut:
                gray = cv2.cvtColor(frame, cv2.COLOR_YUV2GRAY_NV12)
            if isinstance(gray, np.ndarray) and gray.dtype != np.uint8:
                gray = gray.astype(np.uint8, copy=False)

            gray = of.pre_process(gray)
            flow_points, flow_vectors_x, flow_vectors_y, _dt = of.process(
                gray, capture_time_s
            )

            # Запись CSV по этапам ядра (отдельный файл)
            if kernel_csv_path:
                timings = of.get_last_kernel_timings()
                if timings:
                    write_kernel_latency_row(
                        kernel_csv_path,
                        of_received_timestamp_ns,
                        timings,
                        need_header=False,
                    )

            # Contract: NEVER skip publishing due to empty points.
            # Empty arrays are valid (fallback/degenerate texture); we still
            # publish vectors with reduced quality.
            if flow_points is None:
                flow_points = np.array([])
            if flow_vectors_x is None:
                flow_vectors_x = np.array([])
            if flow_vectors_y is None:
                flow_vectors_y = np.array([])

            dt_s = float(_dt) if _dt is not None else 0.0

            # Определяем режим и качество (для FC/логов/диагностики)
            features_count = (
                int(len(flow_points)) if hasattr(flow_points, "__len__") else 0
            )
            fallback_status = of.get_fallback_status()
            is_fallback = (
                features_count == 0
                and fallback_status.get("consecutive_failures", 0) > 0
            )
            if dt_s <= 1e-6 and features_count == 0:
                mode = "init"
            elif is_fallback:
                mode = "fallback"
            else:
                mode = "track" if features_count > 0 else "no_features"

            if qcfg.enabled and comp_cfg.illum:
                # Вычисляем качество освещённости из NV12 Y-плоскости
                illum_q_raw = compute_illum_quality(
                    frame,
                    height,
                    width,
                    roi_frac=float(illum_cfg.roi_frac),
                    subsample=int(illum_cfg.subsample),
                    t_dark=int(illum_cfg.t_dark),
                    t_bright=int(illum_cfg.t_bright),
                    mid_target=int(illum_cfg.mid_target),
                    mid_tol=int(illum_cfg.mid_tol),
                    dark_tol=float(illum_cfg.dark_tol),
                    bright_tol=float(illum_cfg.bright_tol),
                )
                # EMA сглаживание (избегаем дёрганья от AEC/мерцания)
                illum_q_ema = (
                    1.0 - illum_ema_alpha
                ) * illum_q_ema + illum_ema_alpha * illum_q_raw
                q_illum = float(np.clip(illum_q_ema / 255.0, 0.0, 1.0))
            elif qcfg.enabled:
                # Компонент illum отключён: нейтральный вклад в quality_total
                q_illum = 1.0
            else:
                quality = static_quality
                q_illum = float(np.clip(static_quality / 255.0, 0.0, 1.0))

            # Масштабируем смещение в "скорость" через реальный dt, а не
            # конфиговый fps (fps оставляем как fallback на случай dt=0)
            rate_hz = (1.0 / dt_s) if dt_s > 1e-6 else float(fps)

            roll_vector = of.get_roll_vector() * rate_hz / (width / 2)
            pitch_vector = of.get_pitch_vector() * rate_hz / (height / 2)

            # defaults for quality breakdown (for logging in metrics)
            q_track = 0.0
            inlier_ratio = 0.0
            consistency_score = 0.0
            coverage_ratio = 0.0
            q_temporal = 1.0
            tracked_count = features_count
            inlier_count = 0
            q_total_raw = q_illum
            q_total = q_illum

            if qcfg.enabled and qcfg.composite_enabled:
                track_stats = of.get_last_tracking_quality() or {}
                tracked_count = int(
                    track_stats.get("features_tracked_count", features_count)
                )
                inlier_count = int(track_stats.get("inlier_count", 0))
                inlier_ratio = (
                    float(track_stats.get("inlier_ratio", 0.0))
                    if comp_cfg.inlier
                    else 1.0
                )
                consistency_score = (
                    float(track_stats.get("consistency_score", 0.0))
                    if comp_cfg.consistency
                    else 1.0
                )
                coverage_ratio = (
                    compute_coverage_ratio(
                        flow_points,
                        width=width,
                        height=height,
                        grid_rows=int(qcfg.composite_coverage.grid_rows),
                        grid_cols=int(qcfg.composite_coverage.grid_cols),
                    )
                    if comp_cfg.coverage
                    else 1.0
                )
                target_features = max(
                    1,
                    int(config.algorithm.feature_detection.max_corners),
                    int(config.algorithm.tracking.topup_target_count),
                )
                q_track = (
                    float(
                        np.clip(
                            tracked_count / float(target_features), 0.0, 1.0
                        )
                    )
                    if comp_cfg.track
                    else 1.0
                )
                q_temporal = (
                    1.0
                    if (not comp_cfg.temporal)
                    or prev_roll_vector is None
                    or prev_pitch_vector is None
                    else compute_temporal_quality(
                        curr_flow_x=roll_vector,
                        curr_flow_y=pitch_vector,
                        prev_flow_x=prev_roll_vector,
                        prev_flow_y=prev_pitch_vector,
                        dt_s=dt_s,
                        jerk_ref=float(qcfg.composite_temporal.jerk_ref),
                    )
                )

                q_components = {
                    "illum": q_illum,
                    "track": q_track,
                    "inlier": inlier_ratio,
                    "consistency": consistency_score,
                    "coverage": coverage_ratio,
                    "temporal": q_temporal,
                }
                q_weights = {
                    "illum": (
                        float(qcfg.composite_weights.illum)
                        if comp_cfg.illum
                        else 0.0
                    ),
                    "track": (
                        float(qcfg.composite_weights.track)
                        if comp_cfg.track
                        else 0.0
                    ),
                    "inlier": (
                        float(qcfg.composite_weights.inlier)
                        if comp_cfg.inlier
                        else 0.0
                    ),
                    "consistency": (
                        float(qcfg.composite_weights.consistency)
                        if comp_cfg.consistency
                        else 0.0
                    ),
                    "coverage": (
                        float(qcfg.composite_weights.coverage)
                        if comp_cfg.coverage
                        else 0.0
                    ),
                    "temporal": (
                        float(qcfg.composite_weights.temporal)
                        if comp_cfg.temporal
                        else 0.0
                    ),
                }
                q_total_raw = weighted_geometric_mean(q_components, q_weights)
                gate_track = q_track if comp_cfg.track else 1.0
                gate_inlier = inlier_ratio if comp_cfg.inlier else 1.0
                gate_coverage = coverage_ratio if comp_cfg.coverage else 1.0
                gate_consistency = (
                    consistency_score if comp_cfg.consistency else 1.0
                )
                gate_features_count = (
                    tracked_count
                    if comp_cfg.track
                    else max(
                        tracked_count,
                        int(qcfg.composite_gates.min_features_count),
                    )
                )
                q_total = apply_quality_hard_gates(
                    q_total_raw,
                    track_ratio=gate_track,
                    inlier_ratio=gate_inlier,
                    coverage_ratio=gate_coverage,
                    consistency=gate_consistency,
                    features_count=gate_features_count,
                    gates=qcfg.composite_gates,
                )
                quality = int(round(255.0 * q_total))
            elif qcfg.enabled:
                quality = int(round(255.0 * q_illum))
                q_total_raw = q_illum
                q_total = q_illum

            prev_roll_vector = roll_vector
            prev_pitch_vector = pitch_vector
            mav_sent_quality = (
                mavlink_static_quality
                if mavlink_force_static_quality
                else int(quality)
            )
            last_quality_breakdown.update(
                {
                    "quality": int(quality),
                    "mav_sent_quality": int(mav_sent_quality),
                    "q_total": float(q_total),
                    "q_total_raw": float(q_total_raw),
                    "q_illum": float(q_illum),
                    "q_track": float(q_track),
                    "q_inlier": float(inlier_ratio),
                    "q_consistency": float(consistency_score),
                    "q_coverage": float(coverage_ratio),
                    "q_temporal": float(q_temporal),
                    "mode": mode,
                }
            )

            # data for FC
            processing_finished_time_ns = time.time_ns()
            data = OpticalFlowData(
                time_usec=0,
                sensor_id=0,
                flow_x=roll_vector,
                flow_y=pitch_vector,
                flow_comp_m_x=0,
                flow_comp_m_y=0,
                ground_distance=0,
                quality=quality,
                processing_finished_time_ns=processing_finished_time_ns,
            )
            msg = Message(
                "optical_flow_camera",
                data,
                of_received_timestamp_ns,
            )
            mailbox.put_output(msg)
            tracked_features_count = int(
                of.get_feature_tracking_params().get(
                    "tracked_features_count", 0
                )
            )
            consecutive_failures = int(
                fallback_status.get("consecutive_failures", 0)
            )
            flow_model_metrics = of.get_flow_model_metrics()
            flow_model_compare_metrics = of.get_flow_model_compare_metrics()
            flow_model_compare_cfg = getattr(
                getattr(config.algorithm, "flow_model", None),
                "compare",
                None,
            )
            log_legacy_csv = bool(
                getattr(flow_model_compare_cfg, "log_legacy_csv", False)
            )
            log_similarity_csv = bool(
                getattr(flow_model_compare_cfg, "log_similarity_csv", False)
            )

            # data for Stats miner
            divergence = of.get_divergence()
            msg = Message(
                "optical_flow_metrics",
                OpticalFlowMetricsData(
                    time_usec=of_received_timestamp_ns,
                    roll_vector=roll_vector,
                    pitch_vector=pitch_vector,
                    flow_points=flow_points,
                    flow_vectors_x=flow_vectors_x,
                    flow_vectors_y=flow_vectors_y,
                    dt_s=dt_s,
                    quality=quality,
                    mode=mode,
                    tracked_features_count=tracked_features_count,
                    consecutive_failures=consecutive_failures,
                    divergence=divergence,
                    model_type=str(
                        flow_model_metrics.get("model_type", "legacy_mean")
                    ),
                    model_a_x=float(flow_model_metrics.get("a_x", 0.0)),
                    model_a_y=float(flow_model_metrics.get("a_y", 0.0)),
                    model_s=float(flow_model_metrics.get("s", 0.0)),
                    model_omega=float(flow_model_metrics.get("omega", 0.0)),
                    model_foe_x=flow_model_metrics.get("foe_x"),
                    model_foe_y=flow_model_metrics.get("foe_y"),
                    model_fit_rmse=float(
                        flow_model_metrics.get("fit_rmse", 0.0)
                    ),
                    model_fit_inlier_ratio=float(
                        flow_model_metrics.get("fit_inlier_ratio", 0.0)
                    ),
                ),
            )
            mailbox.put_output(msg)

            # Debug: write flow vectors to file if configured
            if flow_debug_path:
                _write_flow_vectors_debug(
                    flow_debug_path,
                    of_received_timestamp_ns,
                    flow_points,
                    flow_vectors_x,
                    flow_vectors_y,
                    divergence,
                    roll_vector,
                    pitch_vector,
                    dt_s,
                    active_model_metrics=flow_model_metrics,
                    compare_model_metrics=flow_model_compare_metrics,
                    log_legacy_csv=log_legacy_csv,
                    log_similarity_csv=log_similarity_csv,
                )
            if quality_debug_path:
                write_quality_debug_row(
                    quality_debug_path,
                    of_received_timestamp_ns,
                    {
                        **last_quality_breakdown,
                        "dt_s": float(dt_s),
                        "roll_vector": float(roll_vector),
                        "pitch_vector": float(pitch_vector),
                        "divergence": float(divergence),
                        "features_count": int(features_count),
                        "tracked_count": int(tracked_count),
                        "inlier_count": int(inlier_count),
                    },
                )

            # data for video stream
            should_send_stream = config.video_output_enable and (
                getattr(config.video_output, "enabled", True)
                or config.video_recording.enabled
            )
            if should_send_stream:
                msg = Message(
                    "optical_flow_stream",
                    OpticalFlowStreamData(
                        timestamp_ns=of_received_timestamp_ns,
                        frame=frame,
                        roll_vector=roll_vector,
                        pitch_vector=pitch_vector,
                        flow_points=flow_points,
                        flow_vectors_x=flow_vectors_x,
                        flow_vectors_y=flow_vectors_y,
                        divergence=divergence,
                        dt_s=dt_s,
                        quality=quality,
                        mode=mode,
                        armed=(not suspended),
                    ),
                    of_received_timestamp_ns,
                )
                mailbox.put_output(msg)

            it += 1
            _log_periodic_status(
                current_frame_time_s,
                roll_vector,
                pitch_vector,
                divergence,
                suspended,
            )
    except KeyboardInterrupt:
        logger.info("Optical Flow Loop stopping...: KeyboardInterrupt")
    except Exception as e:
        logger.exception("Optical Flow Loop stopping...: {0}".format(e))

    stop_event.set()
    video_input.close()
    time.sleep(1)

    if stop_event.is_set():
        start_event.clear()
    logger.info("Optical Flow Loop stopped")


class Sib5xOpticalFlowLauncher:
    """Optical Flow Launcher."""

    @classmethod
    def main(cls):
        logger = get_logger("Launcher")
        logger.info("Optical Flow service starting...")

        # Load configuration (full config for checking enabled flags)
        config_full = OpticalFlowSyncConfigManager.load()
        config = config_full.kernel

        csv_logs_session_dir = None
        try:
            csv_logs_session_dir = prepare_csv_logs_session(config_full)
        except Exception as e:
            logger.warning("Failed to initialize CSV logs session: %s", e)
        if csv_logs_session_dir:
            logger.info("CSV logs session directory: %s", csv_logs_session_dir)

        # Feature flags
        of_upixel_enabled = getattr(config_full.of, "enabled", True)
        lidar2000_enabled = config_full.rangefinder.lidar2000.enabled
        debugger_enabled = getattr(config, "debugger_enable", False)

        logger.info(
            "Feature flags: of_upixel=%s, lidar2000=%s",
            of_upixel_enabled,
            lidar2000_enabled,
        )

        # Create session directory manager
        session_manager = None
        if config.video_recording.enabled:
            session_manager = SessionDirectoryManager(
                base_directory=config.video_recording.output_directory,
                max_storage_size_mb=config.video_recording.max_storage_size_mb,
            )
            logger.info(
                "Session directory created: {0}".format(
                    session_manager.get_session_info()
                )
            )

        # Start stats miner process with binary data recording
        process_stats_miner = None
        if debugger_enabled:
            process_stats_miner = Process(
                Sib5xStatsMiner.loop,
                "stats-miner-process",
                mailbox_timeout=1.0,
            )
            process_stats_miner.start()
            if not process_stats_miner.wait_is_started():
                logger.warning("Stats miner process not started")
                process_stats_miner = None
        else:
            logger.info("Stats miner process disabled by config")

        # Start video stream loop
        process_video_stream = None
        if config.video_output_enable and getattr(
            config.video_output, "enabled", True
        ):
            process_video_stream = Process(
                Sib5xVideoStream.loop,
                "video-stream-process",
                mailbox_timeout=1.0,
            )
            process_video_stream.start()
            if not process_video_stream.wait_is_started():
                logger.warning("Debugger process not started")
                process_video_stream = None

        # Start video record process
        process_video_record = None
        if config.video_recording.enabled:
            process_video_record = Process(
                Sib5xVideoRecorder.loop,
                "video-record-process",
                mailbox_timeout=1.0,
            )
            process_video_record.start()
            if not process_video_record.wait_is_started():
                logger.warning("Video record process not started")
                process_video_record = None
        else:
            logger.info("Video record process disabled by config")

        # Create workers for optical flow
        # Start Flight controller process
        process_fc = Process(
            MavLinkFlightController._process_loop,
            "fc-process",
        )
        process_fc.start()
        if not process_fc.wait_is_started():
            logger.fatal("Flight controller process not started")
            return 3

        # Start UPixel optical flow process (MAVLink OF over UART)
        process_of_upixel = None
        if of_upixel_enabled:
            process_of_upixel = Process(
                MavLinkOpticalFlow._process_loop,
                "of-upixel-process",
            )
            process_of_upixel.start()
            if not process_of_upixel.wait_is_started():
                logger.fatal("UPixel optical flow process not started")
                return 3
        else:
            logger.info("UPixel optical flow process disabled by config")

        # Start Lidar2000 process (UART long-range rangefinder)
        process_lidar2000 = None
        if lidar2000_enabled:
            process_lidar2000 = Process(
                lidar2000_loop,
                "lidar2000-process",
            )
            process_lidar2000.start()
            if not process_lidar2000.wait_is_started():
                logger.fatal("Lidar2000 process not started")
                return 3
        else:
            logger.info("Lidar2000 process disabled by config")

        # Start camera optical flow process
        process_of_cam = Process(
            optical_flow_loop,
            "of-camera-process",
        )
        process_of_cam.start()
        if not process_of_cam.wait_is_started():
            logger.fatal("Optical flow camera process not started")
            return 3

        # Create mail service thread, it will be user for IPC
        mail = MailServiceThread()

        # Configure and start mail service
        if process_stats_miner is not None:
            mail.register_mailbox(process_stats_miner.get_mailbox())
        if process_video_stream is not None:
            mail.register_mailbox(process_video_stream.get_mailbox())
        if process_video_record is not None:
            mail.register_mailbox(process_video_record.get_mailbox())
        mail.register_mailbox(process_fc.get_mailbox())
        mail.register_mailbox(process_of_cam.get_mailbox())
        if process_of_upixel is not None:
            mail.register_mailbox(process_of_upixel.get_mailbox())
        if process_lidar2000 is not None:
            mail.register_mailbox(process_lidar2000.get_mailbox())

        if process_stats_miner is not None:
            mail.subscribe(
                process_stats_miner.get_mailbox(),
                "imu_raw",
            )
            mail.subscribe(
                process_stats_miner.get_mailbox(),
                "gps_raw",
            )
            mail.subscribe(
                process_stats_miner.get_mailbox(),
                "pressure_raw",
            )
            mail.subscribe(
                process_stats_miner.get_mailbox(),
                "optical_flow_metrics",
            )
            mail.subscribe(
                process_stats_miner.get_mailbox(),
                "optical_flow",
            )
        if process_video_stream is not None:
            mail.subscribe(
                process_video_stream.get_mailbox(),
                "optical_flow_stream",
            )
        if process_video_record is not None:
            mail.subscribe(
                process_video_record.get_mailbox(),
                "optical_flow_stream",
            )
        mail.subscribe(process_of_cam.get_mailbox(), "command")
        mail.subscribe(process_fc.get_mailbox(), "rangefinder")
        mail.subscribe(process_fc.get_mailbox(), "optical_flow_camera")
        mail.start()

        logger.info("Optical Flow service started")

        should_run = True
        try:
            while should_run:
                # Core processes (always required)
                should_run &= process_of_cam.is_started()
                should_run &= process_fc.is_started()
                # Optional processes (only check if enabled)
                if process_of_upixel is not None:
                    should_run &= process_of_upixel.is_started()
                if process_lidar2000 is not None:
                    should_run &= process_lidar2000.is_started()
                time.sleep(1)
            else:
                logger.fatal(
                    "OpticalFlow sensor service stopping... "
                    "Reason: internal error",
                )
        except KeyboardInterrupt:
            logger.info("Optical Flow service stopping...")

        # Stop mail service thread (it is daemon, but we want clean shutdown)
        try:
            mail.close()
        except Exception:
            pass

        # Сразу закрываем mailbox очереди в родителе, чтобы не зависнуть на
        # mp.Queue feeder threads.
        for p in (
            process_of_cam,
            process_of_upixel,
            process_lidar2000,
            process_fc,
            process_video_record,
            process_video_stream,
            process_stats_miner,
        ):
            if p is None:
                continue
            try:
                p.get_mailbox().close()
            except Exception:
                pass

        def _stop_proc(p: Process, name: str, timeout: float = 1.0):
            if p is None:
                return
            logger.info(f"Stopping {name}")
            try:
                ok = p.stop_and_join(timeout=timeout, force=True)
                if not ok and p.is_alive():
                    logger.error(f"{name} is still alive after force stop")
            except Exception as e:
                logger.exception(f"Failed to stop {name}: {e}")

        # Stop optical flow camera process
        _stop_proc(process_of_cam, "optical flow camera process", timeout=1.0)

        # Stop UPixel optical flow process
        _stop_proc(
            process_of_upixel, "upixel optical flow process", timeout=1.0
        )

        # Stop Lidar2000 process
        _stop_proc(process_lidar2000, "lidar2000 process", timeout=1.0)

        # Stop flight controller process
        _stop_proc(process_fc, "flight controller process", timeout=1.0)

        # Stop video record process
        if process_video_record is not None:
            _stop_proc(
                process_video_record, "video record process", timeout=1.0
            )

        # Stop video stream process
        if process_video_stream is not None:
            _stop_proc(
                process_video_stream, "video stream process", timeout=1.0
            )

        # Stop stats miner process
        if process_stats_miner is not None:
            _stop_proc(process_stats_miner, "stats miner process", timeout=1.0)

        logger.info("OpticalFlow sensor service stopped")

        return 0

    @classmethod
    def start(cls):
        return cls.main()


if __name__ == "__main__":
    sys.exit(Sib5xOpticalFlowLauncher.start())
