from dataclasses import dataclass
from enum import auto, Enum
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from GDCOpticalSensors.core.logger import get_logger
from GDCOpticalSensors.kernel.quality import compute_coverage_ratio


class TrackingState(Enum):
    """Tracking quality state for adaptive behavior."""

    STABLE = auto()
    DEGRADED = auto()
    RECOVERING = auto()


class FlowHistory:
    """Buffers recent flow results and predicts future flow via linear
    extrapolation."""

    def __init__(self, max_size: int = 10):
        self.max_size = max_size
        self.history = []

    def add(self, flow_x: float, flow_y: float, dt: float):
        """Add a flow result to history."""
        self.history.append(
            {
                "flow_x": flow_x,
                "flow_y": flow_y,
                "dt": dt,
                "timestamp": time.perf_counter(),
            }
        )
        # Limit history size
        if len(self.history) > self.max_size:
            self.history.pop(0)

    def predict(self, dt: float) -> Tuple[float, float]:
        """Predict flow based on history using linear extrapolation."""
        if len(self.history) < 1:
            return 0.0, 0.0

        recent = self.history[-3:]  # Use last 3 entries
        if len(recent) >= 2:
            # Compute mean rate of change
            dx_dt = np.mean(
                [
                    (recent[i]["flow_x"] - recent[i - 1]["flow_x"])
                    / (recent[i]["dt"] + 1e-6)
                    for i in range(1, len(recent))
                ]
            )
            dy_dt = np.mean(
                [
                    (recent[i]["flow_y"] - recent[i - 1]["flow_y"])
                    / (recent[i]["dt"] + 1e-6)
                    for i in range(1, len(recent))
                ]
            )

            # Clamp velocity for stability
            max_velocity = 10.0
            dx_dt = np.clip(dx_dt, -max_velocity, max_velocity)
            dy_dt = np.clip(dy_dt, -max_velocity, max_velocity)

            # Extrapolate
            last_flow = recent[-1]
            predicted_x = last_flow["flow_x"] + dx_dt * dt
            predicted_y = last_flow["flow_y"] + dy_dt * dt

            # Clamp absolute values
            max_flow = 50.0
            predicted_x = np.clip(predicted_x, -max_flow, max_flow)
            predicted_y = np.clip(predicted_y, -max_flow, max_flow)

            return predicted_x, predicted_y

        # Fallback: return last result
        return recent[-1]["flow_x"], recent[-1]["flow_y"]

    def clear(self):
        """Clear history."""
        self.history.clear()

    def __len__(self) -> int:
        return len(self.history)


class FeatureTracker:
    """Manages the lifecycle of tracked features: detection, updating, and
    recovery."""

    def __init__(
        self,
        feature_detection_config,
        feature_tracking_config,
        fallback_config=None,
    ):
        self.logger = get_logger("FeatureTracker")

        self.feature_detection_config = feature_detection_config
        self.feature_tracking_config = feature_tracking_config
        self.fallback_config = fallback_config

        # Core state
        self.tracked_features = None
        self.feature_lifetime = 0
        self.consecutive_failures = 0
        self.feature_recovery_counter = 0
        self.dt_features = None

        # Budget-aware top-up state
        self._last_topup_time_ms: float = 0.0
        self._last_topup_count: int = 0
        self._adaptive_topup_limit: int = feature_tracking_config.topup_max_add

        # State-policy recovery with hysteresis
        self._tracking_state: TrackingState = TrackingState.STABLE
        self._stable_frames_count: int = 0
        self._degraded_frames_count: int = 0
        self._state_hysteresis_stable: int = 5
        self._state_hysteresis_degraded: int = 3
        self._min_features_for_stable: int = max(
            20, feature_tracking_config.topup_min_count // 2
        )

        # Tile-based detection state
        self._tiled_enabled: bool = getattr(
            feature_tracking_config, "topup_tiled_detection", False
        )
        self._tile_grid: Tuple[int, int] = getattr(
            feature_tracking_config, "topup_tile_grid", (4, 4)
        )
        self._current_tile: int = 0
        self._total_tiles: int = self._tile_grid[0] * self._tile_grid[1]
        self._image_shape: Optional[Tuple[int, int]] = None
        self._spread_topup_enabled: bool = bool(
            getattr(feature_tracking_config, "topup_spread_enabled", True)
        )
        self._min_coverage_ratio: float = float(
            getattr(feature_tracking_config, "topup_min_coverage_ratio", 0.40)
        )
        self._coverage_grid: Tuple[int, int] = tuple(
            getattr(feature_tracking_config, "topup_coverage_grid", (6, 8))
        )
        self._coverage_max_add: int = int(
            getattr(feature_tracking_config, "topup_coverage_max_add", 24)
        )
        self._radius_prune_enabled: bool = bool(
            getattr(feature_tracking_config, "radius_prune_enabled", True)
        )
        self._radius_prune_px: float = float(
            getattr(feature_tracking_config, "radius_prune_radius_px", 14)
        )
        self._radius_prune_max_per_frame: int = int(
            getattr(feature_tracking_config, "radius_prune_max_per_frame", 12)
        )
        self._radius_prune_min_keep: int = int(
            getattr(feature_tracking_config, "radius_prune_min_keep", 30)
        )

        # Build adaptive feature parameter sets
        self.base_feature_params = dict(
            maxCorners=int(feature_detection_config.max_corners),
            qualityLevel=float(feature_detection_config.quality_level),
            minDistance=int(feature_detection_config.min_distance),
            blockSize=int(feature_detection_config.block_size),
        )
        self.relaxed_feature_params = dict(
            maxCorners=int(feature_detection_config.max_corners) - 20,
            qualityLevel=float(feature_detection_config.quality_level) / 2,
            minDistance=int(feature_detection_config.min_distance) - 5,
            blockSize=max(3, int(feature_detection_config.block_size) - 2),
        )
        self.emergency_feature_params = dict(
            maxCorners=int(feature_detection_config.max_corners) - 40,
            qualityLevel=float(feature_detection_config.quality_level) / 5,
            minDistance=max(1, int(feature_detection_config.min_distance) - 7),
            blockSize=max(3, int(feature_detection_config.block_size) - 4),
        )

    @property
    def tracking_state(self) -> TrackingState:
        """Current tracking quality state."""
        return self._tracking_state

    def _update_tracking_state(self, tracked_count: int, lk_valid_count: int):
        """Update tracking state based on current frame metrics."""
        is_healthy = (
            tracked_count >= self._min_features_for_stable
            and lk_valid_count >= self._min_features_for_stable // 2
        )

        if self._tracking_state == TrackingState.STABLE:
            if is_healthy:
                self._stable_frames_count += 1
                self._degraded_frames_count = 0
            else:
                self._degraded_frames_count += 1
                if (
                    self._degraded_frames_count
                    >= self._state_hysteresis_degraded
                ):
                    self._tracking_state = TrackingState.DEGRADED
                    self._stable_frames_count = 0
                    self.logger.debug(
                        f"Tracking state: STABLE -> DEGRADED "
                        f"(tracked={tracked_count}, lk_valid={lk_valid_count})"
                    )

        elif self._tracking_state == TrackingState.DEGRADED:
            if is_healthy:
                self._stable_frames_count += 1
                if self._stable_frames_count >= self._state_hysteresis_stable:
                    self._tracking_state = TrackingState.RECOVERING
                    self._degraded_frames_count = 0
                    self.logger.debug("Tracking state: DEGRADED -> RECOVERING")
            else:
                self._stable_frames_count = 0
                self._degraded_frames_count += 1

        elif self._tracking_state == TrackingState.RECOVERING:
            if is_healthy:
                self._stable_frames_count += 1
                if self._stable_frames_count >= self._state_hysteresis_stable:
                    self._tracking_state = TrackingState.STABLE
                    self._degraded_frames_count = 0
                    self.logger.debug("Tracking state: RECOVERING -> STABLE")
            else:
                self._tracking_state = TrackingState.DEGRADED
                self._stable_frames_count = 0
                self._degraded_frames_count = 1
                self.logger.debug("Tracking state: RECOVERING -> DEGRADED")

    def get_state_adjusted_topup_limit(self) -> int:
        """Get top-up limit adjusted for current tracking state."""
        base_limit = self._adaptive_topup_limit
        if self._tracking_state == TrackingState.STABLE:
            return base_limit
        elif self._tracking_state == TrackingState.DEGRADED:
            return max(5, base_limit // 3)
        else:
            return max(5, base_limit // 2)

    def get_adaptive_params(self) -> dict:
        """Return feature detection params based on consecutive failures."""
        if self.consecutive_failures == 0:
            return self.base_feature_params
        elif self.consecutive_failures <= 2:
            return self.relaxed_feature_params
        else:
            return dict(
                maxCorners=500,
                qualityLevel=0.001,
                minDistance=5,
                blockSize=3,
            )

    def should_use_fallback(self, history_len: int) -> bool:
        """Determine if fallback prediction should be used."""
        if self.fallback_config is None:
            return False
        return (
            self.consecutive_failures > 0
            and self.consecutive_failures
            <= self.fallback_config.max_consecutive_failures
            and history_len > 0
        )

    def get_or_detect(
        self, prev_image: np.ndarray
    ) -> Tuple[Optional[np.ndarray], bool]:
        """Get existing features or detect new ones.

        Returns:
            (corners, detected_new), where detected_new=1 when
            goodFeaturesToTrack was executed on this frame.
        """
        if self.tracked_features is None:
            need_new = True
        elif (
            self.feature_lifetime
            % self.feature_tracking_config.search_interval
            == 0
            and len(self.tracked_features)
            < self.feature_tracking_config.min_features_threshold
        ):
            if self.dt_features is None:
                self.dt_features = time.perf_counter()
                need_new = False
            elif time.perf_counter() - self.dt_features > 2.0:
                need_new = True
                self.dt_features = None
            else:
                need_new = False
        else:
            need_new = False

        if need_new:
            feature_params = self.get_adaptive_params()
            corners = cv2.goodFeaturesToTrack(
                prev_image, mask=None, **feature_params
            )
            self.tracked_features = corners
            self.feature_lifetime = 0
            self.logger.debug(
                "Detected new features: "
                f"{len(corners) if corners is not None else 0}"
            )
            return corners, True
        else:
            corners = self.tracked_features
            self.feature_lifetime += 1
            return corners, False

    def _compute_adaptive_topup_limit(self) -> int:
        """Compute adaptive limit for top-up based on recent timing."""
        cfg = self.feature_tracking_config
        if not cfg.topup_adaptive_limit:
            return cfg.topup_max_add

        budget_ms = cfg.topup_budget_ms
        max_add = cfg.topup_max_add

        if self._last_topup_time_ms <= 0 or self._last_topup_count <= 0:
            return max_add

        ms_per_point = self._last_topup_time_ms / self._last_topup_count
        if ms_per_point <= 0:
            return max_add

        estimated_limit = int(budget_ms / ms_per_point)
        new_limit = max(5, min(max_add, estimated_limit))

        if new_limit < self._adaptive_topup_limit:
            self._adaptive_topup_limit = new_limit
        else:
            self._adaptive_topup_limit = min(
                max_add, self._adaptive_topup_limit + 2
            )

        return self._adaptive_topup_limit

    def update_after_lk(
        self,
        good_new: np.ndarray,
        prev_image: np.ndarray,
        feature_params: dict,
        lk_valid_count: int = 0,
    ) -> Dict[str, int]:
        """Update tracked features after successful LK tracking and perform
        budget-aware top-up with state-policy."""
        stats: Dict[str, int] = {
            "tracked_after_lk_count": 0,
            "topup_requested": 0,
            "topup_need_count": 0,
            "topup_add_max": 0,
            "topup_added_count": 0,
            "tracked_after_update_count": 0,
            "topup_budget_limited": 0,
            "tracking_state": self._tracking_state.value,
            "coverage_ratio_x1000": 0,
            "topup_low_coverage_triggered": 0,
            "radius_pruned_count": 0,
        }
        if len(good_new) > 0:
            self.tracked_features = good_new.reshape(-1, 1, 2)
            self._image_shape = prev_image.shape[:2]
            pruned_count = self._prune_dense_features()
            stats["radius_pruned_count"] = int(pruned_count)
            stats["tracked_after_lk_count"] = int(len(good_new))
            self.logger.debug(
                f"Updated tracked features: {len(good_new)} features"
            )
            self.consecutive_failures = 0
            self.feature_recovery_counter = 0

            self._update_tracking_state(len(good_new), lk_valid_count)
            stats["tracking_state"] = self._tracking_state.value

            coverage_ratio = self._compute_feature_coverage_ratio(
                self.tracked_features
            )
            stats["coverage_ratio_x1000"] = int(round(coverage_ratio * 1000.0))
            low_coverage = (
                self._spread_topup_enabled
                and coverage_ratio < self._min_coverage_ratio
            )
            if low_coverage:
                stats["topup_low_coverage_triggered"] = 1

            # Feature top-up: add new features if count is below threshold
            need_by_count = (
                self.feature_tracking_config.topup_target_count
                - len(self.tracked_features)
            )
            if low_coverage:
                coverage_deficit = (
                    self._min_coverage_ratio - coverage_ratio
                ) / max(self._min_coverage_ratio, 1e-6)
                need_by_coverage = int(
                    round(
                        self._coverage_max_add
                        * float(np.clip(coverage_deficit, 0.0, 1.0))
                    )
                )
            else:
                need_by_coverage = 0

            need = max(0, int(need_by_count), int(need_by_coverage))
            if self.feature_tracking_config.topup_enabled and (
                len(self.tracked_features)
                < self.feature_tracking_config.topup_min_count
                or need_by_coverage > 0
            ):
                stats["topup_requested"] = 1
                stats["topup_need_count"] = int(need)

                adaptive_limit = self._compute_adaptive_topup_limit()
                state_limit = self.get_state_adjusted_topup_limit()
                add_max = int(
                    min(
                        adaptive_limit,
                        state_limit,
                        self.feature_tracking_config.topup_max_add,
                        max(0, need),
                    )
                )
                if add_max < self.feature_tracking_config.topup_max_add:
                    stats["topup_budget_limited"] = 1

                stats["topup_add_max"] = add_max
                if add_max > 0:
                    topup_start_ns = time.time_ns()
                    new_pts = self._topup_features(
                        prev_image,
                        self.tracked_features,
                        feature_params,
                        add_max,
                    )
                    topup_elapsed_ms = (time.time_ns() - topup_start_ns) / 1e6

                    if new_pts is not None and len(new_pts) > 0:
                        stats["topup_added_count"] = int(len(new_pts))
                        self.tracked_features = np.vstack(
                            [self.tracked_features, new_pts]
                        )
                        self._last_topup_time_ms = topup_elapsed_ms
                        self._last_topup_count = len(new_pts)
                        self.logger.debug(
                            f"Top-up features: +{len(new_pts)}, "
                            f"total={len(self.tracked_features)}, "
                            f"time={topup_elapsed_ms: .2f}ms"
                        )
            stats["tracked_after_update_count"] = int(
                len(self.tracked_features)
            )
        return stats

    def _compute_feature_coverage_ratio(self, points: np.ndarray) -> float:
        """Estimate current spatial spread of tracked points."""
        if self._image_shape is None:
            return 0.0
        h, w = self._image_shape
        rows = max(1, int(self._coverage_grid[0]))
        cols = max(1, int(self._coverage_grid[1]))
        return float(
            compute_coverage_ratio(
                points,
                width=int(w),
                height=int(h),
                grid_rows=rows,
                grid_cols=cols,
            )
        )

    def _prune_dense_features(self) -> int:
        """Prune points that have nearby neighbors within fixed radius."""
        if not self._radius_prune_enabled or self.tracked_features is None:
            return 0

        count = len(self.tracked_features)
        radius_px = float(self._radius_prune_px)
        if count <= 1 or radius_px <= 0.0:
            return 0

        min_keep = max(
            1,
            min(
                int(self.feature_tracking_config.topup_target_count),
                int(self._radius_prune_min_keep),
            ),
        )
        if count <= min_keep:
            return 0

        can_remove = max(0, count - min_keep)
        remove_cap = min(can_remove, int(self._radius_prune_max_per_frame))
        if remove_cap <= 0:
            return 0

        pts = self.tracked_features.reshape(-1, 2).astype(
            np.float32, copy=False
        )
        active = np.ones(count, dtype=bool)
        removed = 0
        radius2 = radius_px * radius_px

        while removed < remove_cap:
            idx = np.flatnonzero(active)
            if len(idx) <= min_keep:
                break

            current_pts = pts[idx]
            diff = current_pts[:, None, :] - current_pts[None, :, :]
            dist2 = np.sum(diff * diff, axis=2)
            neighbors = (dist2 <= radius2) & (dist2 > 0.0)
            neighbor_count = neighbors.sum(axis=1)
            max_neighbors = int(np.max(neighbor_count))
            if max_neighbors <= 0:
                break

            local_remove_idx = int(np.argmax(neighbor_count))
            remove_idx = int(idx[local_remove_idx])
            active[remove_idx] = False
            removed += 1

        if removed > 0:
            self.tracked_features = self.tracked_features[active]
        return int(removed)

    def record_failure(self):
        """Record a tracking failure."""
        self.consecutive_failures += 1
        self.feature_recovery_counter += 1

    def record_success(self):
        """Record successful tracking."""
        self.consecutive_failures = 0
        self.feature_recovery_counter = 0

    def reset(self):
        """Reset all feature tracking state."""
        self.tracked_features = None
        self.feature_lifetime = 0
        self.consecutive_failures = 0
        self.feature_recovery_counter = 0
        self.dt_features = None
        self.logger.info("Feature tracking reset")

    @property
    def tracked_features_count(self) -> int:
        return (
            len(self.tracked_features)
            if self.tracked_features is not None
            else 0
        )

    def _get_tile_roi(
        self, tile_idx: int, h: int, w: int
    ) -> Tuple[int, int, int, int]:
        """Get ROI (x1, y1, x2, y2) for a tile index."""
        rows, cols = self._tile_grid
        tile_h = h // rows
        tile_w = w // cols
        row = tile_idx // cols
        col = tile_idx % cols
        y1 = row * tile_h
        y2 = h if row == rows - 1 else (row + 1) * tile_h
        x1 = col * tile_w
        x2 = w if col == cols - 1 else (col + 1) * tile_w
        return (x1, y1, x2, y2)

    def _build_exclusion_mask(
        self,
        h: int,
        w: int,
        existing_points: Optional[np.ndarray],
        min_distance: int,
    ) -> np.ndarray:
        """Build mask excluding areas around existing points."""
        mask = np.full((h, w), 255, dtype=np.uint8)
        if existing_points is None or len(existing_points) == 0:
            return mask

        pts = existing_points.reshape(-1, 2).astype(np.int32)
        n_pts = len(pts)
        r = max(2, min_distance)

        if n_pts > 30:
            cell_size = max(r, 8)
            grid_h = (h + cell_size - 1) // cell_size
            grid_w = (w + cell_size - 1) // cell_size
            grid = np.zeros((grid_h, grid_w), dtype=np.uint8)

            gx = np.clip(pts[:, 0] // cell_size, 0, grid_w - 1)
            gy = np.clip(pts[:, 1] // cell_size, 0, grid_h - 1)
            grid[gy, gx] = 1

            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    shifted_gy = np.clip(gy + dy, 0, grid_h - 1)
                    shifted_gx = np.clip(gx + dx, 0, grid_w - 1)
                    grid[shifted_gy, shifted_gx] = 1

            grid_resized = cv2.resize(
                grid, (w, h), interpolation=cv2.INTER_NEAREST
            )
            mask[grid_resized > 0] = 0
        else:
            for x, y in pts:
                cv2.circle(mask, (int(x), int(y)), r, 0, -1)

        return mask

    def _topup_features(
        self,
        image_grey: np.ndarray,
        existing_points: Optional[np.ndarray],
        feature_params: dict,
        add_max: int,
    ) -> Optional[np.ndarray]:
        """Detect new points avoiding duplicates.

        If tiled detection is enabled, only processes one tile per call
        for predictable latency (~0.6-1ms instead of ~10ms).
        """
        if add_max <= 0:
            return None

        h, w = image_grey.shape[:2]
        self._image_shape = (h, w)

        min_dist = int(
            max(
                2,
                self.feature_tracking_config.topup_min_distance_px,
                int(feature_params.get("minDistance", 10)),
            )
        )

        params = dict(feature_params)
        params["maxCorners"] = int(
            min(int(params.get("maxCorners", add_max)), add_max)
        )

        if self._tiled_enabled:
            return self._topup_features_tiled(
                image_grey, existing_points, params, min_dist
            )
        else:
            mask = self._build_exclusion_mask(h, w, existing_points, min_dist)
            return cv2.goodFeaturesToTrack(image_grey, mask=mask, **params)

    def _topup_features_tiled(
        self,
        image_grey: np.ndarray,
        existing_points: Optional[np.ndarray],
        params: dict,
        min_dist: int,
    ) -> Optional[np.ndarray]:
        """Tile-based feature detection - processes one tile per frame."""
        h, w = image_grey.shape[:2]

        x1, y1, x2, y2 = self._get_tile_roi(self._current_tile, h, w)
        self._current_tile = (self._current_tile + 1) % self._total_tiles

        tile_img = image_grey[y1:y2, x1:x2]
        tile_h, tile_w = tile_img.shape[:2]

        tile_mask = self._build_exclusion_mask(tile_h, tile_w, None, min_dist)

        if existing_points is not None and len(existing_points) > 0:
            pts = existing_points.reshape(-1, 2)
            in_tile = (
                (pts[:, 0] >= x1)
                & (pts[:, 0] < x2)
                & (pts[:, 1] >= y1)
                & (pts[:, 1] < y2)
            )
            tile_pts = pts[in_tile] - np.array([x1, y1])
            if len(tile_pts) > 0:
                tile_mask = self._build_exclusion_mask(
                    tile_h, tile_w, tile_pts.reshape(-1, 1, 2), min_dist
                )

        tile_params = dict(params)
        tile_params["maxCorners"] = max(
            1, params["maxCorners"] // self._total_tiles + 2
        )

        new_pts = cv2.goodFeaturesToTrack(
            tile_img, mask=tile_mask, **tile_params
        )

        if new_pts is not None and len(new_pts) > 0:
            new_pts[:, :, 0] += x1
            new_pts[:, :, 1] += y1

        return new_pts


@dataclass
class ProcessFrameContext:
    """Per-frame data shared across linear optical-flow stages."""

    curr_image_grey: np.ndarray
    capture_time: float
    dt: float = 0.0
    corners0: Optional[np.ndarray] = None
    corners1: Optional[np.ndarray] = None
    st: Optional[np.ndarray] = None
    err: Optional[np.ndarray] = None
    good_new: Optional[np.ndarray] = None
    good_old: Optional[np.ndarray] = None
    good_errors: Optional[np.ndarray] = None
    flow_vectors: Optional[np.ndarray] = None


class OpticalFlow:
    """Optical flow calculator using Lucas-Kanade tracking with fallback
    prediction."""

    def __init__(self, config=None):
        """
        Initialize OpticalFlow.

        Args:
            config: OpticalFlowAlgorithmConfig or None (uses defaults if None)
        """
        # Import config here to avoid circular dependency
        if config is None:
            from GDCOpticalSensors.config.optical_flow import (
                OpticalFlowAlgorithmConfig,
            )

            config = OpticalFlowAlgorithmConfig()

        self.config = config
        self.logger = get_logger("OpticalFlow")

        # Core state
        self.prev_image = None
        self.prev_image_time = None
        self.roll_vector = 0.0
        self.pitch_vector = 0.0
        self.divergence = 0.0  # Vertical flow estimate (expansion/contraction)
        self._image_shape: Optional[Tuple[int, int]] = None
        self._flow_model_metrics: Dict[str, Any] = {
            "model_type": "legacy_mean",
            "a_x": 0.0,
            "a_y": 0.0,
            "t_x": 0.0,
            "t_y": 0.0,
            "s": 0.0,
            "omega": 0.0,
            "foe_x": None,
            "foe_y": None,
            "fit_rmse": 0.0,
            "fit_inlier_ratio": 0.0,
            "mode": "legacy",
            "fallback_used": False,
        }
        self._flow_model_compare_metrics: Dict[str, Any] = {
            "legacy_mean": None,
            "similarity": None,
        }
        self._foe_prev: Optional[Tuple[float, float]] = None
        self._s_prev: Optional[float] = None

        # Helpers
        self.flow_history = FlowHistory(
            max_size=config.fallback.max_history_size
        )
        self.feature_tracker = FeatureTracker(
            config.feature_detection, config.tracking, config.fallback
        )
        # Метки времени по этапам ядра для CSV (time.time_ns()), заполняются
        # при каждом вызове
        self._last_kernel_timings: Optional[dict] = None
        # Метрики трекинга/инлаеров за последний кадр (для составного quality)
        self._last_tracking_quality: Optional[Dict[str, Any]] = None

    def pre_process(self, curr_image_grey: np.ndarray) -> np.ndarray:
        """Apply Gaussian blur preprocessing."""
        t0 = time.time_ns()
        out = cv2.GaussianBlur(
            curr_image_grey, self.config.gaussian_blur_kernel, 0
        )
        self._last_kernel_timings = {}
        self._last_kernel_timings["pre_process_start_ns"] = t0
        self._last_kernel_timings["pre_process_end_ns"] = time.time_ns()
        return out

    def _empty_flow_result(
        self, dt: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        return np.array([]), np.array([]), np.array([]), float(dt)

    def _init_process_timings(self):
        if self._last_kernel_timings is None:
            self._last_kernel_timings = {}
        self._last_kernel_timings["process_start_ns"] = time.time_ns()
        self._last_kernel_timings["tracked_features_before_get_count"] = int(
            self.feature_tracker.tracked_features_count
        )
        self._last_kernel_timings["tracked_features_after_get_count"] = int(
            self.feature_tracker.tracked_features_count
        )
        self._last_kernel_timings["get_features_detected_new"] = 0
        self._last_kernel_timings["corners0_count"] = 0
        self._last_kernel_timings["lk_valid_count"] = 0
        self._last_kernel_timings["lk_retry_used"] = 0
        self._last_kernel_timings["tracked_after_lk_count"] = 0
        self._last_kernel_timings["topup_requested"] = 0
        self._last_kernel_timings["topup_need_count"] = 0
        self._last_kernel_timings["topup_add_max"] = 0
        self._last_kernel_timings["topup_added_count"] = 0
        self._last_kernel_timings["topup_budget_limited"] = 0
        self._last_kernel_timings["tracked_after_update_count"] = 0
        self._last_kernel_timings["flow_vectors_count"] = 0
        self._last_kernel_timings["fallback_used"] = 0
        self._last_kernel_timings["tracking_reset"] = 0
        self._last_kernel_timings["tracking_state"] = (
            self.feature_tracker.tracking_state.value
        )
        self._last_kernel_timings["exit_reason"] = "unknown"
        self._last_kernel_timings["flow_model_type"] = "legacy_mean"
        self._last_kernel_timings["flow_model_fallback"] = 0
        # Метрики трекинга/инлаеров за последний кадр (для составного quality)
        self._last_tracking_quality = {
            "features_candidate_count": 0,
            "features_tracked_count": 0,
            "flow_vectors_count": 0,
            "inlier_count": 0,
            "inlier_ratio": 0.0,
            "consistency_score": 0.0,
            "flow_spread_std": 0.0,
            "flow_mean_abs": 0.0,
            "flow_model_type": "legacy_mean",
            "flow_model_rmse": 0.0,
            "flow_model_inlier_ratio": 0.0,
            "flow_model_compare_legacy_available": 0,
            "flow_model_compare_similarity_available": 0,
        }

    def _update_prev_frame(self, ctx: ProcessFrameContext) -> float:
        dt = ctx.capture_time - self.prev_image_time
        self.prev_image = ctx.curr_image_grey
        self.prev_image_time = ctx.capture_time
        return dt

    def _get_or_detect_features(self, ctx: ProcessFrameContext):
        corners0, detected_new = self.feature_tracker.get_or_detect(
            self.prev_image
        )
        ctx.corners0 = corners0
        self._last_kernel_timings["get_features_detected_new"] = int(
            detected_new
        )
        self._last_kernel_timings["tracked_features_after_get_count"] = int(
            self.feature_tracker.tracked_features_count
        )
        self._last_kernel_timings["corners0_count"] = int(
            len(corners0) if corners0 is not None else 0
        )
        self._last_kernel_timings["get_features_end_ns"] = time.time_ns()
        candidate_count = int(len(corners0)) if corners0 is not None else 0
        self._last_tracking_quality["features_candidate_count"] = (
            candidate_count
        )

    def _lk_params(self) -> dict:
        lk_config = self.config.lk
        criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            lk_config.max_iterations,
            lk_config.epsilon,
        )
        return dict(
            winSize=lk_config.win_size,
            maxLevel=lk_config.max_level,
            criteria=criteria,
        )

    def _run_lk(self, ctx: ProcessFrameContext, lk_params: dict):
        corners1, st, err = cv2.calcOpticalFlowPyrLK(
            self.prev_image,
            ctx.curr_image_grey,
            ctx.corners0,
            None,
            **lk_params,
        )

        lk_config = self.config.lk
        valid_count = int(np.sum(st))
        self._last_kernel_timings["lk_retry_used"] = 0

        if (
            lk_config.retry_enabled
            and valid_count < lk_config.retry_min_valid_points
        ):
            retry_criteria = (
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                lk_config.retry_max_iterations,
                lk_config.epsilon,
            )
            retry_params = dict(
                winSize=lk_config.win_size,
                maxLevel=lk_config.retry_max_level,
                criteria=retry_criteria,
            )
            corners1_retry, st_retry, err_retry = cv2.calcOpticalFlowPyrLK(
                self.prev_image,
                ctx.curr_image_grey,
                ctx.corners0,
                None,
                **retry_params,
            )
            retry_valid = int(np.sum(st_retry))
            if retry_valid > valid_count:
                corners1, st, err = corners1_retry, st_retry, err_retry
                valid_count = retry_valid
                self._last_kernel_timings["lk_retry_used"] = 1

        self._last_kernel_timings["lk_valid_count"] = valid_count

        # Optional: reverse flow validation
        if self.config.rev_flow_enabled:
            valid_indices = st.ravel() == 1
            if np.sum(valid_indices) > 0:
                valid_idx = np.flatnonzero(valid_indices)
                valid_corners1 = corners1[valid_indices]
                valid_corners0 = ctx.corners0[valid_indices]

                rev_corners1, stRev, errRev = cv2.calcOpticalFlowPyrLK(
                    ctx.curr_image_grey,
                    self.prev_image,
                    valid_corners1,
                    valid_corners0,
                    **lk_params,
                )

                dist = np.linalg.norm(valid_corners0 - rev_corners1, axis=1)
                stRev_flat = stRev.ravel()
                dist_flat = dist.ravel() if dist.ndim > 1 else dist
                st_valid_flat = st[valid_indices].ravel()

                min_length = min(
                    len(st_valid_flat), len(stRev_flat), len(dist_flat)
                )

                new_status = (
                    st_valid_flat[:min_length]
                    & (stRev_flat[:min_length] == 1)
                    & (
                        dist_flat[:min_length]
                        <= self.config.rev_flow_dist_threshold
                    )
                )

                # NOTE: boolean-indexed slices return copies in numpy.
                # Update status via flat indices to apply reverse-flow gating.
                if min_length > 0:
                    st_flat = st.ravel()
                    dst_idx = valid_idx[:min_length]
                    st_flat[dst_idx] = new_status[:min_length].astype(
                        st_flat.dtype
                    )

        ctx.corners1 = corners1
        ctx.st = st
        ctx.err = err
        self._last_kernel_timings["lk_end_ns"] = time.time_ns()

    def _handle_failure_with_optional_fallback(
        self,
        ctx: ProcessFrameContext,
        *,
        fallback_exit_reason: str,
        fallback_log_prefix: str,
        reset_exit_reason: str,
        reset_log_message: str,
        reset_log_level: str,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        self._last_kernel_timings["process_end_ns"] = time.time_ns()
        if self.feature_tracker.should_use_fallback(len(self.flow_history)):
            self._last_kernel_timings["fallback_used"] = 1
            self._last_kernel_timings["exit_reason"] = fallback_exit_reason
            predicted_x, predicted_y = self.flow_history.predict(ctx.dt)
            self.logger.debug(
                f"{fallback_log_prefix}: x={predicted_x: .3f}, "
                f"y={predicted_y: .3f}"
            )
            self.roll_vector = predicted_x
            self.pitch_vector = predicted_y
            return self._empty_flow_result(ctx.dt)

        self.feature_tracker.reset()
        self._last_kernel_timings["tracking_reset"] = 1
        self._last_kernel_timings["exit_reason"] = reset_exit_reason
        if reset_log_level == "warning":
            self.logger.warning(reset_log_message)
        else:
            self.logger.debug(reset_log_message)
        return self._empty_flow_result(ctx.dt)

    def process(
        self, curr_image_grey: np.ndarray, capture_time: float
    ) -> Tuple[
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[float],
    ]:
        """
        Compute optical flow using Lucas-Kanade with fallback prediction.

        Args:
            curr_image_grey: Grayscale input image
            capture_time: Capture timestamp (seconds)

        Returns:
            Tuple of (flow_points, flow_vectors_x, flow_vectors_y, dt)
        """
        self._init_process_timings()
        ctx = ProcessFrameContext(
            curr_image_grey=curr_image_grey, capture_time=capture_time
        )

        # First frame: no optical flow possible
        if self.prev_image is None:
            self.prev_image = ctx.curr_image_grey
            self.prev_image_time = ctx.capture_time
            self._image_shape = ctx.curr_image_grey.shape[:2]
            self._last_kernel_timings["exit_reason"] = "first_frame"
            self._last_kernel_timings["process_end_ns"] = time.time_ns()
            self.logger.warning(
                "No previous image available for optical flow calculation"
            )
            return self._empty_flow_result(0.0)

        # Get features (or detect new ones)
        self._get_or_detect_features(ctx)

        # No corners: try fallback or fail gracefully
        if ctx.corners0 is None or len(ctx.corners0) == 0:
            ctx.dt = self._update_prev_frame(ctx)
            self.feature_tracker.record_failure()
            return self._handle_failure_with_optional_fallback(
                ctx,
                fallback_exit_reason="no_corners_fallback",
                fallback_log_prefix="Using predicted flow",
                reset_exit_reason="no_corners_reset",
                reset_log_message=(
                    "No corners detected and no fallback available"
                ),
                reset_log_level="warning",
            )

        # Lucas-Kanade optical flow
        lk_params = self._lk_params()
        self._run_lk(ctx, lk_params)

        # Update prev_image
        ctx.dt = self._update_prev_frame(ctx)

        # Extract successfully tracked points
        valid_mask = ctx.st.ravel() == 1
        ctx.good_new = ctx.corners1[valid_mask]
        ctx.good_old = ctx.corners0[valid_mask]
        ctx.good_errors = ctx.err[valid_mask]

        # Update tracker
        if len(ctx.good_new) > 0:
            feature_params = self.feature_tracker.get_adaptive_params()
            lk_valid = self._last_kernel_timings.get("lk_valid_count", 0)
            update_stats = self.feature_tracker.update_after_lk(
                ctx.good_new,
                self.prev_image,
                feature_params,
                lk_valid,
            )
            self._last_kernel_timings.update(update_stats)
            self._last_tracking_quality["features_tracked_count"] = int(
                update_stats.get("tracked_after_update_count", len(ctx.good_new))
            )
            self._last_kernel_timings["post_lk_update_end_ns"] = time.time_ns()
        else:
            self.feature_tracker.record_failure()
            return self._handle_failure_with_optional_fallback(
                ctx,
                fallback_exit_reason="track_failed_fallback",
                fallback_log_prefix="Tracking failed, using predicted flow",
                reset_exit_reason="track_failed_reset",
                reset_log_message=(
                    "Failed to track features and no fallback available"
                ),
                reset_log_level="debug",
            )

        # Sanity check
        if (
            ctx.good_new.shape != ctx.good_old.shape
            or ctx.good_new.shape[0] == 0
        ):
            self._last_kernel_timings["exit_reason"] = "invalid_point_shapes"
            self._last_kernel_timings["process_end_ns"] = time.time_ns()
            self.logger.warning(
                f"No valid points tracked: new={ctx.good_new.shape}, "
                f"old={ctx.good_old.shape}, errors={ctx.good_errors.shape}"
            )
            return self._empty_flow_result(ctx.dt)

        # Compute flow vectors
        ctx.flow_vectors = (ctx.good_new - ctx.good_old).reshape(-1, 2)

        if len(ctx.flow_vectors) == 0:
            self._last_kernel_timings["exit_reason"] = "empty_flow_vectors"
            self._last_kernel_timings["process_end_ns"] = time.time_ns()
            self.logger.warning("No points successfully tracked")
            return self._empty_flow_result(ctx.dt)
        self._last_kernel_timings["flow_vectors_count"] = int(
            len(ctx.flow_vectors)
        )
        self._last_tracking_quality["flow_vectors_count"] = int(
            len(ctx.flow_vectors)
        )

        self.logger.debug(
            f"good_new shape={ctx.good_new.shape}, "
            f"good_old shape={ctx.good_old.shape}, "
            f"good_errors shape={ctx.good_errors.shape}, "
            f"flow_vectors shape={ctx.flow_vectors.shape}"
        )

        # Filter outliers and compute weighted average/model fit
        self._last_kernel_timings["filter_start_ns"] = time.time_ns()
        flow_x, flow_y, filter_stats = self._aggregate_flow_vectors(
            ctx.good_old,
            ctx.flow_vectors,
            ctx.good_errors,
        )
        self._last_tracking_quality.update(filter_stats)
        self._last_kernel_timings["filter_end_ns"] = time.time_ns()

        # Apply amplification
        flow_x = flow_x * self.config.amplification_factor
        flow_y = flow_y * self.config.amplification_factor

        # Ensure native Python types for JSON serialization
        flow_x = float(flow_x)
        flow_y = float(flow_y)
        ctx.dt = float(ctx.dt)

        # Log metrics
        original_count = len(ctx.flow_vectors)
        self.logger.debug(
            "Flow: X=%.3f, Y=%.3f, Features=%d, Lifetime=%s, Amplification=%s",
            flow_x,
            flow_y,
            original_count,
            self.feature_tracker.feature_lifetime,
            self.config.amplification_factor,
        )

        # Compute divergence for vertical motion estimation
        if self._image_shape is not None:
            self.divergence = self._compute_flow_divergence(
                ctx.good_old, ctx.flow_vectors, self._image_shape
            )
        else:
            self.divergence = 0.0

        # Store results and history
        self.roll_vector = flow_x
        self.pitch_vector = flow_y
        self.flow_history.add(flow_x, flow_y, ctx.dt)

        # Return flow components
        flow_vectors_x = ctx.flow_vectors[:, 0]
        flow_vectors_y = ctx.flow_vectors[:, 1]

        self._last_kernel_timings["exit_reason"] = "ok"
        self._last_kernel_timings["process_end_ns"] = time.time_ns()
        return ctx.good_new, flow_vectors_x, flow_vectors_y, ctx.dt

    def _resolve_flow_model_type(self) -> str:
        """Resolve active flow aggregation model with safe fallbacks."""
        flow_model_cfg = getattr(self.config, "flow_model", None)
        if flow_model_cfg is None:
            return "legacy_mean"
        if not bool(getattr(flow_model_cfg, "enabled", False)):
            return "legacy_mean"
        model_type = str(getattr(flow_model_cfg, "type", "legacy_mean"))
        return model_type if model_type in ("legacy_mean", "similarity") else "legacy_mean"

    def _build_legacy_eval(
        self, flow_vectors: np.ndarray, good_errors: np.ndarray
    ) -> Dict[str, Any]:
        flow_x, flow_y, stats = self._filter_outliers_and_average(
            flow_vectors, good_errors
        )
        metrics = {
            "model_type": "legacy_mean",
            "a_x": float(flow_x),
            "a_y": float(flow_y),
            "t_x": float(flow_x),
            "t_y": float(flow_y),
            "s": 0.0,
            "omega": 0.0,
            "foe_x": None,
            "foe_y": None,
            "fit_rmse": 0.0,
            "fit_inlier_ratio": float(stats.get("inlier_ratio", 0.0)),
            "mode": "legacy",
            "fallback_used": False,
        }
        return {
            "success": True,
            "flow_x": float(flow_x),
            "flow_y": float(flow_y),
            "stats": {
                **stats,
                "flow_model_type": "legacy_mean",
                "flow_model_rmse": 0.0,
                "flow_model_inlier_ratio": float(
                    stats.get("inlier_ratio", 0.0)
                ),
            },
            "metrics": metrics,
        }

    def _build_similarity_eval(
        self,
        good_old: np.ndarray,
        flow_vectors: np.ndarray,
        good_errors: np.ndarray,
    ) -> Dict[str, Any]:
        fit = self._fit_similarity_model(good_old, flow_vectors, good_errors)
        if not fit["success"]:
            return {"success": False}
        metrics = {
            "model_type": "similarity",
            "a_x": float(fit["t_x"]),
            "a_y": float(fit["t_y"]),
            "t_x": float(fit["t_x"]),
            "t_y": float(fit["t_y"]),
            "s": float(fit["s"]),
            "omega": float(fit["omega"]),
            "foe_x": fit["foe_x"],
            "foe_y": fit["foe_y"],
            "fit_rmse": float(fit["fit_rmse"]),
            "fit_inlier_ratio": float(fit["fit_inlier_ratio"]),
            "mode": str(fit.get("mode", "unknown")),
            "fallback_used": False,
        }
        return {
            "success": True,
            "flow_x": float(fit["t_x"]),
            "flow_y": float(fit["t_y"]),
            "stats": {
                "inlier_count": int(fit["inlier_count"]),
                "inlier_ratio": float(fit["fit_inlier_ratio"]),
                "consistency_score": float(fit["consistency_score"]),
                "flow_spread_std": float(fit["flow_spread_std"]),
                "flow_mean_abs": float(fit["flow_mean_abs"]),
                "flow_model_type": "similarity",
                "flow_model_rmse": float(fit["fit_rmse"]),
                "flow_model_inlier_ratio": float(fit["fit_inlier_ratio"]),
                "flow_model_mode": str(fit.get("mode", "unknown")),
            },
            "metrics": metrics,
        }

    def _evaluate_model(
        self,
        model_type: str,
        good_old: np.ndarray,
        flow_vectors: np.ndarray,
        good_errors: np.ndarray,
    ) -> Dict[str, Any]:
        if model_type == "similarity":
            return self._build_similarity_eval(
                good_old, flow_vectors, good_errors
            )
        return self._build_legacy_eval(flow_vectors, good_errors)

    def _aggregate_flow_vectors(
        self,
        good_old: np.ndarray,
        flow_vectors: np.ndarray,
        good_errors: np.ndarray,
    ) -> Tuple[float, float, Dict[str, Any]]:
        """Aggregate sparse flow vectors via configured model."""
        if self._last_kernel_timings is None:
            self._last_kernel_timings = {}
        self._flow_model_compare_metrics = {
            "legacy_mean": None,
            "similarity": None,
        }
        active_type = self._resolve_flow_model_type()
        active_eval = self._evaluate_model(
            active_type, good_old, flow_vectors, good_errors
        )
        if not active_eval.get("success", False):
            active_eval = self._evaluate_model(
                "legacy_mean", good_old, flow_vectors, good_errors
            )
            active_eval["metrics"]["fallback_used"] = active_type == "similarity"

        self._flow_model_metrics.update(active_eval["metrics"])
        self._last_kernel_timings["flow_model_type"] = str(
            active_eval["metrics"].get("model_type", "legacy_mean")
        )
        self._last_kernel_timings["flow_model_fallback"] = int(
            bool(active_eval["metrics"].get("fallback_used", False))
        )

        compare_cfg = getattr(getattr(self.config, "flow_model", None), "compare", None)
        compare_enabled = bool(getattr(compare_cfg, "enabled", False))
        want_legacy = compare_enabled and bool(
            getattr(compare_cfg, "compute_legacy", False)
        )
        want_similarity = compare_enabled and bool(
            getattr(compare_cfg, "compute_similarity", False)
        )

        active_model_type = str(active_eval["metrics"].get("model_type", "legacy_mean"))
        self._flow_model_compare_metrics[active_model_type] = dict(
            active_eval["metrics"]
        )

        if want_legacy and active_model_type != "legacy_mean":
            legacy_eval = self._evaluate_model(
                "legacy_mean", good_old, flow_vectors, good_errors
            )
            if legacy_eval.get("success", False):
                self._flow_model_compare_metrics["legacy_mean"] = dict(
                    legacy_eval["metrics"]
                )
        if want_similarity and active_model_type != "similarity":
            similarity_eval = self._evaluate_model(
                "similarity", good_old, flow_vectors, good_errors
            )
            if similarity_eval.get("success", False):
                self._flow_model_compare_metrics["similarity"] = dict(
                    similarity_eval["metrics"]
                )

        active_stats = dict(active_eval["stats"])
        active_stats["flow_model_compare_legacy_available"] = int(
            self._flow_model_compare_metrics["legacy_mean"] is not None
        )
        active_stats["flow_model_compare_similarity_available"] = int(
            self._flow_model_compare_metrics["similarity"] is not None
        )
        return (
            float(active_eval["flow_x"]),
            float(active_eval["flow_y"]),
            active_stats,
        )

    def _flow_model_center(self, points: np.ndarray) -> Tuple[float, float]:
        """Return center for model diagnostics and FOE conversion."""
        flow_model_cfg = getattr(self.config, "flow_model", None)
        center_mode = str(
            getattr(flow_model_cfg, "center_mode", "image_center")
        )
        if center_mode not in ("image_center", "principal_point"):
            center_mode = "image_center"
        if self._image_shape is not None:
            h, w = self._image_shape
            # principal_point currently mapped to image center unless
            # calibrated intrinsics are added to config.
            return float(w) / 2.0, float(h) / 2.0
        # Safe fallback if frame size is unknown.
        pts = points.reshape(-1, 2)
        return float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))

    def _predict_similarity_components(
        self,
        points: np.ndarray,
        t_x: float,
        t_y: float,
        s: float,
        foe_x: float,
        foe_y: float,
        omega: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        x = points[:, 0] - foe_x
        y = points[:, 1] - foe_y
        u_pred = t_x + s * x - omega * y
        v_pred = t_y + s * y + omega * x
        return u_pred, v_pred

    def _build_trimmed_mask(
        self, residual_norm: np.ndarray, keep_ratio: float
    ) -> np.ndarray:
        n = int(len(residual_norm))
        if n == 0 or keep_ratio >= 1.0:
            return np.ones((n,), dtype=bool)
        keep_count = int(max(4, np.floor(float(n) * keep_ratio)))
        keep_count = min(keep_count, n)
        if keep_count >= n:
            return np.ones((n,), dtype=bool)
        kth = np.partition(residual_norm, keep_count - 1)[keep_count - 1]
        return residual_norm <= kth

    def _solve_linear_fixed_foe(
        self,
        points: np.ndarray,
        flows: np.ndarray,
        base_weights: np.ndarray,
        foe_x: float,
        foe_y: float,
        robust_enabled: bool,
        robust_iters: int,
        huber_delta: float,
        trim_keep_ratio: float,
        s_prior: Optional[float],
        lambda_s_temporal: float,
        fit_omega: bool,
    ) -> Dict[str, Any]:
        n = int(len(points))
        u = flows[:, 0]
        v = flows[:, 1]
        x = points[:, 0] - foe_x
        y = points[:, 1] - foe_y

        n_params = 4 if fit_omega else 3
        A = np.zeros((2 * n, n_params), dtype=np.float64)
        b = np.zeros((2 * n,), dtype=np.float64)
        A[0::2, 0] = 1.0
        A[1::2, 1] = 1.0
        A[0::2, 2] = x
        A[1::2, 2] = y
        if fit_omega:
            A[0::2, 3] = -y
            A[1::2, 3] = x
        b[0::2] = u
        b[1::2] = v

        point_robust = np.ones((n,), dtype=np.float64)
        trim_mask = np.ones((n,), dtype=bool)
        params = np.zeros((n_params,), dtype=np.float64)

        total_iters = max(1, robust_iters if robust_enabled else 1)
        for _ in range(total_iters):
            point_weights = base_weights * point_robust * trim_mask.astype(
                np.float64
            )
            point_weights = np.clip(point_weights, 1e-6, 1e9)
            w_eq = np.repeat(point_weights, 2)
            sw = np.sqrt(w_eq)
            Aw = A * sw[:, np.newaxis]
            bw = b * sw

            if (
                lambda_s_temporal > 0.0
                and s_prior is not None
                and np.isfinite(s_prior)
            ):
                prior_row = np.zeros((1, n_params), dtype=np.float64)
                prior_row[0, 2] = np.sqrt(lambda_s_temporal)
                Aw = np.vstack([Aw, prior_row])
                bw = np.concatenate(
                    [bw, [np.sqrt(lambda_s_temporal) * float(s_prior)]]
                )

            try:
                params_candidate, _res, rank, _sing = np.linalg.lstsq(
                    Aw, bw, rcond=None
                )
            except np.linalg.LinAlgError:
                return {"success": False}

            if rank < n_params or not np.all(np.isfinite(params_candidate)):
                return {"success": False}
            params = params_candidate

            omega = float(params[3]) if fit_omega else 0.0
            u_pred, v_pred = self._predict_similarity_components(
                points=points,
                t_x=float(params[0]),
                t_y=float(params[1]),
                s=float(params[2]),
                foe_x=foe_x,
                foe_y=foe_y,
                omega=omega,
            )
            res_u = u_pred - u
            res_v = v_pred - v
            res_norm = np.sqrt(res_u * res_u + res_v * res_v)
            trim_mask = self._build_trimmed_mask(res_norm, trim_keep_ratio)

            if not robust_enabled or huber_delta <= 0.0:
                continue
            point_robust = np.ones_like(res_norm)
            hi = res_norm > huber_delta
            point_robust[hi] = huber_delta / (res_norm[hi] + 1e-9)
            point_robust = np.clip(point_robust, 1e-3, 1.0)

        inlier_count = int(np.sum(trim_mask))
        return {
            "success": inlier_count >= max(4, n_params),
            "params": params,
            "trim_mask": trim_mask,
            "point_robust": point_robust,
        }

    def _fit_similarity_model(
        self,
        good_old: np.ndarray,
        flow_vectors: np.ndarray,
        good_errors: np.ndarray,
    ) -> Dict[str, Any]:
        """Fit constrained-FOE similarity model with lightweight refinement."""
        points = good_old.reshape(-1, 2).astype(np.float64, copy=False)
        flows = flow_vectors.reshape(-1, 2).astype(np.float64, copy=False)
        errors = good_errors.ravel().astype(np.float64, copy=False)
        n = int(len(points))

        flow_model_cfg = getattr(self.config, "flow_model", None)
        min_points = int(getattr(flow_model_cfg, "min_points", 8))
        if n < max(4, min_points):
            return {"success": False}

        cx, cy = self._flow_model_center(points)

        base_weights = 1.0 / (errors + 1e-6)
        base_weights = np.clip(base_weights, 1e-3, 1e6)

        robust_cfg = getattr(flow_model_cfg, "robust", None)
        robust_enabled = bool(getattr(robust_cfg, "enabled", True))
        robust_method = str(getattr(robust_cfg, "method", "irls_huber"))
        robust_iters = int(getattr(robust_cfg, "irls_iters", 2))
        huber_delta = float(getattr(robust_cfg, "huber_delta", 1.5))
        trim_keep_ratio = float(getattr(robust_cfg, "trim_keep_ratio", 0.85))

        constrained_cfg = getattr(flow_model_cfg, "constrained_foe", None)
        constrained_enabled = bool(
            getattr(constrained_cfg, "enabled", False)
        )
        lambda_center = float(getattr(constrained_cfg, "lambda_center", 0.02))
        lambda_prev = float(getattr(constrained_cfg, "lambda_prev", 0.08))
        lambda_s_temporal = float(
            getattr(constrained_cfg, "lambda_s_temporal", 0.03)
        )
        max_foe_step_px = float(
            getattr(constrained_cfg, "max_foe_step_px", 15.0)
        )
        gn_iters = int(getattr(constrained_cfg, "gn_iters", 1))

        obs_cfg = getattr(flow_model_cfg, "observability", None)
        s_observable_min = float(getattr(obs_cfg, "s_observable_min", 0.002))
        inlier_ratio_min = float(getattr(obs_cfg, "inlier_ratio_min", 0.35))

        slope_cfg = getattr(flow_model_cfg, "slope", None)
        slope_enabled = bool(getattr(slope_cfg, "enabled", True))
        include_omega = bool(getattr(slope_cfg, "include_omega", True))
        min_inliers_for_omega = int(
            getattr(slope_cfg, "min_inliers_for_omega", 20)
        )

        if robust_method == "none":
            robust_enabled = False

        # Step-1: FOE fixed to center/principal point.
        step1 = self._solve_linear_fixed_foe(
            points=points,
            flows=flows,
            base_weights=base_weights,
            foe_x=float(cx),
            foe_y=float(cy),
            robust_enabled=robust_enabled,
            robust_iters=robust_iters,
            huber_delta=huber_delta,
            trim_keep_ratio=trim_keep_ratio,
            s_prior=self._s_prev,
            lambda_s_temporal=lambda_s_temporal,
            fit_omega=False,
        )
        if not step1.get("success", False):
            return {"success": False}

        params_step1 = step1["params"]
        t_x = float(params_step1[0])
        t_y = float(params_step1[1])
        s = float(params_step1[2])
        omega = 0.0

        trim_mask = step1["trim_mask"]
        u_meas = flows[:, 0]
        v_meas = flows[:, 1]
        u_pred, v_pred = self._predict_similarity_components(
            points=points,
            t_x=t_x,
            t_y=t_y,
            s=s,
            foe_x=float(cx),
            foe_y=float(cy),
            omega=0.0,
        )
        res_u = u_pred - u_meas
        res_v = v_pred - v_meas
        res_norm = np.sqrt(res_u * res_u + res_v * res_v)
        inlier_ratio_step1 = float(np.sum(trim_mask)) / float(n)

        mode = "cruise"
        foe_x = float(cx)
        foe_y = float(cy)

        # Step-2 observability switch: cruise vs descent/transition.
        step2_enabled = bool(
            constrained_enabled
            and gn_iters > 0
            and abs(s) >= s_observable_min
            and inlier_ratio_step1 >= inlier_ratio_min
        )

        if step2_enabled:
            mode = "descent_transition"
            if self._foe_prev is not None:
                foe_x = float(self._foe_prev[0])
                foe_y = float(self._foe_prev[1])

            gn_point_robust = np.ones((n,), dtype=np.float64)
            for _ in range(max(1, gn_iters)):
                u_pred, v_pred = self._predict_similarity_components(
                    points=points,
                    t_x=t_x,
                    t_y=t_y,
                    s=s,
                    foe_x=foe_x,
                    foe_y=foe_y,
                    omega=0.0,
                )
                res_u = u_pred - u_meas
                res_v = v_pred - v_meas
                res_norm = np.sqrt(res_u * res_u + res_v * res_v)
                trim_mask = self._build_trimmed_mask(res_norm, trim_keep_ratio)

                if robust_enabled and huber_delta > 0.0:
                    gn_point_robust = np.ones_like(res_norm)
                    hi = res_norm > huber_delta
                    gn_point_robust[hi] = huber_delta / (res_norm[hi] + 1e-9)
                    gn_point_robust = np.clip(gn_point_robust, 1e-3, 1.0)
                else:
                    gn_point_robust = np.ones_like(res_norm)

                point_weights = (
                    base_weights
                    * gn_point_robust
                    * trim_mask.astype(np.float64)
                )
                point_weights = np.clip(point_weights, 1e-6, 1e9)

                J = np.zeros((2 * n, 5), dtype=np.float64)
                r = np.zeros((2 * n,), dtype=np.float64)
                dx = points[:, 0] - foe_x
                dy = points[:, 1] - foe_y

                J[0::2, 0] = 1.0
                J[1::2, 1] = 1.0
                J[0::2, 2] = dx
                J[1::2, 2] = dy
                J[0::2, 3] = -s
                J[1::2, 4] = -s
                r[0::2] = res_u
                r[1::2] = res_v

                sw = np.sqrt(np.repeat(point_weights, 2))
                Jw = J * sw[:, np.newaxis]
                rw = r * sw

                extra_rows = []
                extra_rhs = []
                if lambda_center > 0.0:
                    row_fx = np.array([0.0, 0.0, 0.0, np.sqrt(lambda_center), 0.0])
                    row_fy = np.array([0.0, 0.0, 0.0, 0.0, np.sqrt(lambda_center)])
                    extra_rows.extend([row_fx, row_fy])
                    extra_rhs.extend(
                        [
                            -np.sqrt(lambda_center) * (foe_x - cx),
                            -np.sqrt(lambda_center) * (foe_y - cy),
                        ]
                    )
                if lambda_prev > 0.0 and self._foe_prev is not None:
                    pfx, pfy = self._foe_prev
                    row_fx = np.array([0.0, 0.0, 0.0, np.sqrt(lambda_prev), 0.0])
                    row_fy = np.array([0.0, 0.0, 0.0, 0.0, np.sqrt(lambda_prev)])
                    extra_rows.extend([row_fx, row_fy])
                    extra_rhs.extend(
                        [
                            -np.sqrt(lambda_prev) * (foe_x - float(pfx)),
                            -np.sqrt(lambda_prev) * (foe_y - float(pfy)),
                        ]
                    )
                if (
                    lambda_s_temporal > 0.0
                    and self._s_prev is not None
                    and np.isfinite(self._s_prev)
                ):
                    row_s = np.array(
                        [0.0, 0.0, np.sqrt(lambda_s_temporal), 0.0, 0.0]
                    )
                    extra_rows.append(row_s)
                    extra_rhs.append(
                        -np.sqrt(lambda_s_temporal) * (s - float(self._s_prev))
                    )

                if extra_rows:
                    Jw = np.vstack([Jw, np.asarray(extra_rows, dtype=np.float64)])
                    rw = np.concatenate([rw, np.asarray(extra_rhs, dtype=np.float64)])

                try:
                    delta, _res, rank, _sing = np.linalg.lstsq(
                        Jw, -rw, rcond=None
                    )
                except np.linalg.LinAlgError:
                    break
                if rank < 5 or not np.all(np.isfinite(delta)):
                    break

                d_foe = np.array([delta[3], delta[4]], dtype=np.float64)
                d_foe_norm = float(np.linalg.norm(d_foe))
                if max_foe_step_px > 0.0 and d_foe_norm > max_foe_step_px:
                    d_foe *= max_foe_step_px / (d_foe_norm + 1e-9)
                    delta[3] = d_foe[0]
                    delta[4] = d_foe[1]

                t_x += float(delta[0])
                t_y += float(delta[1])
                s += float(delta[2])
                foe_x += float(delta[3])
                foe_y += float(delta[4])
        else:
            # Cruise mode: keep FOE frozen to previous estimate if available.
            if constrained_enabled and self._foe_prev is not None:
                foe_x = float(self._foe_prev[0])
                foe_y = float(self._foe_prev[1])
                cruise_refit = self._solve_linear_fixed_foe(
                    points=points,
                    flows=flows,
                    base_weights=base_weights,
                    foe_x=foe_x,
                    foe_y=foe_y,
                    robust_enabled=robust_enabled,
                    robust_iters=robust_iters,
                    huber_delta=huber_delta,
                    trim_keep_ratio=trim_keep_ratio,
                    s_prior=self._s_prev,
                    lambda_s_temporal=lambda_s_temporal,
                    fit_omega=False,
                )
                if cruise_refit.get("success", False):
                    params_cruise = cruise_refit["params"]
                    t_x = float(params_cruise[0])
                    t_y = float(params_cruise[1])
                    s = float(params_cruise[2])

        # Optional lightweight slope correction (omega) with fixed FOE.
        if slope_enabled and include_omega:
            omega_refit = self._solve_linear_fixed_foe(
                points=points,
                flows=flows,
                base_weights=base_weights,
                foe_x=foe_x,
                foe_y=foe_y,
                robust_enabled=robust_enabled,
                robust_iters=max(1, robust_iters - 1),
                huber_delta=huber_delta,
                trim_keep_ratio=trim_keep_ratio,
                s_prior=s,
                lambda_s_temporal=lambda_s_temporal,
                fit_omega=True,
            )
            if omega_refit.get("success", False):
                inliers_omega = int(np.sum(omega_refit["trim_mask"]))
                if inliers_omega >= min_inliers_for_omega:
                    params_omega = omega_refit["params"]
                    t_x = float(params_omega[0])
                    t_y = float(params_omega[1])
                    s = float(params_omega[2])
                    omega = float(params_omega[3])

        u_pred, v_pred = self._predict_similarity_components(
            points=points,
            t_x=t_x,
            t_y=t_y,
            s=s,
            foe_x=foe_x,
            foe_y=foe_y,
            omega=omega,
        )
        res_u = u_pred - u_meas
        res_v = v_pred - v_meas
        res_norm = np.sqrt(res_u * res_u + res_v * res_v)
        trim_mask = self._build_trimmed_mask(res_norm, trim_keep_ratio)
        fit_rmse = float(np.sqrt(np.mean((res_norm[trim_mask]) ** 2)))
        inlier_mask = trim_mask & (res_norm <= max(huber_delta, 1e-6))
        inlier_count = int(np.sum(inlier_mask))
        fit_inlier_ratio = float(inlier_count) / float(n) if n > 0 else 0.0

        flow_spread_std = float(np.std(res_norm[trim_mask]))
        flow_mean_abs = float(np.sqrt(t_x * t_x + t_y * t_y))
        consistency_score = 1.0 - (flow_spread_std / (flow_mean_abs + 1e-3))
        consistency_score = float(np.clip(consistency_score, 0.0, 1.0))

        if constrained_enabled:
            self._foe_prev = (float(foe_x), float(foe_y))
            self._s_prev = float(s)

        a_x = float(t_x - s * foe_x)
        a_y = float(t_y - s * foe_y)

        return {
            "success": True,
            "t_x": float(t_x),
            "t_y": float(t_y),
            "a_x": a_x,
            "a_y": a_y,
            "s": float(s),
            "omega": float(omega),
            "foe_x": float(foe_x),
            "foe_y": float(foe_y),
            "fit_rmse": fit_rmse,
            "fit_inlier_ratio": fit_inlier_ratio,
            "inlier_count": inlier_count,
            "consistency_score": consistency_score,
            "flow_spread_std": flow_spread_std,
            "flow_mean_abs": flow_mean_abs,
            "mode": mode,
        }

    def _filter_outliers_and_average(
        self, flow_vectors: np.ndarray, good_errors: np.ndarray
    ) -> Tuple[float, float, Dict[str, Any]]:
        """Filter outliers using MAD and compute weighted average."""
        weights = 1.0 / (good_errors.ravel() + 1e-6)

        flow_x_vals = flow_vectors[:, 0]
        flow_y_vals = flow_vectors[:, 1]

        # Calculate median and MAD
        median_x = np.median(flow_x_vals)
        median_y = np.median(flow_y_vals)
        mad_x = np.median(np.abs(flow_x_vals - median_x))
        mad_y = np.median(np.abs(flow_y_vals - median_y))

        # Filter outliers
        valid_x = (
            np.abs(flow_x_vals - median_x)
            <= self.config.outlier_threshold * mad_x
        )
        valid_y = (
            np.abs(flow_y_vals - median_y)
            <= self.config.outlier_threshold * mad_y
        )
        valid_points = valid_x & valid_y

        if np.sum(valid_points) > 0:
            filtered_flow_x = flow_x_vals[valid_points]
            filtered_flow_y = flow_y_vals[valid_points]
            filtered_weights = weights[valid_points]
            inlier_count = int(np.sum(valid_points))

            flow_x = np.average(filtered_flow_x, weights=filtered_weights)
            flow_y = np.average(filtered_flow_y, weights=filtered_weights)
            flow_spread_std = float(
                np.sqrt(np.var(filtered_flow_x) + np.var(filtered_flow_y))
            )
            flow_mean_abs = float(np.sqrt(flow_x * flow_x + flow_y * flow_y))
        else:
            flow_x = median_x
            flow_y = median_y
            inlier_count = 0
            flow_spread_std = 0.0
            flow_mean_abs = float(np.sqrt(flow_x * flow_x + flow_y * flow_y))

        total_count = int(len(flow_vectors))
        inlier_ratio = (
            float(inlier_count) / float(total_count)
            if total_count > 0
            else 0.0
        )
        # Чем меньше разброс относительно амплитуды среднего вектора,
        # тем выше консистентность.
        consistency_score = 1.0 - (flow_spread_std / (flow_mean_abs + 1e-3))
        consistency_score = float(np.clip(consistency_score, 0.0, 1.0))

        return (
            flow_x,
            flow_y,
            {
                "inlier_count": int(inlier_count),
                "inlier_ratio": inlier_ratio,
                "consistency_score": consistency_score,
                "flow_spread_std": flow_spread_std,
                "flow_mean_abs": flow_mean_abs,
            },
        )

    def _compute_flow_divergence(
        self,
        good_old: np.ndarray,
        flow_vectors: np.ndarray,
        image_shape: Tuple[int, int],
    ) -> float:
        """Compute flow field divergence for vertical motion estimation.

        Divergence is estimated via radial component of flow vectors relative
        to the image center. Positive divergence indicates downward motion
        (expansion), negative indicates upward motion (contraction).

        Args:
            good_old: Point positions (N, 2) in pixels.
            flow_vectors: Flow vectors (N, 2) in pixels.
            image_shape: Image dimensions (height, width).

        Returns:
            Estimated divergence value (1/frame).
        """
        if len(good_old) < 3:
            return 0.0

        h, w = image_shape
        cx, cy = w / 2.0, h / 2.0

        # Reshape points to (N, 2) if needed
        points = good_old.reshape(-1, 2)
        flows = flow_vectors.reshape(-1, 2)

        # Radial vectors from center to each point
        radial = points - np.array([cx, cy])
        distances = np.linalg.norm(radial, axis=1)

        # Filter points too close to center (avoid division instability)
        min_dist = min(w, h) * 0.05  # 5% of smaller dimension
        valid = distances > min_dist

        if np.sum(valid) < 3:
            return 0.0

        radial_valid = radial[valid]
        distances_valid = distances[valid]
        flows_valid = flows[valid]

        # Normalized radial directions
        radial_norm = radial_valid / distances_valid[:, np.newaxis]

        # Project flow onto radial direction
        radial_flow = np.sum(flows_valid * radial_norm, axis=1)

        # Divergence estimate: radial_flow / distance
        div_per_point = radial_flow / distances_valid

        # MAD-based outlier filtering
        median_div = np.median(div_per_point)
        mad_div = np.median(np.abs(div_per_point - median_div))

        if mad_div > 1e-9:
            valid_div = (
                np.abs(div_per_point - median_div)
                <= self.config.outlier_threshold * mad_div
            )
            if np.sum(valid_div) > 0:
                return float(np.mean(div_per_point[valid_div]))

        return float(median_div)

    def reset_state(self):
        """
        Reset roll, pitch and divergence vectors (used on SUSPEND command).
        """
        self.roll_vector = 0.0
        self.pitch_vector = 0.0
        self.divergence = 0.0
        self._flow_model_metrics = {
            "model_type": "legacy_mean",
            "a_x": 0.0,
            "a_y": 0.0,
            "t_x": 0.0,
            "t_y": 0.0,
            "s": 0.0,
            "omega": 0.0,
            "foe_x": None,
            "foe_y": None,
            "fit_rmse": 0.0,
            "fit_inlier_ratio": 0.0,
            "mode": "legacy",
            "fallback_used": False,
        }
        self._flow_model_compare_metrics = {
            "legacy_mean": None,
            "similarity": None,
        }
        self._foe_prev = None
        self._s_prev = None

    def reset_feature_tracking(self):
        """Full reset: features, history, failures."""
        self.feature_tracker.reset()
        self.flow_history.clear()
        self.logger.info(
            "Feature tracking reset, will search for new features"
        )

    def get_roll_vector(self) -> float:
        return self.roll_vector

    def get_pitch_vector(self) -> float:
        return self.pitch_vector

    def get_divergence(self) -> float:
        """Get last computed flow divergence (vertical motion estimate)."""
        return self.divergence

    def get_flow_model_metrics(self) -> Dict[str, Any]:
        """Get last fitted flow-model diagnostics."""
        return dict(self._flow_model_metrics)

    def get_flow_model_compare_metrics(self) -> Dict[str, Any]:
        """Get last shadow/parallel model diagnostics."""
        out: Dict[str, Any] = {}
        for key, value in self._flow_model_compare_metrics.items():
            out[key] = dict(value) if isinstance(value, dict) else None
        return out

    def set_amplification_factor(self, factor: float):
        """Set flow amplification factor."""
        self.config.amplification_factor = factor
        self.logger.info(f"Amplification factor set to: {factor}")

    def get_amplification_factor(self) -> float:
        return self.config.amplification_factor

    def set_outlier_threshold(self, threshold: float):
        """Set MAD-based outlier filtering threshold."""
        self.config.outlier_threshold = threshold
        self.logger.info(f"Outlier threshold set to: {threshold}")

    def get_outlier_threshold(self) -> float:
        return self.config.outlier_threshold

    def set_feature_tracking_params(
        self,
        max_lifetime: int = 30,
        min_threshold: int = 10,
        search_interval: int = 5,
    ):
        """Set feature tracking parameters."""
        self.config.tracking.min_features_threshold = min_threshold
        self.config.tracking.search_interval = search_interval
        self.logger.info(
            f"Feature tracking params: min_threshold={min_threshold}, "
            f"search_interval={search_interval}"
        )

    def get_feature_tracking_params(self) -> dict:
        """Get current feature tracking parameters."""
        return {
            "min_threshold": self.config.tracking.min_features_threshold,
            "search_interval": self.config.tracking.search_interval,
            "current_lifetime": self.feature_tracker.feature_lifetime,
            "tracked_features_count": (
                self.feature_tracker.tracked_features_count
            ),
        }

    def set_fallback_params(
        self,
        max_consecutive_failures: int = 5,
        max_history_size: int = 10,
        recovery_frames: int = 3,
    ):
        """Set fallback/recovery parameters."""
        self.config.fallback.max_consecutive_failures = (
            max_consecutive_failures
        )
        self.config.fallback.max_history_size = max_history_size
        self.config.fallback.recovery_frames = recovery_frames
        self.flow_history.max_size = max_history_size
        self.logger.info(
            f"Fallback params: max_failures={max_consecutive_failures}, "
            f"history_size={max_history_size}, "
            f"recovery_frames={recovery_frames}"
        )

    def get_fallback_status(self) -> dict:
        """Get current fallback status."""
        return {
            "consecutive_failures": self.feature_tracker.consecutive_failures,
            "max_consecutive_failures": (
                self.config.fallback.max_consecutive_failures
            ),
            "history_size": len(self.flow_history),
            "max_history_size": self.config.fallback.max_history_size,
            "recovery_counter": self.feature_tracker.feature_recovery_counter,
            "recovery_frames": self.config.fallback.recovery_frames,
            "can_use_fallback": self.feature_tracker.should_use_fallback(
                len(self.flow_history)
            ),
        }

    def set_feature_detection_params(
        self,
        base_max_corners: int = 100,
        base_quality_level: float = 0.05,
        base_min_distance: int = 15,
        base_block_size: int = 9,
    ):
        """Set feature detection parameters."""
        self.config.feature_detection.max_corners = base_max_corners
        self.config.feature_detection.quality_level = base_quality_level
        self.config.feature_detection.min_distance = base_min_distance
        self.config.feature_detection.block_size = base_block_size
        self.logger.info(
            f"Feature detection params: maxCorners={base_max_corners}, "
            f"qualityLevel={base_quality_level}, "
            f"minDistance={base_min_distance}, "
            f"blockSize={base_block_size}"
        )

    def get_feature_detection_params(self) -> dict:
        """Get current feature detection parameters."""
        return {
            "base_max_corners": self.config.feature_detection.max_corners,
            "base_quality_level": self.config.feature_detection.quality_level,
            "base_min_distance": self.config.feature_detection.min_distance,
            "base_block_size": self.config.feature_detection.block_size,
        }

    def get_last_kernel_timings(self) -> Optional[dict]:
        """Возвращает словарь меток времени по этапам ядра за последний вызов
        (pre_process + process). Ключи: pre_process_start_ns,
        pre_process_end_ns, process_start_ns, get_features_end_ns, lk_end_ns,
        filter_end_ns, process_end_ns. None если замеры не собирались."""
        return self._last_kernel_timings

    def get_last_tracking_quality(self) -> Optional[Dict[str, Any]]:
        """Возвращает метрики трекинга/инлаеров за последний кадр."""
        return self._last_tracking_quality

    def get_flow_points(self) -> List[dict]:
        pass

    def get_stabilized_frame(self) -> Optional[np.ndarray]:
        pass

    async def wait_started(self, timeout: float = 10.0):
        pass
