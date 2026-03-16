import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from GDCOpticalSensors.core.logger import get_logger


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

    def get_adaptive_params(self) -> dict:
        """Return feature detection params based on consecutive failures."""
        if self.consecutive_failures == 0:
            return self.base_feature_params
        elif self.consecutive_failures <= 2:
            return self.relaxed_feature_params
        else:
            # Emergency mode: most aggressive parameters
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

    def get_or_detect(self, prev_image: np.ndarray) -> Optional[np.ndarray]:
        """Get existing features or detect new ones."""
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
            return corners
        else:
            corners = self.tracked_features
            self.feature_lifetime += 1
            return corners

    def update_after_lk(
        self,
        good_new: np.ndarray,
        prev_image: np.ndarray,
        feature_params: dict,
    ):
        """Update tracked features after successful LK tracking and perform
        top-up."""
        if len(good_new) > 0:
            self.tracked_features = good_new.reshape(-1, 1, 2)
            self.logger.debug(
                f"Updated tracked features: {len(good_new)} features"
            )
            self.consecutive_failures = 0
            self.feature_recovery_counter = 0

            # Feature top-up: add new features if count is below threshold
            if (
                self.feature_tracking_config.topup_enabled
                and len(self.tracked_features)
                < self.feature_tracking_config.topup_min_count
            ):
                need = self.feature_tracking_config.topup_target_count - len(
                    self.tracked_features
                )
                add_max = int(
                    min(
                        self.feature_tracking_config.topup_max_add,
                        max(0, need),
                    )
                )
                if add_max > 0:
                    new_pts = self._topup_features(
                        prev_image,
                        self.tracked_features,
                        feature_params,
                        add_max,
                    )
                    if new_pts is not None and len(new_pts) > 0:
                        self.tracked_features = np.vstack(
                            [self.tracked_features, new_pts]
                        )
                        self.logger.debug(
                            f"Top-up features: +{len(new_pts)}, "
                            f"total={len(self.tracked_features)}"
                        )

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

    def _topup_features(
        self,
        image_grey: np.ndarray,
        existing_points: Optional[np.ndarray],
        feature_params: dict,
        add_max: int,
    ) -> Optional[np.ndarray]:
        """Detect new points and avoid duplicates around existing ones."""
        if add_max <= 0:
            return None

        h, w = image_grey.shape[:2]
        mask = np.full((h, w), 255, dtype=np.uint8)

        if existing_points is not None and len(existing_points) > 0:
            pts = existing_points.reshape(-1, 2)
            r = int(
                max(
                    2,
                    self.feature_tracking_config.topup_min_distance_px,
                    int(feature_params.get("minDistance", 10)),
                )
            )
            for x, y in pts:
                cv2.circle(mask, (int(x), int(y)), r, 0, -1)

        params = dict(feature_params)
        params["maxCorners"] = int(
            min(int(params.get("maxCorners", add_max)), add_max)
        )
        new_pts = cv2.goodFeaturesToTrack(image_grey, mask=mask, **params)
        return new_pts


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

        # Helpers
        self.flow_history = FlowHistory(
            max_size=config.fallback.max_history_size
        )
        self.feature_tracker = FeatureTracker(
            config.feature_detection, config.tracking, config.fallback
        )

    def pre_process(self, curr_image_grey: np.ndarray) -> np.ndarray:
        """Apply Gaussian blur preprocessing."""
        return cv2.GaussianBlur(
            curr_image_grey, self.config.gaussian_blur_kernel, 0
        )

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
        # First frame: no optical flow possible
        if self.prev_image is None:
            self.prev_image = curr_image_grey
            self.prev_image_time = capture_time
            self.logger.warning(
                "No previous image available for optical flow calculation"
            )
            return np.array([]), np.array([]), np.array([]), 0.0

        # Get features (or detect new ones)
        corners0 = self.feature_tracker.get_or_detect(self.prev_image)

        # No corners: try fallback or fail gracefully
        if corners0 is None or len(corners0) == 0:
            dt = capture_time - self.prev_image_time
            self.prev_image = curr_image_grey
            self.prev_image_time = capture_time
            self.feature_tracker.record_failure()

            if self.feature_tracker.should_use_fallback(
                len(self.flow_history)
            ):
                predicted_x, predicted_y = self.flow_history.predict(dt)
                self.logger.debug(
                    "Using predicted flow: x=%.3f, y=%.3f",
                    predicted_x,
                    predicted_y,
                )
                self.roll_vector = predicted_x
                self.pitch_vector = predicted_y
                return np.array([]), np.array([]), np.array([]), dt
            else:
                self.feature_tracker.reset()
                self.logger.warning(
                    "No corners detected and no fallback available"
                )
                return np.array([]), np.array([]), np.array([]), dt

        # Compute Lucas-Kanade optical flow
        lk_config = self.config.lk
        criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            lk_config.max_iterations,
            lk_config.epsilon,
        )
        lk_params = dict(
            winSize=lk_config.win_size,
            maxLevel=lk_config.max_level,
            criteria=criteria,
        )

        corners1, st, err = cv2.calcOpticalFlowPyrLK(
            self.prev_image, curr_image_grey, corners0, None, **lk_params
        )

        # Retry if too few points were tracked
        if np.sum(st) < 10:
            corners1, st, err = cv2.calcOpticalFlowPyrLK(
                self.prev_image, curr_image_grey, corners0, None, **lk_params
            )

        # Optional: reverse flow validation
        if self.config.rev_flow_enabled:
            valid_indices = st.ravel() == 1
            if np.sum(valid_indices) > 0:
                valid_corners1 = corners1[valid_indices]
                valid_corners0 = corners0[valid_indices]

                rev_corners1, stRev, errRev = cv2.calcOpticalFlowPyrLK(
                    curr_image_grey,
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

                st[valid_indices][:min_length] = new_status.reshape(-1, 1)

        # Update prev_image
        dt = capture_time - self.prev_image_time
        self.prev_image = curr_image_grey
        self.prev_image_time = capture_time

        # Extract successfully tracked points
        good_new = corners1[st.ravel() == 1]
        good_old = corners0[st.ravel() == 1]
        good_errors = err[st.ravel() == 1]

        # Update tracker
        if len(good_new) > 0:
            feature_params = self.feature_tracker.get_adaptive_params()
            self.feature_tracker.update_after_lk(
                good_new, self.prev_image, feature_params
            )
        else:
            self.feature_tracker.record_failure()
            if self.feature_tracker.should_use_fallback(
                len(self.flow_history)
            ):
                predicted_x, predicted_y = self.flow_history.predict(dt)
                self.logger.debug(
                    "Tracking failed, using predicted flow: x=%.3f, y=%.3f",
                    predicted_x,
                    predicted_y,
                )
                self.roll_vector = predicted_x
                self.pitch_vector = predicted_y
                return np.array([]), np.array([]), np.array([]), dt
            else:
                self.feature_tracker.reset()
                self.logger.debug(
                    "Failed to track features and no fallback available"
                )
                return np.array([]), np.array([]), np.array([]), dt

        # Sanity check
        if good_new.shape != good_old.shape or good_new.shape[0] == 0:
            self.logger.warning(
                f"No valid points tracked: new={good_new.shape}, "
                f"old={good_old.shape}, errors={good_errors.shape}"
            )
            return np.array([]), np.array([]), np.array([]), dt

        # Compute flow vectors
        flow_vectors = (good_new - good_old).reshape(-1, 2)

        if len(flow_vectors) == 0:
            self.logger.warning("No points successfully tracked")
            return np.array([]), np.array([]), np.array([]), dt

        self.logger.debug(
            f"good_new shape={good_new.shape}, "
            f"good_old shape={good_old.shape}, "
            f"good_errors shape={good_errors.shape}, "
            f"flow_vectors shape={flow_vectors.shape}"
        )

        # Filter outliers and compute weighted average
        flow_x, flow_y = self._filter_outliers_and_average(
            flow_vectors, good_errors
        )

        # Apply amplification
        flow_x = flow_x * self.config.amplification_factor
        flow_y = flow_y * self.config.amplification_factor

        # Ensure native Python types for JSON serialization
        flow_x = float(flow_x)
        flow_y = float(flow_y)
        dt = float(dt)

        # Log metrics
        original_count = len(flow_vectors)
        self.logger.debug(
            "Flow: X=%.3f, Y=%.3f, Features=%d, Lifetime=%s, Amplification=%s",
            flow_x,
            flow_y,
            original_count,
            self.feature_tracker.feature_lifetime,
            self.config.amplification_factor,
        )

        # Store results and history
        self.roll_vector = flow_x
        self.pitch_vector = flow_y
        self.flow_history.add(flow_x, flow_y, dt)

        # Return flow components
        flow_vectors_x = flow_vectors[:, 0]
        flow_vectors_y = flow_vectors[:, 1]

        return good_new, flow_vectors_x, flow_vectors_y, dt

    def _filter_outliers_and_average(
        self, flow_vectors: np.ndarray, good_errors: np.ndarray
    ) -> Tuple[float, float]:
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

            flow_x = np.average(filtered_flow_x, weights=filtered_weights)
            flow_y = np.average(filtered_flow_y, weights=filtered_weights)
        else:
            flow_x = median_x
            flow_y = median_y

        return flow_x, flow_y

    def reset_state(self):
        """Reset roll and pitch vectors only (used on SUSPEND command)."""
        self.roll_vector = 0.0
        self.pitch_vector = 0.0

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

    def get_flow_points(self) -> List[dict]:
        pass

    def get_stabilized_frame(self) -> Optional[np.ndarray]:
        pass

    async def wait_started(self, timeout: float = 10.0):
        pass
