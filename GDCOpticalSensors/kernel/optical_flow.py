import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from GDCOpticalSensors.core.logger import get_logger


class OpticalFlow:
    def __init__(self):
        self._gaussian_blur_kernel = (3, 3)

        self.scale_factor = 1.0
        self.crop_factor = 1.0

        # Коэффициент усиления для увеличения амплитуды
        self.amplification_factor = 1.0

        # Параметры фильтрации выбросов
        self.outlier_threshold = 2.5

        self.prev_image = None
        self.prev_image_time = None

        self.roll_vector = 0.0
        self.pitch_vector = 0.0

        self.rev_flow_enabled = True

        # Переменные для стабильного трекинга features
        self.tracked_features = None  # Текущие отслеживаемые features
        self.feature_lifetime = 0  # Счетчик кадров для текущих features
        self.max_feature_lifetime = (
            60 * 20
        )  # Максимальное время жизни features (кадры)
        self.min_features_threshold = (
            10  # Минимум features для продолжения трекинга
        )
        self.feature_search_interval = (
            60  # Интервал поиска новых features (кадры)
        )

        self.logger = get_logger("OpticalFlow")

    def pre_process(self, curr_image_grey):
        return cv2.GaussianBlur(curr_image_grey, self._gaussian_blur_kernel, 0)

    def process(self, curr_image_grey, capture_time) -> Tuple[
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[float],
    ]:
        start_time = time.perf_counter()

        # OPTIMIZATION 1: Use center crop to reduce processing area
        # Use center 60% of the image for better performance
        h, w = curr_image_grey.shape
        crop_h = int(h * self.crop_factor)
        crop_w = int(w * self.crop_factor)
        start_y = (h - crop_h) // 2
        start_x = (w - crop_w) // 2
        curr_image_grey = curr_image_grey[
            start_y : start_y + crop_h,
            start_x : start_x + crop_w,
        ]

        # OPTIMIZATION 2: Reduce image resolution by 50% for faster processing
        curr_image_grey = cv2.resize(
            curr_image_grey,
            None,
            fx=self.scale_factor,
            fy=self.scale_factor,
            interpolation=cv2.INTER_LINEAR,
        )

        # if no previous image, backup current image to previous and return
        # failure
        if self.prev_image is None:
            # backup current image to previous
            self.prev_image = curr_image_grey
            self.prev_image_time = capture_time

            # log and return failure
            self.logger.warning(
                "No previous image available for optical flow calculation"
            )
            return None, None, None, None

        # OPTIMIZATION 3: Improve feature detection for stable tracking
        # Reduced number of features but higher quality for less noise
        feature_params = dict(
            maxCorners=50,  # Уменьшено с 100 для стабильности
            qualityLevel=0.1,  # Увеличено с 0.05 для лучшего качества features
            minDistance=20,  # Увеличено с 5 для лучшего распределения
            blockSize=15,
        )  # Увеличено с 7 для более стабильных features

        # OPTIMIZATION 4: Optimize Lucas-Kanade parameters for stable tracking
        # Balanced winSize for stability and accuracy
        criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            25,
            0.03,
        )  # Сбалансированные параметры
        lk_params = dict(
            winSize=(25, 25), maxLevel=2, criteria=criteria
        )  # Оптимальный размер окна для стабильности

        # Detect corners in the previous image (only when needed)
        corner_start = time.perf_counter()

        # Определяем, нужно ли искать новые features
        if self.tracked_features is None:
            need_new_features = True
        elif self.feature_lifetime >= self.max_feature_lifetime:
            need_new_features = True
        elif (
            self.feature_lifetime % self.feature_search_interval == 0
            and len(self.tracked_features) < self.min_features_threshold
        ):
            need_new_features = True
        else:
            need_new_features = False

        if need_new_features:
            # Ищем новые features
            corners0 = cv2.goodFeaturesToTrack(
                self.prev_image,
                mask=None,
                **feature_params,
            )
            self.tracked_features = corners0
            self.feature_lifetime = 0
            self.logger.debug(
                "Searching for new features, "
                f"found: {len(corners0) if corners0 is not None else 0}"
            )
        else:
            # Используем существующие features
            corners0 = self.tracked_features
            self.feature_lifetime += 1

        corner_time = time.perf_counter() - corner_start

        # If no corners detected, return failure
        if corners0 is None or len(corners0) == 0:
            # backup current image so it can be used on next iteration
            dt = capture_time - self.prev_image_time
            self.prev_image = curr_image_grey
            self.prev_image_time = capture_time
            # Сбрасываем tracked_features если нет corners
            self.tracked_features = None
            self.feature_lifetime = 0
            self.logger.warning("No corners detected in the previous image")
            return None, None, None, dt

        # Calculate optical flow using Lucas-Kanade method
        lk_start = time.perf_counter()
        corners1, st, err = cv2.calcOpticalFlowPyrLK(
            self.prev_image,
            curr_image_grey,
            corners0,
            None,
            **lk_params,
        )
        lk_time = time.perf_counter() - lk_start

        # OPTIMIZATION 5: Increase retry threshold for better quality
        # Try again if less than 15 points were tracked (increased from 8)
        if np.sum(st) < 15:
            # Use faster parameters for retry
            retry_start = time.perf_counter()
            corners1, st, err = cv2.calcOpticalFlowPyrLK(
                self.prev_image,
                curr_image_grey,
                corners0,
                None,
                **lk_params,
                # winSize=(12, 12),
                # maxLevel=1,
            )
            lk_time += time.perf_counter() - retry_start

        if self.rev_flow_enabled:
            # Use optimized parameters for reverse flow check
            # Only use valid points from forward flow for reverse check
            valid_indices = st.ravel() == 1
            if np.sum(valid_indices) > 0:
                valid_corners1 = corners1[valid_indices]
                valid_corners0 = corners0[valid_indices]

                rev_corners1, stRev, errRev = cv2.calcOpticalFlowPyrLK(
                    curr_image_grey,
                    self.prev_image,
                    valid_corners1,
                    valid_corners0,
                    # winSize=(12, 12),
                    # maxLevel=1,
                    # criteria=criteria,
                    **lk_params,
                )

                dist = np.linalg.norm(valid_corners0 - rev_corners1, axis=1)
                # Update status for valid points only
                # Ensure all arrays have compatible shapes for boolean
                # operations
                stRev_flat = stRev.ravel()
                dist_flat = dist.ravel() if dist.ndim > 1 else dist
                st_valid_flat = st[valid_indices].ravel()

                # Make sure all arrays have the same length
                min_length = min(
                    len(st_valid_flat), len(stRev_flat), len(dist_flat)
                )

                # Perform boolean operations on flattened arrays
                # Более строгий порог для reverse flow check для стабильности
                new_status = (
                    st_valid_flat[:min_length]
                    & (stRev_flat[:min_length] == 1)
                    & (dist_flat[:min_length] <= 0.3)
                )

                # Update the original status array
                st[valid_indices][:min_length] = new_status.reshape(-1, 1)

        # Use of previous image complete, backup current image to previous
        dt = capture_time - self.prev_image_time
        self.prev_image = curr_image_grey
        self.prev_image_time = capture_time

        # Calculate flow vectors for all tracked points
        good_new = corners1[st.ravel() == 1]
        good_old = corners0[st.ravel() == 1]
        good_errors = err[st.ravel() == 1]

        # Обновляем tracked_features для следующего кадра
        if len(good_new) > 0:
            self.tracked_features = good_new.reshape(-1, 1, 2)
            self.logger.debug(
                f"Updated tracked features: {len(good_new)} features"
            )
        else:
            # Если не удалось отследить features, сбрасываем
            self.tracked_features = None
            self.feature_lifetime = 0
            self.logger.debug(
                "Failed to track features, will search for new ones"
            )
            return None, None, None, dt

        # Sanity check shapes and handle empty arrays properly
        if good_new.shape != good_old.shape or good_new.shape[0] == 0:
            self.logger.warning(
                "No valid points tracked, shapes - new:{0}, "
                "old: {1}, errors: {2}".format(
                    good_new.shape,
                    good_old.shape,
                    good_errors.shape,
                )
            )
            return None, None, None, dt

        # Compute flow vectors and reshape to (N, 2)
        flow_vectors = (good_new - good_old).reshape(-1, 2)

        pass

        # print out shape of flow vectors
        self.logger.debug(
            "good_new shape: {0}, "
            "good_old shape: {1}, "
            "good_errors shape: {2}, "
            "flow_vectors shape: {3}".format(
                good_new.shape,
                good_old.shape,
                good_errors.shape,
                flow_vectors.shape,
            )
        )

        # Check if any points were successfully tracked
        if len(flow_vectors) == 0:
            self.logger.warning("No points successfully tracked")
            return None, None, None, None

        # Calculate weighted average flow rates in x and y axis with outlier
        # filtering.
        # Use inverse of error as weights (lower error = higher weight)
        # Add small epsilon to avoid division by zero
        weights = 1.0 / (good_errors.ravel() + 1e-6)

        if len(flow_vectors) > 0:
            # Filter outliers using median absolute deviation (MAD)
            flow_x_vals = flow_vectors[:, 0]
            flow_y_vals = flow_vectors[:, 1]

            # Calculate median and MAD for outlier detection
            median_x = np.median(flow_x_vals)
            median_y = np.median(flow_y_vals)
            mad_x = np.median(np.abs(flow_x_vals - median_x))
            mad_y = np.median(np.abs(flow_y_vals - median_y))

            # Filter outliers (points beyond threshold * MAD from median)
            valid_x = (
                np.abs(flow_x_vals - median_x)
                <= self.outlier_threshold * mad_x
            )
            valid_y = (
                np.abs(flow_y_vals - median_y)
                <= self.outlier_threshold * mad_y
            )
            valid_points = valid_x & valid_y

            if np.sum(valid_points) > 0:
                # Use only valid points for weighted average
                filtered_flow_x = flow_x_vals[valid_points]
                filtered_flow_y = flow_y_vals[valid_points]
                filtered_weights = weights[valid_points]

                flow_x = np.average(filtered_flow_x, weights=filtered_weights)
                flow_y = np.average(filtered_flow_y, weights=filtered_weights)
            else:
                # If all points are outliers, use median
                flow_x = median_x
                flow_y = median_y
        else:
            flow_x = 0
            flow_y = 0

        # OPTIMIZATION 6: Scale flow values back to original image coordinates
        # and apply amplification.
        # We scaled down by 0.5, so scale flow back up by 2.0, then apply
        # amplification factor.
        flow_x = flow_x * (1.0 / self.scale_factor) * self.amplification_factor
        flow_y = flow_y * (1.0 / self.scale_factor) * self.amplification_factor

        # Convert numpy types to Python native types for JSON serialization
        flow_x = float(flow_x)
        flow_y = float(flow_y)
        dt = float(dt)

        # Log amplitude information for debugging
        if len(flow_vectors) > 0:
            original_count = len(flow_vectors)
            if "valid_points" in locals():
                filtered_count = np.sum(valid_points)
            else:
                filtered_count = original_count

            self.logger.debug(
                "Flow amplitude - X: {0:.3f}, Y: {1:.3f}, "
                "Features: {2}→{3}, "
                "Lifetime: {4}, "
                "Amplification: {5}, "
                "Outlier threshold: {6}".format(
                    flow_x,
                    flow_y,
                    original_count,
                    filtered_count,
                    self.feature_lifetime,
                    self.amplification_factor,
                    self.outlier_threshold,
                )
            )
        else:
            self.logger.debug(
                "Flow amplitude - X: {0:.3f}, Y: {1:.3f}, "
                "Features: 0, Lifetime: {2}, "
                "Amplification: {3}".format(
                    flow_x,
                    flow_y,
                    self.feature_lifetime,
                    self.amplification_factor,
                )
            )

        # Log timing information
        total_time = time.perf_counter() - start_time

        # return success
        self.roll_vector = flow_x
        self.pitch_vector = flow_y

        # Scale points back to original coordinates
        scaled_good_new = good_new * 1.0 / self.scale_factor
        scaled_good_old = good_old * 1.0 / self.scale_factor

        # Extract x and y components of flow vectors
        flow_vectors_x = flow_vectors[:, 0] * 1.0 / self.scale_factor
        flow_vectors_y = flow_vectors[:, 1] * 1.0 / self.scale_factor

        return scaled_good_new, flow_vectors_x, flow_vectors_y, dt

    async def wait_started(self, timeout: float = 10.0):
        pass

    def reset_state(self):
        self.roll_vector = 0.0
        self.pitch_vector = 0.0

    def get_roll_vector(self) -> float:
        return self.roll_vector

    def get_pitch_vector(self) -> float:
        return self.pitch_vector

    def set_amplification_factor(self, factor: float):
        """
        Устанавливает коэффициент усиления для увеличения амплитуды optical
        flow
        """
        self.amplification_factor = factor
        self.logger.info(f"Amplification factor set to: {factor}")

    def get_amplification_factor(self) -> float:
        """Возвращает текущий коэффициент усиления"""
        return self.amplification_factor

    def set_outlier_threshold(self, threshold: float):
        """Устанавливает порог для фильтрации выбросов (по умолчанию 2.5)"""
        self.outlier_threshold = threshold
        self.logger.info(f"Outlier threshold set to: {threshold}")

    def get_outlier_threshold(self) -> float:
        """Возвращает текущий порог фильтрации выбросов"""
        return self.outlier_threshold

    def set_feature_tracking_params(
        self,
        max_lifetime: int = 30,
        min_threshold: int = 10,
        search_interval: int = 5,
    ):
        """Устанавливает параметры стабильного трекинга features"""
        self.max_feature_lifetime = max_lifetime
        self.min_features_threshold = min_threshold
        self.feature_search_interval = search_interval
        self.logger.info(
            "Feature tracking params: lifetime={0}, min_threshold={1}, "
            "search_interval={2}".format(
                max_lifetime,
                min_threshold,
                search_interval,
            )
        )

    def get_feature_tracking_params(self) -> dict:
        """Возвращает текущие параметры трекинга features"""
        return {
            "max_lifetime": self.max_feature_lifetime,
            "min_threshold": self.min_features_threshold,
            "search_interval": self.feature_search_interval,
            "current_lifetime": self.feature_lifetime,
            "tracked_features_count": (
                len(self.tracked_features)
                if self.tracked_features is not None
                else 0
            ),
        }

    def reset_feature_tracking(self):
        """Сбрасывает текущие features и заставляет искать новые"""
        self.tracked_features = None
        self.feature_lifetime = 0
        self.logger.debug(
            "Feature tracking reset, will search for new features"
        )

    def get_flow_points(self) -> List[dict]:
        pass

    def get_stabilized_frame(self) -> Optional[np.ndarray]:
        pass
