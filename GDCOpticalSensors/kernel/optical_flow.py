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
        self.dt_features = None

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

        # Частичный добор (top-up) features: добавляем новые к выжившим,
        # чтобы избежать полного re-init при деградации трекинга.
        # Важно: добавленные на текущем кадре точки используются со следующего кадра
        # (так как для текущего кадра нет соответствий из prev).
        self.feature_topup_enabled = True
        self.feature_target_count = 100  # целевое число треков (после LK)
        self.feature_topup_min_count = 60  # если меньше — пытаемся додетектить
        self.feature_topup_max_add = 40  # максимум добавляемых точек за кадр
        self.feature_topup_min_distance_px = 12  # радиус маски вокруг текущих

        # Система буферизации для стабильной частоты кадров
        self.flow_history = []  # История последних результатов flow
        self.max_history_size = 10  # Максимальный размер истории
        self.consecutive_failures = 0  # Счетчик последовательных неудач
        self.max_consecutive_failures = 5  # Максимум неудач подряд
        self.feature_recovery_frames = 3  # Кадры для восстановления features
        self.feature_recovery_counter = 0  # Счетчик восстановления

        # Адаптивные пороги - оптимизированы для стабильности
        self.base_feature_params = dict(
            maxCorners=100,  # Увеличено для большего количества features
            qualityLevel=0.05,  # Снижено для более легкого поиска
            minDistance=15,  # Уменьшено для более плотного покрытия
            blockSize=9,  # Уменьшено для лучшей детекции мелких features
        )
        self.relaxed_feature_params = dict(
            maxCorners=80,  # Больше features в ослабленном режиме
            qualityLevel=0.03,  # Еще более низкий порог
            minDistance=10,  # Более плотное покрытие
            blockSize=7,  # Меньший блок для детекции
        )
        self.emergency_feature_params = dict(
            maxCorners=60,  # Достаточно features даже в экстренном режиме
            qualityLevel=0.01,  # Очень низкий порог
            minDistance=8,  # Минимальное расстояние
            blockSize=5,  # Минимальный блок
        )

        self.logger = get_logger("OpticalFlow")

    def _topup_features(
        self,
        image_grey: np.ndarray,
        existing_points: Optional[np.ndarray],
        feature_params: dict,
        add_max: int,
    ) -> Optional[np.ndarray]:
        """
        Додетектить новые points на текущем кадре и вернуть массив (M,1,2).
        Использует mask вокруг existing_points, чтобы не дублировать точки.
        """
        if add_max <= 0:
            return None

        h, w = image_grey.shape[:2]
        mask = np.full((h, w), 255, dtype=np.uint8)

        if existing_points is not None and len(existing_points) > 0:
            pts = existing_points.reshape(-1, 2)
            r = int(
                max(
                    2,
                    self.feature_topup_min_distance_px,
                    int(feature_params.get("minDistance", 10)),
                )
            )
            for x, y in pts:
                cv2.circle(mask, (int(x), int(y)), r, 0, -1)

        # Детектим максимум add_max новых точек
        params = dict(feature_params)
        params["maxCorners"] = int(min(int(params.get("maxCorners", add_max)), add_max))
        new_pts = cv2.goodFeaturesToTrack(image_grey, mask=mask, **params)
        return new_pts

    def _add_to_history(self, flow_x: float, flow_y: float, dt: float):
        """Добавляет результат в историю flow"""
        self.flow_history.append(
            {
                "flow_x": flow_x,
                "flow_y": flow_y,
                "dt": dt,
                "timestamp": time.perf_counter(),
            }
        )

        # Ограничиваем размер истории
        if len(self.flow_history) > self.max_history_size:
            self.flow_history.pop(0)

    def _get_predicted_flow(self, dt: float) -> Tuple[float, float]:
        """Предсказывает flow на основе истории"""
        if len(self.flow_history) < 1:
            return 0.0, 0.0

        # Простая линейная экстраполяция с ограничениями
        recent = self.flow_history[-3:]  # Последние 3 результата
        if len(recent) >= 2:
            # Вычисляем среднюю скорость изменения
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

            # Ограничиваем скорость изменения для стабильности
            max_velocity = 10.0  # Максимальная скорость изменения
            dx_dt = np.clip(dx_dt, -max_velocity, max_velocity)
            dy_dt = np.clip(dy_dt, -max_velocity, max_velocity)

            # Экстраполируем
            last_flow = recent[-1]
            predicted_x = last_flow["flow_x"] + dx_dt * dt
            predicted_y = last_flow["flow_y"] + dy_dt * dt

            # Ограничиваем абсолютные значения для стабильности
            max_flow = 50.0
            predicted_x = np.clip(predicted_x, -max_flow, max_flow)
            predicted_y = np.clip(predicted_y, -max_flow, max_flow)

            return predicted_x, predicted_y

        # Fallback: возвращаем последний результат
        return recent[-1]["flow_x"], recent[-1]["flow_y"]

    def _get_adaptive_feature_params(self) -> dict:
        """Возвращает адаптивные параметры для поиска features"""
        if self.consecutive_failures == 0:
            return self.base_feature_params
        elif self.consecutive_failures <= 2:
            return self.relaxed_feature_params
        else:
            # В экстренном режиме используем еще более агрессивные параметры
            return dict(
                maxCorners=500,  # Максимальное количество features
                qualityLevel=0.001,  # Очень низкий порог качества
                minDistance=5,  # Минимальное расстояние между features
                blockSize=3,  # Минимальный размер блока
            )

    def _should_use_fallback(self) -> bool:
        """Определяет, нужно ли использовать fallback режим"""
        return (
            self.consecutive_failures > 0
            and self.consecutive_failures <= self.max_consecutive_failures
            and len(self.flow_history) > 0
        )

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

            # log and return zero flow for first frame
            self.logger.warning(
                "No previous image available for optical flow calculation"
            )
            # Возвращаем нулевые значения вместо None для стабильности
            return np.array([]), np.array([]), np.array([]), 0.0

        # OPTIMIZATION 3: Adaptive feature detection for stable tracking
        # Используем адаптивные параметры в зависимости от ситуации
        feature_params = self._get_adaptive_feature_params()

        # OPTIMIZATION 4: Optimize Lucas-Kanade parameters for stable tracking
        # Более мягкие критерии для лучшего трекинга
        criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            30,  # Увеличено количество итераций
            0.01,  # Более строгий критерий сходимости
        )
        lk_params = dict(
            winSize=(21, 21),  # Немного уменьшен для лучшей производительности
            maxLevel=3,  # Увеличено для лучшего трекинга на разных масштабах
            criteria=criteria,
        )

        # Detect corners in the previous image (only when needed)
        corner_start = time.perf_counter()

        # Определяем, нужно ли искать новые features
        if self.tracked_features is None:
            need_new_features = True
        elif (
            self.feature_lifetime % self.feature_search_interval == 0
            and len(self.tracked_features) < self.min_features_threshold
        ):
            if self.dt_features is None:
                self.dt_features = time.perf_counter()
                need_new_features = False
            elif time.perf_counter() - self.dt_features > 2.0:
                need_new_features = True
                self.dt_features = None
            else:
                need_new_features = False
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

        # If no corners detected, try fallback or return predicted flow
        if corners0 is None or len(corners0) == 0:
            # backup current image so it can be used on next iteration
            dt = capture_time - self.prev_image_time
            self.prev_image = curr_image_grey
            self.prev_image_time = capture_time

            self.consecutive_failures += 1
            self.feature_recovery_counter += 1

            # Пытаемся использовать fallback режим
            if self._should_use_fallback():
                predicted_x, predicted_y = self._get_predicted_flow(dt)
                self.logger.debug(
                    "Using predicted flow: x={0:.3f}, y={1:.3f}".format(
                        predicted_x,
                        predicted_y,
                    )
                )

                # Обновляем векторы
                self.roll_vector = predicted_x
                self.pitch_vector = predicted_y

                # Возвращаем пустые массивы, но с предсказанными значениями
                return np.array([]), np.array([]), np.array([]), dt
            else:
                # Сбрасываем tracked_features если нет corners и нет истории
                self.tracked_features = None
                self.feature_lifetime = 0
                self.logger.warning(
                    "No corners detected and no fallback available"
                )
                # Возвращаем нулевые значения для стабильности
                return np.array([]), np.array([]), np.array([]), dt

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

        # OPTIMIZATION 5: More lenient retry threshold for stability
        # Try again if less than 10 points were tracked (reduced for better
        # stability)
        if np.sum(st) < 10:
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
                # Более мягкий порог для reverse flow check для стабильности
                new_status = (
                    st_valid_flat[:min_length]
                    & (stRev_flat[:min_length] == 1)
                    & (
                        dist_flat[:min_length] <= 0.5
                    )  # Увеличен порог для большей терпимости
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
            # Сбрасываем счетчики неудач при успешном трекинге
            self.consecutive_failures = 0
            self.feature_recovery_counter = 0

            # Частичный добор features: если треков мало, додетектим новые на
            # текущем кадре (self.prev_image уже обновлён на curr_image_grey).
            if (
                self.feature_topup_enabled
                and len(self.tracked_features) < self.feature_topup_min_count
            ):
                need = self.feature_target_count - len(self.tracked_features)
                add_max = int(min(self.feature_topup_max_add, max(0, need)))
                if add_max > 0:
                    new_pts = self._topup_features(
                        self.prev_image,
                        self.tracked_features,
                        feature_params,
                        add_max,
                    )
                    if new_pts is not None and len(new_pts) > 0:
                        # Мержим: старые (выжившие) + новые (для следующего кадра)
                        self.tracked_features = np.vstack(
                            [self.tracked_features, new_pts]
                        )
                        self.logger.debug(
                            "Top-up features: +{0}, total={1}".format(
                                len(new_pts), len(self.tracked_features)
                            )
                        )
        else:
            # Если не удалось отследить features, пытаемся использовать
            # fallback
            self.consecutive_failures += 1
            self.feature_recovery_counter += 1

            if self._should_use_fallback():
                predicted_x, predicted_y = self._get_predicted_flow(dt)
                self.logger.debug(
                    "Tracking failed, using predicted flow: "
                    "x={0:.3f}, y={1:.3f}".format(
                        predicted_x,
                        predicted_y,
                    ),
                )

                # Обновляем векторы
                self.roll_vector = predicted_x
                self.pitch_vector = predicted_y

                # Возвращаем пустые массивы, но с предсказанными значениями
                return np.array([]), np.array([]), np.array([]), dt
            else:
                # Если нет fallback, сбрасываем features
                self.tracked_features = None
                self.feature_lifetime = 0
                self.logger.debug(
                    "Failed to track features and no fallback available"
                )
                # Возвращаем нулевые значения для стабильности
                return np.array([]), np.array([]), np.array([]), dt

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
            # Возвращаем нулевые значения для стабильности
            return np.array([]), np.array([]), np.array([]), dt

        # Compute flow vectors and reshape to (N, 2)
        flow_vectors = (good_new - good_old).reshape(-1, 2)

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
            # Возвращаем нулевые значения для стабильности
            return np.array([]), np.array([]), np.array([]), dt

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

        # Добавляем успешный результат в историю
        self._add_to_history(flow_x, flow_y, dt)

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
        self.consecutive_failures = 0
        self.feature_recovery_counter = 0
        self.flow_history.clear()
        self.logger.info(
            "Feature tracking reset, will search for new features"
        )

    def set_fallback_params(
        self,
        max_consecutive_failures: int = 5,
        max_history_size: int = 10,
        recovery_frames: int = 3,
    ):
        """Устанавливает параметры fallback системы"""
        self.max_consecutive_failures = max_consecutive_failures
        self.max_history_size = max_history_size
        self.feature_recovery_frames = recovery_frames
        self.logger.info(
            "Fallback params: max_failures={0}, "
            "history_size={1}, recovery_frames={2}".format(
                max_consecutive_failures,
                max_history_size,
                recovery_frames,
            )
        )

    def get_fallback_status(self) -> dict:
        """Возвращает статус fallback системы"""
        return {
            "consecutive_failures": self.consecutive_failures,
            "max_consecutive_failures": self.max_consecutive_failures,
            "history_size": len(self.flow_history),
            "max_history_size": self.max_history_size,
            "recovery_counter": self.feature_recovery_counter,
            "recovery_frames": self.feature_recovery_frames,
            "can_use_fallback": self._should_use_fallback(),
        }

    def set_feature_detection_params(
        self,
        base_max_corners: int = 100,
        base_quality_level: float = 0.05,
        base_min_distance: int = 15,
        base_block_size: int = 9,
    ):
        """Настраивает базовые параметры детекции features"""
        self.base_feature_params = dict(
            maxCorners=base_max_corners,
            qualityLevel=base_quality_level,
            minDistance=base_min_distance,
            blockSize=base_block_size,
        )
        self.logger.info(
            "Feature detection params updated: maxCorners={0}, "
            "qualityLevel={1}, minDistance={2}, blockSize={3}".format(
                base_max_corners,
                base_quality_level,
                base_min_distance,
                base_block_size,
            )
        )

    def get_feature_detection_params(self) -> dict:
        """Возвращает текущие параметры детекции features"""
        return {
            "base_params": self.base_feature_params,
            "relaxed_params": self.relaxed_feature_params,
            "emergency_params": self.emergency_feature_params,
        }

    def get_flow_points(self) -> List[dict]:
        pass

    def get_stabilized_frame(self) -> Optional[np.ndarray]:
        pass
