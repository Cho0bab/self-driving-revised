"""다중 높이 차선 중앙점을 이용한 S자 곡선 추종 제어기입니다.

기존 방식은 가까운 구간과 먼 구간에서 각각 한 점만 선택했기 때문에
S자의 방향이 바뀌는 구간을 안정적으로 표현하기 어려웠습니다. 이 제어기는
ROI의 여러 높이에서 좌우 차선을 찾고, 중앙점들을 3차 곡선으로 연결하여
가까운 경로와 앞으로 이어질 경로를 동시에 따라갑니다.
"""

import time

import cv2
import numpy as np

import config as cfg


def clamp(value, minimum, maximum):
    """값을 지정한 범위 안으로 제한합니다."""
    return max(minimum, min(value, maximum))


def scale_x(value, width):
    """640픽셀 기준 X좌표를 현재 영상 너비에 맞게 변환합니다."""
    return value * width / cfg.REFERENCE_WIDTH


class LaneController:
    """여러 높이의 차선 중앙 경로로 속도와 조향값을 계산합니다."""

    def __init__(self):
        self.path_coefficients = None
        self.filtered_error = 0.0
        self.filtered_derivative = 0.0
        self.previous_error = 0.0
        self.steer_float = float(cfg.STEER_CENTER)
        self.previous_steer = cfg.STEER_CENTER
        self.speed_float = float(cfg.BASE_SPEED)
        self.previous_speed = cfg.BASE_SPEED
        self.lost_count = 0
        # 차선 폭은 가까울수록 넓어지는 원근 모델(1차식)로 저장합니다.
        # 값은 화면 너비로 정규화하므로 해상도가 달라져도 그대로 동작합니다.
        self.width_coefficients = None
        self.width_model_age = cfg.SINGLE_LANE_WIDTH_MAX_AGE + 1
        self.last_update_time = None
        self.valid_streak = 0
        self.path_locked = False
        self.single_lane_side = None
        self.single_lane_frames = 0

    def reset_tracking(self):
        """카메라가 끊긴 뒤 오래된 경로와 조향 기억을 안전하게 지웁니다."""
        self.path_coefficients = None
        self.width_coefficients = None
        self.width_model_age = cfg.SINGLE_LANE_WIDTH_MAX_AGE + 1
        self.filtered_error = 0.0
        self.filtered_derivative = 0.0
        self.previous_error = 0.0
        self.steer_float = float(cfg.STEER_CENTER)
        self.previous_steer = cfg.STEER_CENTER
        self.speed_float = float(cfg.BASE_SPEED)
        self.previous_speed = 0
        self.lost_count = 0
        self.last_update_time = None
        self.valid_streak = 0
        self.path_locked = False
        self.single_lane_side = None
        self.single_lane_frames = 0

    @staticmethod
    def _make_mask(frame):
        """영상 아래쪽에서 흰색 차선 후보 마스크를 만듭니다."""
        bottom = min(cfg.ROI_BOTTOM, frame.shape[0])
        top = min(cfg.ROI_TOP, bottom - 1)
        roi = frame[top:bottom, :]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]

        # 흰색은 밝으면서 채도가 낮습니다. 사진의 초록색 바닥은 밝지만
        # 채도가 높기 때문에 이 조건에서 제외됩니다.
        white = (
            (value >= cfg.LANE_WHITE_VALUE_MIN)
            & (saturation <= cfg.LANE_WHITE_SATURATION_MAX)
        ).astype(np.uint8) * 255
        mask = cv2.morphologyEx(
            white,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9)),
        )
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        )
        return roi, mask, cfg.LANE_WHITE_VALUE_MIN

    @staticmethod
    def _forward_value(y, height):
        """ROI 아래쪽을 0, 위쪽을 1로 바꾼 전방 거리값입니다."""
        return 1.0 - y / max(1.0, float(height - 1))

    @staticmethod
    def _default_boundaries(y_ratio, width):
        """첫 프레임에서 사용할 원래 코드의 차선 위치를 보간합니다."""
        near = cfg.LANE_BANDS[0]
        far = cfg.LANE_BANDS[1]
        near_y = sum(near["y"]) * 0.5
        far_y = sum(far["y"]) * 0.5
        denominator = max(0.01, near_y - far_y)
        ratio = (y_ratio - far_y) / denominator
        left = far["left"] + ratio * (near["left"] - far["left"])
        right = far["right"] + ratio * (near["right"] - far["right"])
        expected_width = clamp(
            right - left,
            cfg.TRACK_MIN_LANE_WIDTH,
            cfg.TRACK_MAX_LANE_WIDTH,
        )
        center = (left + right) * 0.5
        return scale_x(center, width), scale_x(expected_width, width)

    @staticmethod
    def _row_segments(mask, y):
        """한 높이 주변에서 흰색 덩어리들의 X좌표와 강도를 찾습니다."""
        half = cfg.TRACK_STRIP_HALF_HEIGHT
        y1 = max(0, int(y) - half)
        y2 = min(mask.shape[0], int(y) + half + 1)
        strip = mask[y1:y2, :]
        if strip.size == 0:
            return []

        counts = np.count_nonzero(strip, axis=0)
        required = max(
            2,
            int(strip.shape[0] * cfg.TRACK_COLUMN_MIN_RATIO),
        )
        active = counts >= required
        changes = np.diff(
            np.concatenate(([False], active, [False])).astype(np.int8)
        )
        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0]

        segments = []
        for start, end in zip(starts, ends):
            segment_width = int(end - start)
            if not (
                cfg.TRACK_MIN_SEGMENT_WIDTH
                <= segment_width
                <= cfg.TRACK_MAX_SEGMENT_WIDTH
            ):
                continue
            weights = counts[start:end].astype(np.float64)
            xs = np.arange(start, end, dtype=np.float64)
            total = float(weights.sum())
            if total <= 0:
                continue
            segments.append({
                "x": float(np.dot(xs, weights) / total),
                "strength": total,
                "width": segment_width,
            })
        return segments

    def _previous_center(self, y, height, default_center):
        if self.path_coefficients is None:
            return default_center
        forward = self._forward_value(y, height)
        return float(np.polyval(self.path_coefficients, forward))

    def _default_width_model(self, width):
        """설정값에서 첫 프레임용 원근 차선 폭 모델을 만듭니다."""
        y_values = np.asarray(
            [cfg.TRACK_TOP_RATIO, cfg.TRACK_BOTTOM_RATIO],
            dtype=np.float64,
        )
        widths = np.asarray([
            self._default_boundaries(y_ratio, width)[1] / width
            for y_ratio in y_values
        ])
        return np.polyfit(y_values, widths, 1)

    @staticmethod
    def _width_tolerance(predicted_width, width):
        return max(
            scale_x(cfg.TRACK_WIDTH_PAIR_TOLERANCE, width),
            predicted_width * cfg.TRACK_WIDTH_PAIR_TOLERANCE_RATIO,
        )

    def _track_right_boundary(self, mask, rows):
        """아래에서 위로 이어지는 오른쪽 실선을 먼저 고정 추적합니다."""
        height, width = mask.shape
        minimum_x = scale_x(cfg.TRACK_RIGHT_MIN_X, width)
        tracked = []
        missing_rows = 0

        for y in sorted(rows, reverse=True):
            segments = self._row_segments(mask, y)
            y_ratio = float(y / max(1, height))
            default_center, default_width = self._default_boundaries(
                y_ratio, width
            )
            predicted_center = self._previous_center(
                y, height, default_center
            )
            if self.width_coefficients is None:
                predicted_width = default_width
            else:
                predicted_width = clamp(
                    float(np.polyval(
                        self.width_coefficients, y_ratio
                    )) * width,
                    scale_x(cfg.TRACK_MIN_LANE_WIDTH, width),
                    min(
                        scale_x(cfg.TRACK_MAX_LANE_WIDTH, width),
                        width * 0.985,
                    ),
                )
            side_minimum = (
                predicted_center
                + predicted_width * cfg.TRACK_RIGHT_MIN_OFFSET_RATIO
            )
            candidates = [
                item for item in segments
                if item["x"] >= max(minimum_x, side_minimum)
            ]
            if not candidates:
                missing_rows += 1
                continue

            predicted = predicted_center + predicted_width * 0.5
            if tracked:
                previous = tracked[-1]
                predicted = previous["right"]
                if len(tracked) >= 2:
                    older = tracked[-2]
                    dy = previous["y"] - older["y"]
                    if abs(dy) > 1.0:
                        slope = (
                            previous["right"] - older["right"]
                        ) / dy
                        predicted += slope * (y - previous["y"])

            margin = scale_x(
                cfg.TRACK_RIGHT_SEARCH_MARGIN
                + min(missing_rows, 2) * cfg.TRACK_RIGHT_GAP_GROWTH,
                width,
            )
            usable = [
                item for item in candidates
                if abs(item["x"] - predicted) <= margin
            ]
            if not usable:
                missing_rows += 1
                continue

            selected = min(
                usable,
                key=lambda item: (
                    abs(item["x"] - predicted)
                    - min(item["strength"], 600.0) * 0.006
                ),
            )
            tracked.append({
                "y": float(y),
                "right": selected["x"],
                "right_segment": selected,
                "segments": segments,
            })
            missing_rows = 0

        return sorted(tracked, key=lambda item: item["y"])

    def _width_model_is_valid(self, model, width):
        """원근에 맞지 않는 지나치게 좁은 차선 폭 모델을 거절합니다."""
        near_ratio = cfg.CONTROL_Y_RATIOS[0]
        far_ratio = cfg.CONTROL_Y_RATIOS[2]
        near_width = float(np.polyval(model, near_ratio)) * width
        far_width = float(np.polyval(model, far_ratio)) * width
        if not (
            scale_x(cfg.WIDTH_MODEL_NEAR_MIN, width)
            <= near_width
            <= scale_x(cfg.WIDTH_MODEL_NEAR_MAX, width)
        ):
            return False
        if not (
            scale_x(cfg.WIDTH_MODEL_FAR_MIN, width)
            <= far_width
            <= scale_x(cfg.WIDTH_MODEL_FAR_MAX, width)
        ):
            return False
        if near_width < far_width * cfg.WIDTH_MODEL_MIN_GROWTH_RATIO:
            return False

        if self.width_coefficients is not None:
            for y_ratio in cfg.CONTROL_Y_RATIOS:
                old_width = float(np.polyval(
                    self.width_coefficients, y_ratio
                )) * width
                new_width = float(np.polyval(model, y_ratio)) * width
                maximum_change = (
                    max(1.0, old_width)
                    * cfg.WIDTH_MODEL_MAX_CHANGE_RATIO
                )
                if abs(new_width - old_width) > maximum_change:
                    return False
        return True

    def _fit_width_model(self, right_track, height, width):
        """먼 곳의 깨끗한 선 쌍부터 이어지는 원근 폭만 학습합니다.

        횡단보도는 아래쪽 여러 행에서 반복되므로 단순히 지지 행이 가장 많은
        폭을 고르면 오히려 횡단보도를 차선으로 선택합니다. 먼저 화면 위쪽에서
        기본 원근 폭과 가장 가까운 후보를 잡고, 그 후보와 매끄럽게 이어지는
        폭만 아래쪽으로 확장합니다.
        """
        minimum_width = scale_x(cfg.TRACK_MIN_LANE_WIDTH, width)
        maximum_width = min(
            scale_x(cfg.TRACK_MAX_LANE_WIDTH, width),
            width * 0.985,
        )
        rows = []

        for item in right_track:
            candidates = []
            for segment in item["segments"]:
                lane_width = item["right"] - segment["x"]
                if not minimum_width <= lane_width <= maximum_width:
                    continue
                candidate = {
                    "y_ratio": item["y"] / max(1.0, float(height)),
                    "width_ratio": lane_width / max(1.0, float(width)),
                    "left": segment["x"],
                    "lane_width": lane_width,
                    "strength": segment["strength"],
                }
                candidates.append(candidate)
            if candidates:
                rows.append({
                    "y_ratio": item["y"] / max(1.0, float(height)),
                    "candidates": candidates,
                })

        default_model = self._default_width_model(width)
        selected = []
        local_model = None

        for row in rows:
            default_width = float(np.polyval(
                default_model, row["y_ratio"]
            )) * width
            if not selected:
                predicted = default_width
                tolerance = max(
                    scale_x(cfg.TRACK_WIDTH_SEED_TOLERANCE, width),
                    default_width * 0.80,
                )
            elif len(selected) == 1:
                first = selected[0]
                first_default = float(np.polyval(
                    default_model, first["y_ratio"]
                )) * width
                predicted = first["lane_width"] * (
                    default_width / max(1.0, first_default)
                )
                tolerance = max(
                    scale_x(cfg.TRACK_WIDTH_SECOND_TOLERANCE, width),
                    predicted * 0.18,
                )
            else:
                predicted = float(np.polyval(
                    local_model, row["y_ratio"]
                )) * width
                tolerance = self._width_tolerance(predicted, width)

            if not minimum_width <= predicted <= maximum_width:
                continue
            candidate = min(
                row["candidates"],
                key=lambda value: abs(value["lane_width"] - predicted),
            )
            if abs(candidate["lane_width"] - predicted) > tolerance:
                continue
            selected.append(candidate)

            if len(selected) >= 2:
                y_values = np.asarray([
                    value["y_ratio"] for value in selected
                ])
                width_values = np.asarray([
                    value["width_ratio"] for value in selected
                ])
                strengths = np.asarray([
                    min(value["strength"], 500.0)
                    for value in selected
                ])
                candidate_model = np.polyfit(
                    y_values, width_values, 1, w=strengths
                )
                if (
                    cfg.TRACK_WIDTH_MODEL_MIN_SLOPE
                    <= candidate_model[0]
                    <= cfg.TRACK_WIDTH_MODEL_MAX_SLOPE
                ):
                    local_model = candidate_model
                else:
                    selected.pop()

        reliable = len(selected) >= cfg.TRACK_WIDTH_MIN_PAIR_ROWS
        if reliable:
            coverage = (
                max(value["y_ratio"] for value in selected)
                - min(value["y_ratio"] for value in selected)
            )
            reliable = coverage >= cfg.TRACK_WIDTH_MIN_PAIR_COVERAGE
        # 직전 프레임이 단일 차선 모드였다면 폭은 그대로 동결합니다.
        # 양쪽 경계가 복구된 다음 프레임부터 다시 학습할 수 있습니다.
        if reliable and self.single_lane_side is not None:
            reliable = False
        if reliable:
            y_values = np.asarray([
                value["y_ratio"] for value in selected
            ])
            width_values = np.asarray([
                value["width_ratio"] for value in selected
            ])
            strengths = np.asarray([
                min(value["strength"], 500.0)
                for value in selected
            ])
            model = np.polyfit(y_values, width_values, 1, w=strengths)
            reliable = self._width_model_is_valid(model, width)
            if reliable:
                if self.width_coefficients is None:
                    self.width_coefficients = model
                else:
                    alpha = cfg.TRACK_WIDTH_FILTER
                    self.width_coefficients = (
                        alpha * self.width_coefficients
                        + (1.0 - alpha) * model
                    )
                self.width_model_age = 0

        if not reliable:
            self.width_model_age = min(
                self.width_model_age + 1,
                cfg.SINGLE_LANE_WIDTH_MAX_AGE + 1,
            )

        model = (
            self.width_coefficients
            if self.width_coefficients is not None
            else default_model
        )
        return model, reliable

    def _collect_measurements(self, mask):
        """오른쪽 실선과 원근 차선 폭으로 각 높이의 중앙점을 복원합니다."""
        height, width = mask.shape
        rows = np.linspace(
            height * cfg.TRACK_TOP_RATIO,
            height * cfg.TRACK_BOTTOM_RATIO,
            cfg.TRACK_ROW_COUNT,
        )
        right_track = self._track_right_boundary(mask, rows)
        width_model, width_reliable = self._fit_width_model(
            right_track, height, width
        )
        minimum_width = scale_x(cfg.TRACK_MIN_LANE_WIDTH, width)
        maximum_width = min(
            scale_x(cfg.TRACK_MAX_LANE_WIDTH, width),
            width * 0.985,
        )
        measurements = []

        for item in right_track:
            y_ratio = item["y"] / max(1.0, float(height))
            predicted_width = clamp(
                float(np.polyval(width_model, y_ratio)) * width,
                minimum_width,
                maximum_width,
            )
            left_candidates = []
            for segment in item["segments"]:
                measured_width = item["right"] - segment["x"]
                if minimum_width <= measured_width <= maximum_width:
                    left_candidates.append((segment, measured_width))

            selected_left = None
            if left_candidates:
                selected_left = min(
                    left_candidates,
                    key=lambda value: abs(value[1] - predicted_width),
                )
                tolerance = self._width_tolerance(predicted_width, width)
                if abs(selected_left[1] - predicted_width) > tolerance * 1.20:
                    selected_left = None

            if selected_left is not None:
                left_segment, lane_width = selected_left
                left_x = left_segment["x"]
                center = (left_x + item["right"]) * 0.5
                source = "BOTH"
                confidence = 1.0
            else:
                lane_width = predicted_width
                left_x = None
                center = item["right"] - lane_width * 0.5
                source = "RIGHT"
                confidence = 0.68 if width_reliable else 0.56

            measurements.append({
                "center": center,
                "left": left_x,
                "right": item["right"],
                "lane_width": lane_width,
                "source": source,
                "confidence": confidence,
                "y": item["y"],
                "forward": self._forward_value(item["y"], height),
                "segments": item["segments"],
            })
        return measurements

    def _collect_single_lane_measurements(self, mask, side):
        """보이는 한쪽 경계와 동결된 차선 폭으로 중앙점을 복원합니다."""
        if self.path_coefficients is None or self.width_coefficients is None:
            return []

        height, width = mask.shape
        minimum_width = scale_x(cfg.TRACK_MIN_LANE_WIDTH, width)
        maximum_width = min(
            scale_x(cfg.TRACK_MAX_LANE_WIDTH, width),
            width * 0.985,
        )
        rows = np.linspace(
            height * cfg.TRACK_TOP_RATIO,
            height * cfg.TRACK_BOTTOM_RATIO,
            cfg.TRACK_ROW_COUNT,
        )
        direction = 1.0 if side == "RIGHT" else -1.0
        measurements = []

        for y in rows:
            y_ratio = float(y / max(1.0, float(height)))
            lane_width = clamp(
                float(np.polyval(
                    self.width_coefficients, y_ratio
                )) * width,
                minimum_width,
                maximum_width,
            )
            predicted_center = self._previous_center(
                y, height, width * 0.5
            )
            predicted_boundary = (
                predicted_center + direction * lane_width * 0.5
            )
            side_limit = (
                predicted_center
                + direction
                * lane_width
                * cfg.SINGLE_LANE_SIDE_OFFSET_RATIO
            )
            search_margin = min(
                scale_x(cfg.SINGLE_LANE_SEARCH_MARGIN, width),
                lane_width * 0.32,
            )

            candidates = []
            for segment in self._row_segments(mask, y):
                if side == "RIGHT" and segment["x"] < side_limit:
                    continue
                if side == "LEFT" and segment["x"] > side_limit:
                    continue
                distance = abs(segment["x"] - predicted_boundary)
                if distance <= search_margin:
                    candidates.append((segment, distance))
            if not candidates:
                continue

            segment, distance = min(
                candidates,
                key=lambda value: (
                    value[1]
                    - min(value[0]["strength"], 600.0) * 0.004
                ),
            )
            center = segment["x"] - direction * lane_width * 0.5
            confidence = 0.72 + 0.18 * (
                1.0 - distance / max(1.0, search_margin)
            )
            measurements.append({
                "center": center,
                "left": segment["x"] if side == "LEFT" else None,
                "right": segment["x"] if side == "RIGHT" else None,
                "lane_width": lane_width,
                "source": side,
                "confidence": confidence,
                "y": float(y),
                "forward": self._forward_value(y, height),
                "segments": [segment],
            })
        return measurements

    def _fit_single_lane_path(self, measurements, height, width):
        """단일 경계 경로를 엄격히 검사하고 완만한 2차 곡선으로 맞춥니다."""
        if len(measurements) < cfg.SINGLE_LANE_MIN_POINTS:
            return None, measurements, 0.0

        def coverage_of(items):
            return (
                max(item["forward"] for item in items)
                - min(item["forward"] for item in items)
            )

        if coverage_of(measurements) < cfg.SINGLE_LANE_MIN_COVERAGE:
            return None, measurements, 0.0

        def fit(items):
            forward = np.asarray([
                item["forward"] for item in items
            ], dtype=np.float64)
            centers = np.asarray([
                item["center"] for item in items
            ], dtype=np.float64)
            weights = np.asarray([
                item["confidence"] for item in items
            ], dtype=np.float64)
            coefficients = np.polyfit(
                forward, centers, 2, w=weights
            )
            coefficients = np.pad(coefficients, (1, 0))
            residuals = np.abs(
                centers - np.polyval(coefficients, forward)
            )
            rmse = float(np.sqrt(np.mean(residuals ** 2)))
            return coefficients, residuals, rmse

        active = list(measurements)
        for _ in range(2):
            coefficients, residuals, rmse = fit(active)
            keep = residuals <= cfg.SINGLE_LANE_RESIDUAL_LIMIT
            if bool(np.all(keep)):
                break
            if int(np.count_nonzero(keep)) < cfg.SINGLE_LANE_MIN_POINTS:
                return None, active, 0.0
            active = [item for item, ok in zip(active, keep) if ok]

        coefficients, _, rmse = fit(active)
        active_coverage = coverage_of(active)
        if (
            active_coverage < cfg.SINGLE_LANE_MIN_COVERAGE
            or rmse > cfg.SINGLE_LANE_MAX_RMSE
        ):
            return None, active, 0.0

        maximum_jumps = (
            cfg.SINGLE_LANE_MAX_NEAR_JUMP,
            cfg.SINGLE_LANE_MAX_MIDDLE_JUMP,
            cfg.SINGLE_LANE_MAX_FAR_JUMP,
        )
        for y_ratio, maximum_jump in zip(
            cfg.CONTROL_Y_RATIOS, maximum_jumps
        ):
            forward = self._forward_value(height * y_ratio, height)
            old_x = float(np.polyval(self.path_coefficients, forward))
            new_x = float(np.polyval(coefficients, forward))
            if abs(new_x - old_x) > scale_x(maximum_jump, width):
                return None, active, 0.0

        point_ratio = min(
            1.0, len(active) / max(1.0, cfg.TRACK_ROW_COUNT * 0.65)
        )
        coverage_ratio = min(1.0, active_coverage / 0.58)
        rmse_ratio = max(
            0.0, 1.0 - rmse / max(1.0, cfg.SINGLE_LANE_MAX_RMSE)
        )
        confidence = (
            0.55
            + point_ratio * 0.20
            + coverage_ratio * 0.15
            + rmse_ratio * 0.10
        )
        return coefficients, active, min(0.95, confidence)

    def _try_single_lane(self, mask, height, width):
        """이전 양쪽 차선 정보가 있을 때만 단일 경계 추적을 시도합니다."""
        allowed = (
            cfg.SINGLE_LANE_ENABLED
            and self.path_locked
            and self.path_coefficients is not None
            and self.width_coefficients is not None
            and self.width_model_age <= cfg.SINGLE_LANE_WIDTH_MAX_AGE
            and self.single_lane_frames < cfg.SINGLE_LANE_MAX_FRAMES
        )
        if not allowed:
            return None, [], 0.0, None

        sides = ["RIGHT", "LEFT"]
        if self.single_lane_side in sides:
            sides.remove(self.single_lane_side)
            sides.insert(0, self.single_lane_side)

        candidates = []
        for side in sides:
            measurements = self._collect_single_lane_measurements(
                mask, side
            )
            coefficients, inliers, confidence = (
                self._fit_single_lane_path(
                    measurements, height, width
                )
            )
            if coefficients is None:
                continue
            preference = 0.03 if side == self.single_lane_side else 0.0
            candidates.append((
                confidence + preference,
                coefficients,
                inliers,
                confidence,
                side,
            ))

        if not candidates:
            return None, [], 0.0, None
        _, coefficients, inliers, confidence, side = max(
            candidates, key=lambda value: value[0]
        )
        return coefficients, inliers, confidence, side

    @staticmethod
    def _fit_path(measurements):
        """이상치를 제거하고 2차·3차 중 실제 데이터에 맞는 경로를 선택합니다."""
        if len(measurements) < cfg.TRACK_MIN_POINTS:
            return None, [], 0.0
        coverage = (
            max(item["forward"] for item in measurements)
            - min(item["forward"] for item in measurements)
        )
        if coverage < cfg.TRACK_MIN_COVERAGE:
            return None, [], 0.0

        def fit_best(items):
            forward = np.asarray(
                [item["forward"] for item in items], dtype=np.float64
            )
            centers = np.asarray(
                [item["center"] for item in items], dtype=np.float64
            )
            weights = np.asarray(
                [item["confidence"] for item in items], dtype=np.float64
            )

            quadratic = np.polyfit(
                forward, centers, 2, w=weights
            )
            quadratic = np.pad(quadratic, (1, 0))
            quadratic_rmse = float(np.sqrt(np.mean(
                (centers - np.polyval(quadratic, forward)) ** 2
            )))
            selected = quadratic
            selected_rmse = quadratic_rmse

            # S자 변곡점이 실제로 관측된 경우에만 3차 경로를 사용합니다.
            if len(items) >= 7:
                cubic = np.polyfit(
                    forward, centers, 3, w=weights
                )
                cubic_rmse = float(np.sqrt(np.mean(
                    (centers - np.polyval(cubic, forward)) ** 2
                )))
                if cubic_rmse < quadratic_rmse * 0.82:
                    selected = cubic
                    selected_rmse = cubic_rmse
            return selected, selected_rmse, forward, centers

        active = list(measurements)
        for _ in range(2):
            coefficients, rmse, forward, centers = fit_best(active)
            residuals = np.abs(
                centers - np.polyval(coefficients, forward)
            )
            adaptive_limit = max(
                cfg.TRACK_RESIDUAL_LIMIT,
                float(np.median(residuals)) * 2.8,
            )
            keep = residuals <= adaptive_limit
            if bool(np.all(keep)):
                break
            if int(np.count_nonzero(keep)) < cfg.TRACK_MIN_POINTS:
                return None, active, 0.0
            active = [item for item, ok in zip(active, keep) if ok]

        coefficients, rmse, _, _ = fit_best(active)
        if rmse > cfg.TRACK_MAX_FIT_RMSE:
            return None, active, 0.0
        active_coverage = (
            max(item["forward"] for item in active)
            - min(item["forward"] for item in active)
        )
        both_ratio = sum(
            item["source"] == "BOTH" for item in active
        ) / len(active)
        point_ratio = min(1.0, len(active) / cfg.TRACK_ROW_COUNT)
        coverage_ratio = min(1.0, active_coverage / 0.70)
        confidence = (
            point_ratio * 0.45
            + both_ratio * 0.35
            + coverage_ratio * 0.20
        )
        if confidence < cfg.TRACK_MIN_CONFIDENCE:
            return None, active, confidence
        return coefficients, active, confidence

    def _accept_and_filter_path(self, coefficients, height, width):
        """한 프레임의 급격한 오검출을 막고 시간 방향으로 경로를 평활화합니다."""
        if coefficients is None:
            return False
        near_y = height * cfg.CONTROL_Y_RATIOS[0]
        near_forward = self._forward_value(near_y, height)
        new_near = float(np.polyval(coefficients, near_forward))
        if self.path_coefficients is not None:
            old_near = float(np.polyval(
                self.path_coefficients, near_forward
            ))
            maximum_jump = scale_x(cfg.TRACK_MAX_NEAR_JUMP, width)
            if abs(new_near - old_near) > maximum_jump:
                direction = 1.0 if new_near > old_near else -1.0
                correction = direction * maximum_jump
                coefficients = coefficients.copy()
                coefficients[-1] += old_near + correction - new_near

            alpha = cfg.TRACK_PATH_FILTER
            self.path_coefficients = (
                alpha * self.path_coefficients
                + (1.0 - alpha) * coefficients
            )
        else:
            self.path_coefficients = coefficients
        return True

    def _path_x(self, y_ratio, height):
        y = height * y_ratio
        forward = self._forward_value(y, height)
        return float(np.polyval(self.path_coefficients, forward))

    def _calculate_control(self, height, width, measurements, status):
        """가까운 경계 안전거리와 전방 preview 경로로 조향값을 구합니다."""
        path_x = np.asarray([
            self._path_x(y_ratio, height)
            for y_ratio in cfg.CONTROL_Y_RATIOS
        ])
        near_target = scale_x(cfg.CONTROL_TARGET_X[0], width)
        near_error = float(
            (path_x[0] - near_target) * cfg.REFERENCE_WIDTH / width
        )
        heading_error = float(
            (path_x[2] - path_x[0]) * cfg.REFERENCE_WIDTH / width
        )
        preview_x = self._path_x(cfg.PREVIEW_Y_RATIO, height)
        preview_error = float(clamp(
            (preview_x - near_target) * cfg.REFERENCE_WIDTH / width,
            -cfg.PREVIEW_ERROR_LIMIT,
            cfg.PREVIEW_ERROR_LIMIT,
        ))
        signed_curvature = float(
            (path_x[2] - 2.0 * path_x[1] + path_x[0])
            * cfg.REFERENCE_WIDTH / width
        )
        far_direction = float(
            (path_x[2] - preview_x) * cfg.REFERENCE_WIDTH / width
        )

        if status == "TRACKING":
            preview_weight = cfg.PREVIEW_TRACKING_WEIGHT
        elif status in ("SINGLE_LEFT", "SINGLE_RIGHT"):
            preview_weight = 0.0
            if len(measurements) >= cfg.PREVIEW_SINGLE_MIN_POINTS:
                forward_values = [
                    item["forward"] for item in measurements
                ]
                coverage = max(forward_values) - min(forward_values)
                preview_forward = self._forward_value(
                    height * cfg.PREVIEW_Y_RATIO, height
                )
                preview_observed = (
                    min(forward_values) - 0.03
                    <= preview_forward
                    <= max(forward_values) + 0.03
                )
                if (
                    coverage >= cfg.PREVIEW_SINGLE_MIN_COVERAGE
                    and preview_observed
                ):
                    ramp = min(
                        1.0,
                        self.single_lane_frames
                        / max(1.0, cfg.PREVIEW_SINGLE_RAMP_FRAMES),
                    )
                    preview_weight = (
                        cfg.PREVIEW_SINGLE_WEIGHT * ramp
                    )
        else:
            # MEMORY에서는 오래된 먼 경로로 계속 꺾지 않습니다.
            preview_weight = 0.0

        target_y = height * cfg.CONTROL_Y_RATIOS[0]
        maximum_y_gap = (
            height * cfg.BOUNDARY_GUARD_MAX_Y_GAP_RATIO
        )
        right_values = [
            item for item in measurements if item["right"] is not None
        ]
        left_values = [
            item for item in measurements if item["left"] is not None
        ]
        if status == "MEMORY":
            # 경로 검사에서 탈락한 현재 프레임의 경계점으로 강제 조향하지
            # 않고, 아래의 중립 복귀 동작만 사용합니다.
            right_values = []
            left_values = []
        elif status == "SINGLE_LEFT" and not right_values:
            # 왼쪽 선만 보일 때 학습 폭으로 오른쪽 경계를 추정합니다.
            # 추정 경계는 soft 보정에만 사용하고 강제 조향에는 쓰지 않습니다.
            right_values = [
                {
                    **item,
                    "right": item["left"] + item["lane_width"],
                    "inferred_boundary": True,
                }
                for item in left_values
            ]
        elif status == "SINGLE_RIGHT" and not left_values:
            # 오른쪽 선만 보일 때도 왼쪽 안전여유를 대칭으로 계산합니다.
            left_values = [
                {
                    **item,
                    "left": item["right"] - item["lane_width"],
                    "inferred_boundary": True,
                }
                for item in right_values
            ]

        right_item = None
        if right_values:
            candidate = min(
                right_values,
                key=lambda item: abs(item["y"] - target_y),
            )
            if abs(candidate["y"] - target_y) <= maximum_y_gap:
                right_item = candidate

        left_item = None
        if left_values:
            candidate = min(
                left_values,
                key=lambda item: abs(item["y"] - target_y),
            )
            if abs(candidate["y"] - target_y) <= maximum_y_gap:
                left_item = candidate

        near_right = None
        right_guard = 0.0
        right_hard = False
        if right_item is not None:
            right_inferred = bool(
                right_item.get("inferred_boundary", False)
            )
            near_right = right_item["right"]
            right_clearance = near_right - near_target
            right_soft = max(
                right_item["lane_width"]
                * cfg.RIGHT_SAFE_CLEARANCE_RATIO,
                scale_x(cfg.RIGHT_SAFE_CLEARANCE_MIN, width),
            )
            right_hard_limit = max(
                right_item["lane_width"]
                * cfg.BOUNDARY_HARD_CLEARANCE_RATIO,
                scale_x(cfg.BOUNDARY_HARD_CLEARANCE_MIN, width),
            )
            right_shortage = max(
                0.0,
                right_soft - right_clearance,
            ) * cfg.REFERENCE_WIDTH / width
            right_guard = clamp(
                (right_shortage - cfg.RIGHT_GUARD_DEADBAND)
                * cfg.RIGHT_GUARD_GAIN,
                0.0,
                cfg.RIGHT_GUARD_MAX,
            )
            if right_inferred:
                right_guard *= cfg.INFERRED_BOUNDARY_GUARD_SCALE
            right_hard = (
                not right_inferred
                and right_clearance <= right_hard_limit
            )
            if right_guard > 0.0 and preview_error > near_error:
                boundary_scale = clamp(
                    (right_clearance - right_hard_limit)
                    / max(1.0, right_soft - right_hard_limit),
                    0.0,
                    1.0,
                )
                preview_weight *= boundary_scale

        left_guard = 0.0
        left_hard = False
        if left_item is not None:
            left_inferred = bool(
                left_item.get("inferred_boundary", False)
            )
            left_clearance = near_target - left_item["left"]
            left_soft = max(
                left_item["lane_width"]
                * cfg.RIGHT_SAFE_CLEARANCE_RATIO,
                scale_x(cfg.RIGHT_SAFE_CLEARANCE_MIN, width),
            )
            left_hard_limit = max(
                left_item["lane_width"]
                * cfg.BOUNDARY_HARD_CLEARANCE_RATIO,
                scale_x(cfg.BOUNDARY_HARD_CLEARANCE_MIN, width),
            )
            left_shortage = max(
                0.0,
                left_soft - left_clearance,
            ) * cfg.REFERENCE_WIDTH / width
            left_guard = clamp(
                (left_shortage - cfg.RIGHT_GUARD_DEADBAND)
                * cfg.RIGHT_GUARD_GAIN,
                0.0,
                cfg.RIGHT_GUARD_MAX,
            )
            if left_inferred:
                left_guard *= cfg.INFERRED_BOUNDARY_GUARD_SCALE
            left_hard = (
                not left_inferred
                and left_clearance <= left_hard_limit
            )
            if left_guard > 0.0 and preview_error < near_error:
                boundary_scale = clamp(
                    (left_clearance - left_hard_limit)
                    / max(1.0, left_soft - left_hard_limit),
                    0.0,
                    1.0,
                )
                preview_weight *= boundary_scale

        # 좌·우 S자를 같은 법칙으로 제어합니다. 오른쪽 곡선에만 반대 보정을
        # 더하면 방향 전환이 늦어지므로 별도 곡선 편향은 사용하지 않습니다.
        curve_margin = 0.0
        if right_item is not None:
            safety_lane_width = right_item["lane_width"]
        elif left_item is not None:
            safety_lane_width = left_item["lane_width"]
        elif self.width_coefficients is not None:
            safety_lane_width = float(np.polyval(
                self.width_coefficients,
                cfg.CONTROL_Y_RATIOS[0],
            )) * width
        else:
            safety_lane_width = self._default_boundaries(
                cfg.CONTROL_Y_RATIOS[0], width
            )[1]
        lane_half_width = max(1.0, safety_lane_width * 0.5)
        safety_start = (
            lane_half_width * 2.0 * cfg.LATERAL_SAFETY_START_RATIO
        )
        safety_excess = max(0.0, abs(near_error) - safety_start)
        lateral_safety = clamp(
            safety_excess * cfg.LATERAL_SAFETY_GAIN,
            0.0,
            cfg.LATERAL_SAFETY_MAX,
        )
        if near_error < 0.0:
            lateral_safety = -lateral_safety

        raw_error = (
            near_error
            + preview_weight * (preview_error - near_error)
            + far_direction * cfg.HEADING_CONTROL_GAIN
            + signed_curvature * cfg.SIGNED_CURVATURE_GAIN
            + lateral_safety
        )
        corridor_error = left_guard - right_guard
        corridor_steer = clamp(
            corridor_error * cfg.BOUNDARY_STEER_GAIN,
            -cfg.BOUNDARY_STEER_MAX,
            cfg.BOUNDARY_STEER_MAX,
        )
        hard_boundary = (
            1 if right_hard and not left_hard
            else -1 if left_hard and not right_hard
            else 0
        )
        curvature = abs(signed_curvature)
        control_errors = np.asarray([
            near_error,
            preview_error,
            signed_curvature,
        ])
        return (
            raw_error,
            heading_error,
            curvature,
            path_x,
            control_errors,
            right_guard,
            left_guard,
            curve_margin,
            near_right,
            lateral_safety,
            preview_error,
            preview_x,
            preview_weight,
            corridor_steer,
            hard_boundary,
        )

    def update(self, frame):
        """영상 한 장을 처리하고 목표 속도와 조향값을 반환합니다."""
        now = time.monotonic()
        if self.last_update_time is None:
            delta_time = 1.0 / 20.0
        else:
            delta_time = clamp(now - self.last_update_time, 0.01, 0.12)
        self.last_update_time = now

        roi, mask, threshold = self._make_mask(frame)
        height, width = mask.shape
        measurements = self._collect_measurements(mask)
        coefficients, inliers, confidence = self._fit_path(measurements)
        paired_points = sum(
            item["source"] == "BOTH" for item in inliers
        )
        # 한쪽 선만 보이는 결과를 일반 양쪽 차선 결과로 통과시키지 않습니다.
        # 잠금 이후의 단일 차선 전용 검사에서만 안전하게 허용합니다.
        if (
            coefficients is not None
            and paired_points < cfg.TRACK_WIDTH_MIN_PAIR_ROWS
            and not (
                self.width_coefficients is not None
                and self.width_model_age == 0
            )
        ):
            coefficients = None

        single_side = None
        if coefficients is None:
            (
                single_coefficients,
                single_inliers,
                single_confidence,
                single_side,
            ) = self._try_single_lane(mask, height, width)
            if single_coefficients is not None:
                coefficients = single_coefficients
                measurements = single_inliers
                inliers = single_inliers
                confidence = single_confidence

        detected = self._accept_and_filter_path(
            coefficients, height, width
        )

        if detected:
            self.lost_count = 0
            self.valid_streak += 1
            if self.valid_streak >= cfg.TRACK_START_CONFIRM_FRAMES:
                self.path_locked = True
            if single_side is not None:
                self.single_lane_side = single_side
                self.single_lane_frames += 1
                status = f"SINGLE_{single_side}"
            else:
                self.single_lane_side = None
                self.single_lane_frames = 0
                status = (
                    "TRACKING" if self.path_locked else "CONFIRMING"
                )
        else:
            self.lost_count += 1
            self.valid_streak = 0
            if self.lost_count > cfg.MEMORY_FRAMES:
                self.path_locked = False
                self.path_coefficients = None
                self.single_lane_side = None
                self.single_lane_frames = 0
            status = (
                "MEMORY"
                if self.path_locked
                and self.path_coefficients is not None
                and self.lost_count <= cfg.MEMORY_FRAMES
                else "LOST"
            )

        usable_path = (
            self.path_locked
            and
            self.path_coefficients is not None
            and self.lost_count <= cfg.MEMORY_FRAMES
        )
        if usable_path:
            (
                raw_error,
                heading_error,
                curvature,
                control_x,
                control_errors,
                guard,
                left_guard,
                curve_margin,
                near_right,
                lateral_safety,
                preview_error,
                preview_x,
                preview_weight,
                corridor_steer,
                hard_boundary,
            ) = self._calculate_control(
                height, width, measurements, status
            )
            self.filtered_error = (
                cfg.ERROR_FILTER * self.filtered_error
                + (1.0 - cfg.ERROR_FILTER) * raw_error
            )
            if abs(self.filtered_error) < cfg.STEER_DEADBAND:
                self.filtered_error = 0.0
            derivative_rate = (
                self.filtered_error - self.previous_error
            ) / max(delta_time, 0.01)
            self.previous_error = self.filtered_error
            self.filtered_derivative = (
                cfg.DERIVATIVE_FILTER * self.filtered_derivative
                + (1.0 - cfg.DERIVATIVE_FILTER) * derivative_rate
            )

            target_steer = (
                cfg.STEER_CENTER
                - self.filtered_error * cfg.STEER_KP
                - self.filtered_derivative * cfg.STEER_KD
                - corridor_steer
            )
            if status == "MEMORY":
                neutral_target = (
                    cfg.STEER_CENTER
                    + (self.previous_steer - cfg.STEER_CENTER)
                    * cfg.MEMORY_STEER_RETAIN_RATIO
                )
                if self.previous_steer < cfg.STEER_CENTER:
                    target_steer = max(target_steer, neutral_target)
                elif self.previous_steer > cfg.STEER_CENTER:
                    target_steer = min(target_steer, neutral_target)
            if hard_boundary == 1:
                target_steer = max(
                    target_steer,
                    cfg.STEER_CENTER + cfg.BOUNDARY_HARD_STEER_OFFSET,
                )
            elif hard_boundary == -1:
                target_steer = min(
                    target_steer,
                    cfg.STEER_CENTER - cfg.BOUNDARY_HARD_STEER_OFFSET,
                )
            target_steer = clamp(
                target_steer, cfg.STEER_RIGHT, cfg.STEER_LEFT
            )
            # FPS가 달라져도 같은 물리 속도로 조향하도록 시간 기준으로 제한합니다.
            steer_rate = (
                cfg.BOUNDARY_HARD_STEER_RATE
                if hard_boundary != 0
                else cfg.STEER_RATE_PER_SECOND
            )
            maximum_step = steer_rate * delta_time
            self.steer_float = clamp(
                target_steer,
                self.previous_steer - maximum_step,
                self.previous_steer + maximum_step,
            )
            steering = int(round(clamp(
                self.steer_float,
                cfg.STEER_RIGHT,
                cfg.STEER_LEFT,
            )))

            severity = (
                abs(self.filtered_error) * cfg.ERROR_SPEED_GAIN
                + abs(heading_error) * cfg.HEADING_SPEED_GAIN
                + curvature * cfg.CURVATURE_SPEED_GAIN
            )
            target_speed = int(round(clamp(
                cfg.BASE_SPEED - severity,
                cfg.CURVE_SPEED,
                cfg.BASE_SPEED,
            )))
            if status == "MEMORY":
                target_speed = min(target_speed, cfg.RETURN_SPEED)
            elif status in ("SINGLE_LEFT", "SINGLE_RIGHT"):
                target_speed = min(target_speed, cfg.SINGLE_LANE_SPEED)
            self.speed_float = (
                0.78 * self.speed_float + 0.22 * target_speed
            )
            speed = int(round(self.speed_float))
            if 0 < speed < cfg.MIN_EFFECTIVE_DRIVE_SPEED:
                speed = cfg.MIN_EFFECTIVE_DRIVE_SPEED
                self.speed_float = float(speed)
        else:
            raw_error = 0.0
            heading_error = 0.0
            curvature = 0.0
            control_x = np.asarray([], dtype=np.float64)
            control_errors = np.asarray([], dtype=np.float64)
            guard = 0.0
            left_guard = 0.0
            curve_margin = 0.0
            near_right = None
            lateral_safety = 0.0
            preview_error = 0.0
            preview_x = None
            preview_weight = 0.0
            corridor_steer = 0.0
            hard_boundary = 0
            steering = self.previous_steer
            # 최초 차선 확인 전 또는 메모리 허용시간 이후에는 출발하지 않습니다.
            speed = 0
            self.filtered_error *= 0.90
            self.filtered_derivative *= 0.75
            self.previous_error *= 0.90

        self.previous_steer = steering
        self.previous_speed = speed
        return {
            "speed": speed,
            "steering": steering,
            "status": status,
            "near_source": self._source_near(
                measurements, height, cfg.CONTROL_Y_RATIOS[0]
            ),
            "far_source": self._source_near(
                measurements, height, cfg.CONTROL_Y_RATIOS[2]
            ),
            "center_error": raw_error,
            "heading_error": heading_error,
            "curvature": curvature,
            "guard": guard,
            "left_guard": left_guard,
            "curve_margin": curve_margin,
            "near_right": near_right,
            "lateral_safety": lateral_safety,
            "preview_error": preview_error,
            "preview_x": preview_x,
            "preview_weight": preview_weight,
            "corridor_steer": corridor_steer,
            "hard_boundary": hard_boundary,
            "single_lane_side": self.single_lane_side,
            "single_lane_frames": self.single_lane_frames,
            "width_model_age": self.width_model_age,
            "confidence": confidence,
            "control_x": control_x,
            "control_errors": control_errors,
            "roi": roi,
            "mask": mask,
            "threshold": threshold,
            "measurements": measurements,
            "inliers": inliers,
            "path_coefficients": (
                None
                if self.path_coefficients is None
                else self.path_coefficients.copy()
            ),
        }

    @staticmethod
    def _source_near(measurements, height, y_ratio):
        if not measurements:
            return "NONE"
        target_y = height * y_ratio
        item = min(
            measurements, key=lambda value: abs(value["y"] - target_y)
        )
        return item["source"]

    @staticmethod
    def draw_debug(frame, result):
        """검출 중앙점, 곡선 경로와 제어 목표점을 영상에 표시합니다."""
        roi = result["roi"]
        height, width = result["mask"].shape

        for item in result["measurements"]:
            y = int(item["y"])
            if item["left"] is not None:
                cv2.circle(
                    roi, (int(item["left"]), y), 3, (255, 255, 0), -1
                )
            if item["right"] is not None:
                cv2.circle(
                    roi, (int(item["right"]), y), 3, (0, 0, 255), -1
                )
            color = (
                (0, 255, 255)
                if item["source"] == "BOTH"
                else (0, 165, 255)
            )
            cv2.circle(
                roi, (int(item["center"]), y), 4, color, -1
            )

        coefficients = result["path_coefficients"]
        if coefficients is not None:
            path_points = []
            for y in np.linspace(
                height * cfg.TRACK_TOP_RATIO,
                height * cfg.TRACK_BOTTOM_RATIO,
                80,
            ):
                forward = 1.0 - y / max(1.0, height - 1)
                x = int(round(np.polyval(coefficients, forward)))
                if 0 <= x < width:
                    path_points.append((x, int(round(y))))
            if len(path_points) >= 2:
                cv2.polylines(
                    roi,
                    [np.asarray(path_points, dtype=np.int32)],
                    False,
                    (255, 0, 255),
                    3,
                )

            for index, y_ratio in enumerate(cfg.CONTROL_Y_RATIOS):
                y = int(height * y_ratio)
                # 파란 점은 가까운 위치의 차량 중심축 기준만 표시합니다.
                # 중간·먼 지점은 고정 X가 아니라 경로 방향 계산에 사용합니다.
                if index == 0:
                    target_x = int(scale_x(
                        cfg.CONTROL_TARGET_X[index], width
                    ))
                    cv2.circle(
                        roi, (target_x, y), 5, (255, 0, 0), -1
                    )
                if index < len(result["control_x"]):
                    cv2.circle(
                        roi,
                        (int(result["control_x"][index]), y),
                        6,
                        (0, 255, 0),
                        2,
                    )
            preview_x = result.get("preview_x")
            if preview_x is not None:
                cv2.circle(
                    roi,
                    (
                        int(round(preview_x)),
                        int(round(height * cfg.PREVIEW_Y_RATIO)),
                    ),
                    7,
                    (255, 255, 0),
                    2,
                )
        return frame
