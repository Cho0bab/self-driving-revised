"""이전 NEAR/FAR 2구간 차선 제어기입니다.

새 다중 높이 곡선 추종 방식에 문제가 생겼을 때 비교하거나 되돌리기 위해
보관합니다. 현재 main.py에서는 이 파일을 불러오지 않습니다.
"""

import cv2
import numpy as np

import config as cfg


def clamp(value, minimum, maximum):
    """값이 최솟값과 최댓값 범위를 벗어나지 않도록 제한합니다."""
    return max(minimum, min(value, maximum))


def scale_x(value, width):
    """640픽셀 기준 X좌표를 현재 영상 너비에 맞게 변환합니다."""
    return value * width / cfg.REFERENCE_WIDTH


class LaneController:
    """차선을 추적하여 차량의 목표 속도와 조향값을 계산합니다."""

    def __init__(self):
        self.states = None
        self.filtered_error = 0.0
        self.steer_float = float(cfg.STEER_CENTER)
        self.previous_steer = cfg.STEER_CENTER
        self.speed_float = float(cfg.BASE_SPEED)
        self.previous_speed = cfg.BASE_SPEED
        self.lost_count = 0

    @staticmethod
    def _make_mask(frame):
        """영상 아래쪽에서 흰색 차선 후보 마스크를 생성합니다."""
        bottom = min(cfg.ROI_BOTTOM, frame.shape[0])
        top = min(cfg.ROI_TOP, bottom - 1)
        roi = frame[top:bottom, :]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        _, white = cv2.threshold(
            gray,
            cfg.WHITE_THRESHOLD,
            255,
            cv2.THRESH_BINARY,
        )
        mask = cv2.morphologyEx(
            white,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 7)),
        )
        return roi, mask

    @staticmethod
    def _find_candidates(mask, y_range):
        """지정한 높이 구간에서 차선으로 사용할 후보를 찾습니다."""
        height = mask.shape[0]
        y1 = int(height * y_range[0])
        y2 = int(height * y_range[1])
        part = mask[y1:y2, :]
        contours, _ = cv2.findContours(
            part,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            _, _, width, height_box = cv2.boundingRect(contour)
            if not 12 <= area <= 3000 or height_box < 5:
                continue

            small_dash = area <= 120 and max(width, height_box) <= 20
            (_, _), (rect_w, rect_h), _ = cv2.minAreaRect(contour)
            short_side = min(rect_w, rect_h)
            long_side = max(rect_w, rect_h)

            if not small_dash:
                if short_side < 1.0 or long_side / short_side < 2.0:
                    continue
                _, vertical, _, _ = cv2.fitLine(
                    contour,
                    cv2.DIST_L2,
                    0,
                    0.01,
                    0.01,
                )
                if abs(float(vertical[0])) < 0.18:
                    continue

            filled = np.zeros_like(part)
            cv2.drawContours(filled, [contour], -1, 255, -1)
            _, x_values = np.nonzero(filled > 0)
            if x_values.size < 5:
                continue
            candidates.append({
                "x": float(np.median(x_values)),
                "quality": (
                    min(area, 2500.0) * 0.03
                    + long_side * 1.5
                    + height_box
                ),
                "small": small_dash,
            })
        return candidates

    @staticmethod
    def _new_state(band, width):
        """차선 구간의 최초 위치와 추적 상태를 생성합니다."""
        left = scale_x(band["left"], width)
        right = scale_x(band["right"], width)
        return {
            "left": left,
            "right": right,
            "center": (left + right) * 0.5,
            "lane_width": scale_x(band["width"], width),
            "missing": 0,
            "source": "INIT",
            "left_seen": False,
            "right_seen": False,
        }

    def _choose_right(self, candidates, state, band, width):
        """이전 위치와 가장 자연스럽게 이어지는 오른쪽 차선을 선택합니다."""
        minimum = scale_x(band["right_range"][0], width)
        maximum = scale_x(band["right_range"][1], width)
        maximum_jump = scale_x(cfg.MAX_X_JUMP, width)
        usable = [
            item
            for item in candidates
            if minimum <= item["x"] <= maximum
            and abs(item["x"] - state["right"]) <= maximum_jump
        ]
        if not usable:
            return None
        return max(
            usable,
            key=lambda item: (
                item["quality"]
                - abs(item["x"] - state["right"]) * 0.20
                - (25.0 if item["small"] else 0.0)
            ),
        )["x"]

    def _update_band(self, mask, band, state):
        """한 높이 구간의 좌우 차선 위치와 중앙값을 갱신합니다."""
        width = mask.shape[1]
        candidates = self._find_candidates(mask, band["y"])
        right = self._choose_right(candidates, state, band, width)
        if right is None:
            state["left_seen"] = False
            state["right_seen"] = False
            state["missing"] += 1
            state["source"] = "MEM"
            return

        minimum_width = scale_x(band["width_range"][0], width)
        maximum_width = scale_x(band["width_range"][1], width)
        left_options = [
            item
            for item in candidates
            if minimum_width <= right - item["x"] <= maximum_width
        ]

        if left_options:
            selected = min(
                left_options,
                key=lambda item: (
                    abs(
                        (right - item["x"])
                        - state["lane_width"]
                    )
                    - item["quality"] * 0.03
                ),
            )
            left = selected["x"]
            measured_width = right - left
            state["lane_width"] = (
                state["lane_width"] * (1.0 - cfg.WIDTH_LEARN_RATE)
                + measured_width * cfg.WIDTH_LEARN_RATE
            )
            source = "BOTH"
            state["left_seen"] = True
        else:
            left = right - state["lane_width"]
            source = "RIGHT"
            state["left_seen"] = False

        center = (left + right) * 0.5
        alpha = cfg.POSITION_FILTER
        state["left"] = alpha * state["left"] + (1.0 - alpha) * left
        state["right"] = alpha * state["right"] + (1.0 - alpha) * right
        state["center"] = (
            alpha * state["center"] + (1.0 - alpha) * center
        )
        state["missing"] = 0
        state["source"] = source
        state["right_seen"] = True

    def update(self, frame):
        """한 프레임을 처리하고 주행에 필요한 계산 결과를 반환합니다."""
        roi, mask = self._make_mask(frame)
        height, width = mask.shape
        if self.states is None:
            self.states = [
                self._new_state(band, width)
                for band in cfg.LANE_BANDS
            ]

        for band, state in zip(cfg.LANE_BANDS, self.states):
            self._update_band(mask, band, state)

        usable = [
            state["missing"] <= cfg.MEMORY_FRAMES
            for state in self.states
        ]
        if usable[0]:
            near, far = self.states
            center_error = (
                near["center"]
                - scale_x(cfg.LANE_BANDS[0]["target"], width)
            ) * cfg.REFERENCE_WIDTH / width
            heading_error = (
                (far["center"] - near["center"])
                * cfg.REFERENCE_WIDTH / width
                if usable[1]
                else 0.0
            )
            curve_margin = clamp(
                (
                    heading_error
                    - cfg.RIGHT_CURVE_MARGIN_START
                ) * cfg.RIGHT_CURVE_MARGIN_GAIN,
                0.0,
                cfg.RIGHT_CURVE_MARGIN_MAX,
            )
            shortage = max(
                0.0,
                scale_x(cfg.RIGHT_SAFE_X, width) - near["right"],
            ) * cfg.REFERENCE_WIDTH / width
            guard = clamp(
                (shortage - 5.0) * cfg.RIGHT_GUARD_GAIN,
                0.0,
                cfg.RIGHT_GUARD_MAX,
            )
            raw_error = (
                center_error
                + heading_error * cfg.HEADING_GAIN
                - guard
                - curve_margin
            )
            self.filtered_error = (
                cfg.ERROR_FILTER * self.filtered_error
                + (1.0 - cfg.ERROR_FILTER) * raw_error
            )
            if abs(self.filtered_error) < cfg.STEER_DEADBAND:
                self.filtered_error = 0.0

            target_steer = clamp(
                cfg.STEER_CENTER
                - self.filtered_error * cfg.STEER_KP,
                cfg.STEER_RIGHT,
                cfg.STEER_LEFT,
            )
            self.steer_float = (
                0.76 * self.steer_float + 0.24 * target_steer
            )
            step = (
                4
                if guard >= 12 or curve_margin >= 8
                else cfg.MAX_STEER_STEP
            )
            steering = int(round(clamp(
                self.steer_float,
                self.previous_steer - step,
                self.previous_steer + step,
            )))

            target_speed = (
                cfg.CURVE_SPEED
                if abs(heading_error) > 18
                else cfg.BASE_SPEED
            )
            if guard >= 12:
                target_speed = min(target_speed, cfg.RETURN_SPEED)
            self.speed_float = (
                0.82 * self.speed_float + 0.18 * target_speed
            )
            speed = int(round(self.speed_float))
            self.lost_count = 0
            status = "TRACKING"
        else:
            self.lost_count += 1
            steering = self.previous_steer
            speed = (
                0
                if self.lost_count >= cfg.LOST_STOP_FRAMES
                else cfg.RETURN_SPEED
            )
            center_error = 0.0
            heading_error = 0.0
            guard = 0.0
            curve_margin = 0.0
            status = "LOST"

        self.previous_steer = steering
        self.previous_speed = speed
        return {
            "speed": speed,
            "steering": steering,
            "status": status,
            "near_source": self.states[0]["source"],
            "far_source": self.states[1]["source"],
            "center_error": center_error,
            "heading_error": heading_error,
            "guard": guard,
            "curve_margin": curve_margin,
            "roi": roi,
            "mask": mask,
            "states": self.states,
        }

    @staticmethod
    def draw_debug(frame, result):
        """검출한 좌우 차선과 목표 중앙 위치를 영상에 표시합니다."""
        roi = result["roi"]
        height, width = result["mask"].shape
        for band, state in zip(cfg.LANE_BANDS, result["states"]):
            y = int(height * sum(band["y"]) * 0.5)
            cv2.circle(
                roi, (int(state["left"]), y), 5, (255, 255, 0),
                -1 if state["left_seen"] else 2,
            )
            cv2.circle(
                roi, (int(state["right"]), y), 5, (0, 0, 255),
                -1 if state["right_seen"] else 2,
            )
            cv2.circle(
                roi, (int(state["center"]), y), 6, (0, 255, 255), -1
            )
            if "target" in band:
                cv2.circle(
                    roi,
                    (int(scale_x(band["target"], width)), y),
                    5,
                    (255, 0, 255),
                    -1,
                )
        return frame
