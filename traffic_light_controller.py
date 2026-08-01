"""햇빛 오검출을 억제한 빨강·초록 신호등 인식기입니다.

한 프레임의 색만 누적하지 않습니다. 같은 위치와 비슷한 크기의 원형 불빛이
여러 프레임 연속으로 확인될 때만 정지 또는 출발 상태를 바꿉니다.
"""

import math

import cv2
import numpy as np

import config as cfg


# 일반 색 검출은 매우 좁은 실제 빨강·초록 범위만 사용합니다.
HUE_BANDS = {
    "RED": [(0, 6), (173, 179)],
    "GREEN": [(50, 100)],
}

# 과노출된 LED의 흰 중심 주변도 주황·노랑을 빨강으로 인정하지 않습니다.
# 기존 RED 0~35 범위가 햇빛을 빨간불로 세던 직접적인 원인이었습니다.
HALO_BANDS = {
    "RED": [(0, 6), (173, 179)],
    "GREEN": [(50, 100)],
}


def _in_hue_bands(hue, bands):
    result = np.zeros(hue.shape, dtype=bool)
    for minimum, maximum in bands:
        result |= (hue >= minimum) & (hue <= maximum)
    return result


class TrafficLightController:
    """검출 위치까지 확인한 뒤 안정적인 신호 명령으로 변환합니다."""

    def __init__(self):
        self.stable_color = None
        self.last_info = None
        self.track_color = None
        self.track_center = None
        self.track_radius = None
        self.track_hits = 0
        self.track_misses = 0
        self.clear_frames = 0

    @staticmethod
    def _shape(contour):
        hull = cv2.convexHull(contour)
        area = cv2.contourArea(hull)
        perimeter = cv2.arcLength(hull, True)
        (center_x, center_y), radius = cv2.minEnclosingCircle(hull)
        if area <= 0 or perimeter <= 0 or radius <= 0:
            return None
        return {
            "center": (int(center_x), int(center_y)),
            "radius": max(1, int(radius)),
            "area": area,
            "circularity": 4.0 * math.pi * area / (perimeter * perimeter),
            "fill_ratio": area / (math.pi * radius * radius),
            "solidity": cv2.contourArea(contour) / area,
        }

    @staticmethod
    def _local_contrast(value, center, radius):
        """불빛과 그 바깥 하우징의 밝기 차이 및 어두운 픽셀 비율을 구합니다."""
        light_mask = np.zeros(value.shape, dtype=np.uint8)
        outer_mask = np.zeros(value.shape, dtype=np.uint8)
        cv2.circle(light_mask, center, max(2, int(radius * 1.6)), 255, -1)
        cv2.circle(outer_mask, center, max(3, int(radius * 2.8)), 255, -1)
        cv2.circle(outer_mask, center, max(2, int(radius * 1.8)), 0, -1)

        light_values = value[light_mask > 0]
        outer_values = value[outer_mask > 0]
        if light_values.size < 10 or outer_values.size < 12:
            return None
        light_value = float(np.percentile(light_values, 75))
        outer_value = float(np.median(outer_values))
        dark_fraction = float(np.mean(outer_values <= 120))

        center_x, center_y = center
        inner = max(2, int(radius * 1.35))
        outer = max(inner + 1, int(radius * 2.7))
        side_ranges = (
            (center_y - outer, center_y - inner,
             center_x - outer, center_x + outer),
            (center_y + inner, center_y + outer,
             center_x - outer, center_x + outer),
            (center_y - outer, center_y + outer,
             center_x - outer, center_x - inner),
            (center_y - outer, center_y + outer,
             center_x + inner, center_x + outer),
        )
        side_dark_fractions = []
        for y1, y2, x1, x2 in side_ranges:
            patch = value[
                max(0, y1):min(value.shape[0], y2),
                max(0, x1):min(value.shape[1], x2),
            ]
            fraction = (
                float(np.mean(patch <= 120)) if patch.size else 0.0
            )
            side_dark_fractions.append(fraction)
        dark_sides = sum(
            fraction >= cfg.TRAFFIC_HOUSING_SIDE_DARK_FRACTION
            for fraction in side_dark_fractions
        )
        return {
            "local_contrast": light_value - outer_value,
            "outer_dark_fraction": dark_fraction,
            "light_value": light_value,
            "outer_value": outer_value,
            "housing_dark_sides": dark_sides,
            "side_dark_fractions": side_dark_fractions,
        }

    @staticmethod
    def _has_light_context(stats):
        if stats is None:
            return False
        return (
            stats["local_contrast"] >= cfg.TRAFFIC_LOCAL_CONTRAST
            and stats["outer_dark_fraction"]
            >= cfg.TRAFFIC_OUTER_DARK_FRACTION
            and stats["housing_dark_sides"]
            >= cfg.TRAFFIC_HOUSING_MIN_DARK_SIDES
        )

    def _detect_glow(self, hsv, frame_area):
        """하얗게 과노출된 LED 중심과 바로 둘레의 실제 색을 함께 검사합니다."""
        hue, saturation, value = cv2.split(hsv)
        core = ((value >= 245) & (saturation <= 60)).astype(np.uint8) * 255
        core = cv2.morphologyEx(
            core,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        )
        core = cv2.morphologyEx(
            core,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
        contours, _ = cv2.findContours(
            core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        found = []
        for contour in contours:
            blob = self._shape(contour)
            if blob is None:
                continue
            if not (
                frame_area * cfg.TRAFFIC_MIN_AREA_RATIO
                <= blob["area"]
                <= frame_area * cfg.TRAFFIC_MAX_AREA_RATIO
            ):
                continue
            if (
                blob["circularity"] < 0.60
                or blob["fill_ratio"] < 0.60
                or blob["radius"]
                > min(hue.shape) * cfg.TRAFFIC_MAX_RADIUS_RATIO
            ):
                continue

            center = blob["center"]
            radius = blob["radius"]
            ring_mask = np.zeros(hue.shape, dtype=np.uint8)
            cv2.circle(ring_mask, center, int(radius * 1.7), 255, -1)
            cv2.circle(ring_mask, center, int(radius * 1.1), 0, -1)
            ring = (
                (ring_mask > 0)
                & (saturation >= cfg.TRAFFIC_S_MIN)
                & (value >= 120)
            )
            votes = {
                color: int((_in_hue_bands(hue, bands) & ring).sum())
                for color, bands in HALO_BANDS.items()
            }
            total = votes["RED"] + votes["GREEN"]
            if total < 30:
                continue
            color = "RED" if votes["RED"] >= votes["GREEN"] else "GREEN"
            dominance = votes[color] / total
            if dominance < 0.65:
                continue
            ring_area = math.pi * radius * radius * (1.7 ** 2 - 1.1 ** 2)
            density = votes[color] / max(1.0, ring_area)
            if density < 0.30:
                continue

            stats = self._local_contrast(value, center, radius)
            if not self._has_light_context(stats):
                continue
            blob.update(stats)
            blob.update({
                "color": color,
                "passed": True,
                "mode": "glow",
                "votes": votes,
                "score": (
                    dominance * 2.0
                    + density * 2.0
                    + min(stats["local_contrast"], 100.0) / 100.0
                    + blob["circularity"]
                ),
            })
            found.append(blob)
        return found

    def _detect_color_bands(self, hsv, frame_area):
        """과노출되지 않은 실제 색 원형 불빛을 상대 밝기로 검사합니다."""
        hue, saturation, value = cv2.split(hsv)
        frame_max = float(np.percentile(value, 99.9))
        found = []

        for color, bands in HUE_BANDS.items():
            candidate = (
                _in_hue_bands(hue, bands)
                & (saturation > cfg.TRAFFIC_S_MIN)
            )
            if int(candidate.sum()) < 20:
                continue
            reference = float(np.percentile(value[candidate], 99))
            threshold = max(
                reference * cfg.TRAFFIC_BRIGHT_RATIO,
                cfg.TRAFFIC_V_FLOOR,
            )
            mask = (candidate & (value >= threshold)).astype(np.uint8) * 255
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            )
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
            )
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for contour in contours:
                blob = self._shape(contour)
                if blob is None:
                    continue
                if not (
                    frame_area * cfg.TRAFFIC_MIN_AREA_RATIO
                    <= blob["area"]
                    <= frame_area * cfg.TRAFFIC_MAX_AREA_RATIO
                ):
                    continue
                if (
                    blob["radius"]
                    > min(hue.shape) * cfg.TRAFFIC_MAX_RADIUS_RATIO
                ):
                    continue
                if (
                    blob["circularity"] <= cfg.TRAFFIC_CIRCULARITY
                    or blob["fill_ratio"] <= cfg.TRAFFIC_FILL_RATIO
                    or blob["solidity"] <= cfg.TRAFFIC_SOLIDITY
                ):
                    continue

                center_x, center_y = blob["center"]
                half = max(3, blob["radius"] // 2)
                patch = value[
                    max(0, center_y - half):center_y + half,
                    max(0, center_x - half):center_x + half,
                ]
                patch_value = float(patch.mean()) if patch.size else 0.0
                if patch_value < 0.78 * frame_max:
                    continue
                stats = self._local_contrast(
                    value, blob["center"], blob["radius"]
                )
                if not self._has_light_context(stats):
                    continue
                blob.update(stats)
                blob.update({
                    "color": color,
                    "passed": True,
                    "mode": "band",
                    "patch_value": patch_value,
                    "score": (
                        blob["circularity"]
                        + blob["fill_ratio"]
                        + min(stats["local_contrast"], 100.0) / 100.0
                        + patch_value / 255.0
                    ),
                })
                found.append(blob)
        return found

    def _raw_detect(self, frame):
        roi_height = max(1, int(frame.shape[0] * cfg.TRAFFIC_ROI_RATIO))
        hsv = cv2.cvtColor(frame[:roi_height, :], cv2.COLOR_BGR2HSV)
        frame_area = frame.shape[0] * frame.shape[1]

        # 두 방식을 모두 계산합니다. 약한 glow 후보가 진짜 색 검출을 막지 않습니다.
        found = self._detect_glow(hsv, frame_area)
        found.extend(self._detect_color_bands(hsv, frame_area))
        if not found:
            return None, {"roi_height": roi_height, "blobs": []}

        best = max(found, key=lambda blob: blob["score"])
        return best["color"], {
            "roi_height": roi_height,
            "blobs": found,
            "best": best,
        }

    def _same_track(self, color, blob):
        if (
            color != self.track_color
            or self.track_center is None
            or self.track_radius is None
        ):
            return False
        radius_ratio = blob["radius"] / max(1.0, self.track_radius)
        if not (
            cfg.TRAFFIC_TRACK_RADIUS_MIN_RATIO
            <= radius_ratio
            <= cfg.TRAFFIC_TRACK_RADIUS_MAX_RATIO
        ):
            return False
        distance = math.hypot(
            blob["center"][0] - self.track_center[0],
            blob["center"][1] - self.track_center[1],
        )
        limit = max(
            cfg.TRAFFIC_TRACK_MIN_DISTANCE,
            cfg.TRAFFIC_TRACK_DISTANCE_RATIO
            * max(blob["radius"], self.track_radius),
        )
        return distance <= limit

    def _start_track(self, color, blob):
        self.track_color = color
        self.track_center = tuple(float(value) for value in blob["center"])
        self.track_radius = float(blob["radius"])
        self.track_hits = 1
        self.track_misses = 0

    def reset_transient_tracking(self):
        """카메라 공백 전후의 불빛이 연속 검출로 합쳐지지 않게 합니다."""
        self.track_color = None
        self.track_center = None
        self.track_radius = None
        self.track_hits = 0
        self.track_misses = 0
        self.clear_frames = 0

    def _choose_tracking_blob(self, blobs):
        """점수 1등보다 현재 위치 추적과 신호 전환 후보를 우선합니다."""
        if not blobs:
            return None

        # 빨강 정지 중에는 초록 후보를 따로 연속 확인해야 정지를 해제할 수
        # 있습니다. 반대로 초록 주행 중에는 빨강 후보를 먼저 검증합니다.
        switch_color = None
        if self.stable_color == "RED":
            switch_color = "GREEN"
        elif self.stable_color == "GREEN":
            switch_color = "RED"
        if switch_color is not None:
            switch_candidates = [
                blob for blob in blobs if blob["color"] == switch_color
            ]
            if switch_candidates:
                return max(
                    switch_candidates, key=lambda blob: blob["score"]
                )

        matching = [
            blob for blob in blobs
            if self._same_track(blob["color"], blob)
        ]
        if matching:
            return max(matching, key=lambda blob: blob["score"])
        return max(blobs, key=lambda blob: blob["score"])

    def update(self, frame):
        if not cfg.TRAFFIC_LIGHT_ENABLED:
            return {
                "raw_color": None,
                "stable_color": None,
                "action": "NONE",
                "info": {"roi_height": 0, "blobs": []},
                "track_hits": 0,
            }

        raw_color, info = self._raw_detect(frame)
        self.last_info = info
        best = self._choose_tracking_blob(info.get("blobs", []))
        if best is not None:
            raw_color = best["color"]
            info["best"] = best
        else:
            raw_color = None

        if raw_color is not None and best is not None:
            self.clear_frames = 0
            if self._same_track(raw_color, best):
                alpha = 0.70
                self.track_center = (
                    alpha * self.track_center[0]
                    + (1.0 - alpha) * best["center"][0],
                    alpha * self.track_center[1]
                    + (1.0 - alpha) * best["center"][1],
                )
                self.track_radius = (
                    alpha * self.track_radius
                    + (1.0 - alpha) * best["radius"]
                )
                self.track_hits += 1
                self.track_misses = 0
            else:
                self._start_track(raw_color, best)

            if self.track_hits >= cfg.TRAFFIC_CONFIRM_FRAMES:
                self.stable_color = self.track_color
        else:
            self.clear_frames += 1
            self.track_misses += 1
            if self.track_misses > cfg.TRAFFIC_TRACK_MAX_MISSES:
                self.track_color = None
                self.track_center = None
                self.track_radius = None
                self.track_hits = 0

            if self.stable_color == "GREEN":
                if self.clear_frames >= cfg.TRAFFIC_GREEN_CLEAR_FRAMES:
                    self.stable_color = None
            elif not (
                cfg.RED_LATCH_UNTIL_GREEN
                and self.stable_color == "RED"
            ):
                self.stable_color = None

        if self.stable_color == "RED":
            action = "STOP"
        elif self.stable_color == "GREEN":
            action = "GO"
        else:
            action = "NONE"
        return {
            "raw_color": raw_color,
            "stable_color": self.stable_color,
            "action": action,
            "info": info,
            "track_hits": self.track_hits,
        }

    @staticmethod
    def draw_debug(frame, result):
        info = result["info"]
        roi_height = info.get("roi_height", 0)
        if roi_height:
            cv2.line(
                frame,
                (0, roi_height),
                (frame.shape[1], roi_height),
                (255, 255, 0),
                1,
            )
        best = info.get("best")
        for blob in info.get("blobs", []):
            color = (0, 0, 255) if blob["color"] == "RED" else (0, 255, 0)
            thickness = 3 if blob is best else 1
            cv2.circle(frame, blob["center"], blob["radius"], color, thickness)

        action_color = (
            (0, 0, 255)
            if result["action"] == "STOP"
            else (0, 200, 0)
        )
        raw = result["raw_color"] or "NONE"
        stable = result["stable_color"] or "NONE"
        cv2.putText(
            frame,
            (
                f"LIGHT:{raw} STABLE:{stable} "
                f"HITS:{result.get('track_hits', 0)} ACTION:{result['action']}"
            ),
            (8, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            action_color,
            2,
        )
        return frame
