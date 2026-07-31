"""YOLO 없이 빨간불과 초록불을 인식하고 주행 명령으로 변환합니다."""

from collections import Counter, deque
import math

import cv2
import numpy as np

import config as cfg


HUE_BANDS = {
    "RED": [(0, 8), (170, 179)],
    "GREEN": [(75, 95)],
}

HALO_BANDS = {
    "RED": [(0, 35), (160, 179)],
    "GREEN": [(50, 100)],
}


def _in_hue_bands(hue, bands):
    result = np.zeros(hue.shape, dtype=bool)
    for minimum, maximum in bands:
        result |= (hue >= minimum) & (hue <= maximum)
    return result


class TrafficLightController:
    """여러 프레임의 신호등 결과를 안정적인 정지·출발 명령으로 변환합니다."""

    def __init__(self):
        self.history = deque(maxlen=cfg.TRAFFIC_VOTE_WINDOW)
        self.stable_color = None
        self.last_info = None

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
            "circularity": (
                4.0 * math.pi * area / (perimeter * perimeter)
            ),
            "fill_ratio": area / (math.pi * radius * radius),
            "solidity": cv2.contourArea(contour) / area,
        }

    def _detect_glow(self, hsv, frame_area):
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
            if blob["area"] < frame_area * cfg.TRAFFIC_MIN_AREA_RATIO:
                continue
            if (
                blob["circularity"] < 0.60
                or blob["fill_ratio"] < 0.60
                or blob["radius"] > min(hue.shape) * 0.20
            ):
                continue

            center = blob["center"]
            radius = blob["radius"]
            ring_mask = np.zeros(hue.shape, dtype=np.uint8)
            cv2.circle(ring_mask, center, int(radius * 1.7), 255, -1)
            cv2.circle(ring_mask, center, int(radius * 1.1), 0, -1)
            ring = (
                (ring_mask > 0)
                & (saturation >= 100)
                & (value >= 120)
            )
            votes = {
                color: int(
                    (_in_hue_bands(hue, bands) & ring).sum()
                )
                for color, bands in HALO_BANDS.items()
            }
            total = votes["RED"] + votes["GREEN"]
            if total < 30:
                continue
            color = "RED" if votes["RED"] >= votes["GREEN"] else "GREEN"
            if votes[color] / total < 0.60:
                continue
            ring_area = math.pi * radius * radius * (1.7 ** 2 - 1.1 ** 2)
            if votes[color] / max(1.0, ring_area) < 0.30:
                continue

            blob.update({
                "color": color,
                "passed": True,
                "mode": "glow",
            })
            found.append(blob)
        return found

    def _detect_color_bands(self, hsv, frame_area):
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
            mask = (
                (candidate & (value >= threshold)).astype(np.uint8) * 255
            )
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
                if blob["area"] < frame_area * cfg.TRAFFIC_MIN_AREA_RATIO:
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
                if patch_value < 0.75 * frame_max:
                    continue
                blob.update({
                    "color": color,
                    "passed": True,
                    "mode": "band",
                })
                found.append(blob)
        return found

    def _raw_detect(self, frame):
        roi_height = max(1, int(frame.shape[0] * cfg.TRAFFIC_ROI_RATIO))
        hsv = cv2.cvtColor(frame[:roi_height, :], cv2.COLOR_BGR2HSV)
        frame_area = frame.shape[0] * frame.shape[1]

        found = self._detect_glow(hsv, frame_area)
        if not found:
            found = self._detect_color_bands(hsv, frame_area)
        if not found:
            return None, {
                "roi_height": roi_height,
                "blobs": [],
            }

        red = [blob for blob in found if blob["color"] == "RED"]
        candidates = red if red else found
        best = max(candidates, key=lambda blob: blob["area"])
        return best["color"], {
            "roi_height": roi_height,
            "blobs": found,
            "best": best,
        }

    def update(self, frame):
        if not cfg.TRAFFIC_LIGHT_ENABLED:
            return {
                "raw_color": None,
                "stable_color": None,
                "action": "NONE",
                "info": {"roi_height": 0, "blobs": []},
            }

        raw_color, info = self._raw_detect(frame)
        self.last_info = info
        self.history.append(raw_color)
        counts = Counter(
            color for color in self.history if color is not None
        )
        red_confirmed = counts["RED"] >= cfg.TRAFFIC_VOTE_COUNT
        green_confirmed = counts["GREEN"] >= cfg.TRAFFIC_VOTE_COUNT

        if red_confirmed:
            self.stable_color = "RED"
        elif green_confirmed:
            self.stable_color = "GREEN"
        elif not counts and not (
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
        for blob in info.get("blobs", []):
            color = (
                (0, 0, 255)
                if blob["color"] == "RED"
                else (0, 255, 0)
            )
            cv2.circle(
                frame,
                blob["center"],
                blob["radius"],
                color,
                3,
            )
        action_color = (
            (0, 0, 255)
            if result["action"] == "STOP"
            else (0, 200, 0)
        )
        raw = result["raw_color"] or "NONE"
        cv2.putText(
            frame,
            f"LIGHT:{raw} ACTION:{result['action']}",
            (8, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            action_color,
            2,
        )
        return frame
