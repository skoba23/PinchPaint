from dataclasses import dataclass
from math import hypot, pi
from time import monotonic

from .config import (
    INDEX_FINGER_MCP,
    INDEX_TIP,
    MAX_LOST_FRAMES,
    MIDDLE_FINGER_MCP,
    ONE_EURO_BETA,
    ONE_EURO_D_CUTOFF,
    ONE_EURO_MIN_CUTOFF,
    PALM_LENGTH_TO_WIDTH,
    PINCH_CONFIRM_FRAMES,
    PINCH_OFF,
    PINCH_ON,
    PINCH_RELEASE_FRAMES,
    PINKY_MCP,
    THUMB_TIP,
    WRIST,
)


class OneEuroFilter:
    """فیلتر تطبیقی: سکون = صاف شدید، حرکت سریع = تأخیر کم."""

    def __init__(
        self,
        min_cutoff: float = ONE_EURO_MIN_CUTOFF,
        beta: float = ONE_EURO_BETA,
        d_cutoff: float = ONE_EURO_D_CUTOFF,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev: float | None = None
        self.dx_prev = 0.0

    def _alpha(self, cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, x: float, dt: float) -> float:
        if self.x_prev is None or dt <= 0:
            self.x_prev = x
            return x
        dx = (x - self.x_prev) / dt
        alpha_d = self._alpha(self.d_cutoff, dt)
        dx_hat = alpha_d * dx + (1 - alpha_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        alpha = self._alpha(cutoff, dt)
        x_hat = alpha * x + (1 - alpha) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat


@dataclass(frozen=True)
class PinchState:
    drawing: bool
    ratio: float | None = None
    midpoint: tuple[float, float] | None = None


class PinchDetector:
    def __init__(self) -> None:
        self.drawing = False
        self._lost_frames = 0
        self._last_time: float | None = None

        # فیلتر برای هر نقطه کلیدی استفاده‌شده
        self._filters_x: dict[int, OneEuroFilter] = {}
        self._filters_y: dict[int, OneEuroFilter] = {}

        # شمارنده‌های تأیید
        self._on_count = 0
        self._off_count = 0

    def _get_filter(self, idx: int) -> tuple[OneEuroFilter, OneEuroFilter]:
        if idx not in self._filters_x:
            self._filters_x[idx] = OneEuroFilter()
            self._filters_y[idx] = OneEuroFilter()
        return self._filters_x[idx], self._filters_y[idx]

    def _filter_landmarks(
        self,
        landmarks: list[tuple[float, float]],
        now: float,
    ) -> list[tuple[float, float]]:
        dt = 0.033 if self._last_time is None else max(now - self._last_time, 1e-4)
        self._last_time = now

        # Only the two fingertips are filtered. Pinch decisions use the raw
        # landmarks below so a gesture reacts within a couple of frames.
        used = {THUMB_TIP, INDEX_TIP}
        out = list(landmarks)
        for idx in used:
            if idx >= len(landmarks):
                continue
            fx, fy = self._get_filter(idx)
            x, y = landmarks[idx]
            out[idx] = (fx.filter(x, dt), fy.filter(y, dt))
        return out

    def _hand_lost(self) -> PinchState:
        self._lost_frames += 1
        if self._lost_frames > MAX_LOST_FRAMES:
            self.drawing = False
            self._on_count = 0
            self._off_count = 0
        return PinchState(self.drawing)

    def update(
        self,
        landmarks: list[tuple[float, float]],
        width: int,
        height: int,
        now: float | None = None,
    ) -> PinchState:
        if now is None:
            now = monotonic()
        if len(landmarks) <= PINKY_MCP:
            return self._hand_lost()

        filtered = self._filter_landmarks(landmarks, now)

        thumb_x, thumb_y = landmarks[THUMB_TIP]
        index_x, index_y = landmarks[INDEX_TIP]
        wrist_x, wrist_y = landmarks[WRIST]
        middle_x, middle_y = landmarks[MIDDLE_FINGER_MCP]
        knuckle_x, knuckle_y = landmarks[INDEX_FINGER_MCP]
        pinky_x, pinky_y = landmarks[PINKY_MCP]

        palm_length = hypot(
            (middle_x - wrist_x) * width,
            (middle_y - wrist_y) * height,
        )
        palm_width = hypot(
            (pinky_x - knuckle_x) * width,
            (pinky_y - knuckle_y) * height,
        )
        palm_size = max(palm_length, palm_width * PALM_LENGTH_TO_WIDTH)
        if palm_size < 1.0:
            return self._hand_lost()
        self._lost_frames = 0

        tip_gap = hypot(
            (index_x - thumb_x) * width,
            (index_y - thumb_y) * height,
        )
        ratio = tip_gap / palm_size

        # تأیید چندفریمی برای جلوگیری از نوسان آستانه
        if self.drawing:
            if ratio > PINCH_OFF:
                self._off_count += 1
                if self._off_count >= PINCH_RELEASE_FRAMES:
                    self.drawing = False
                    self._off_count = 0
            else:
                self._off_count = 0
        else:
            if ratio < PINCH_ON:
                self._on_count += 1
                if self._on_count >= PINCH_CONFIRM_FRAMES:
                    self.drawing = True
                    self._on_count = 0
            else:
                self._on_count = 0

        smooth_thumb = filtered[THUMB_TIP]
        smooth_index = filtered[INDEX_TIP]
        midpoint = (
            (smooth_thumb[0] + smooth_index[0]) * width / 2,
            (smooth_thumb[1] + smooth_index[1]) * height / 2,
        )
        return PinchState(self.drawing, ratio, midpoint)