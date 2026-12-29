"""Pinch detection tests. They use made-up hands, so no camera is needed."""

import pytest

from src.config import (
    INDEX_FINGER_MCP,
    INDEX_TIP,
    MAX_LOST_FRAMES,
    MIDDLE_FINGER_MCP,
    PINCH_OFF,
    PINCH_ON,
    PINKY_MCP,
    THUMB_TIP,
    WRIST,
)
from src.gesture_detector import OneEuroFilter, PinchDetector, PinchState

WIDTH, HEIGHT = 640, 480
NO_HAND: list[tuple[float, float]] = []

CLOSED = PINCH_ON - 0.05
BETWEEN = (PINCH_ON + PINCH_OFF) / 2
OPEN = PINCH_OFF + 0.05


def make_hand(
    ratio: float,
    palm_length: float = 100,
    palm_width: float = 70,
    scale: float = 1,
) -> list[tuple[float, float]]:
    """Build a hand whose fingertip gap is `ratio` times an upright 100 px palm."""

    pixels = {
        WRIST: (0, 0),
        MIDDLE_FINGER_MCP: (0, -palm_length),
        INDEX_FINGER_MCP: (-palm_width / 2, -palm_length),
        PINKY_MCP: (palm_width / 2, -palm_length),
        THUMB_TIP: (0, -150),
        INDEX_TIP: (ratio * 100, -150),
    }
    landmarks = [(0.0, 0.0)] * 21
    for index, (x, y) in pixels.items():
        # MediaPipe reports positions as fractions of the image size.
        landmarks[index] = ((300 + x * scale) / WIDTH, (400 + y * scale) / HEIGHT)
    return landmarks



class HandDriver:
    """Feed hands with a fake clock so the filters behave deterministically."""

    def __init__(self) -> None:
        self.detector = PinchDetector()
        self.now = 0.0

    def update(self, hand: list[tuple[float, float]]) -> PinchState:
        self.now += 0.033
        return self.detector.update(hand, WIDTH, HEIGHT, self.now)

    def until(self, hand: list[tuple[float, float]], frame_count: int) -> PinchState:
        state: PinchState | None = None
        for _ in range(frame_count):
            state = self.update(hand)
        assert state is not None
        return state


def test_open_hand_does_not_draw():
    assert not HandDriver().update(make_hand(OPEN)).drawing


def test_pinch_starts_and_release_stops_drawing():
    driver = HandDriver()
    assert driver.until(make_hand(CLOSED), 2).drawing
    assert not driver.until(make_hand(OPEN), 2).drawing


def test_pinch_needs_two_frames_so_one_bad_frame_does_not_flicker():
    driver = HandDriver()
    assert not driver.update(make_hand(CLOSED)).drawing
    assert driver.update(make_hand(CLOSED)).drawing
    assert driver.update(make_hand(OPEN)).drawing
    assert not driver.update(make_hand(OPEN)).drawing


def test_gap_between_thresholds_keeps_the_current_state():
    driver = HandDriver()
    assert not driver.until(make_hand(BETWEEN), 3).drawing
    assert driver.until(make_hand(CLOSED), 2).drawing
    assert driver.until(make_hand(BETWEEN), 3).drawing


@pytest.mark.parametrize("scale", [0.4, 1, 2])
def test_distance_from_camera_does_not_change_the_ratio(scale):
    state = HandDriver().update(make_hand(CLOSED, scale=scale))
    assert state.ratio == pytest.approx(CLOSED)


def test_brush_is_halfway_between_the_fingertips():
    state = HandDriver().update(make_hand(0.2))
    assert state.midpoint == pytest.approx((310, 250))


def test_tilting_the_hand_keeps_drawing():
    driver = HandDriver()
    assert driver.until(make_hand(CLOSED), 2).drawing
    assert driver.update(make_hand(CLOSED, palm_length=40)).drawing


def test_briefly_losing_the_hand_keeps_drawing():
    driver = HandDriver()
    assert driver.until(make_hand(CLOSED), 2).drawing
    assert driver.until(NO_HAND, MAX_LOST_FRAMES).drawing


def test_losing_the_hand_for_longer_stops_drawing():
    driver = HandDriver()
    assert driver.until(make_hand(CLOSED), 2).drawing
    assert not driver.until(NO_HAND, MAX_LOST_FRAMES + 1).drawing


def test_one_euro_filter_smooths_a_jump():
    filter_ = OneEuroFilter(min_cutoff=1.0, beta=0.0, d_cutoff=1.0)
    assert filter_.filter(0.0, 0.033) == 0.0
    jumped = filter_.filter(1.0, 0.033)
    assert 0.0 < jumped < 1.0
    assert filter_.filter(1.0, 0.033) > jumped
