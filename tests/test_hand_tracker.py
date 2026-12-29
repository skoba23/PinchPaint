"""Hand tracker pre-processing tests that do not need the MediaPipe model."""

import numpy as np

from src.hand_tracker import prepare_frame


def brightness(frame) -> float:
    return float(frame.mean())


def test_small_frames_are_kept_at_full_size():
    frame = np.full((240, 320, 3), 120, dtype=np.uint8)
    assert prepare_frame(frame).shape == frame.shape


def test_large_frames_are_downscaled_for_the_tracker():
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    prepared = prepare_frame(frame)
    assert prepared.shape[:2] == (360, 480)


def test_dark_frames_are_brightened_for_tracking():
    frame = np.full((240, 320, 3), 12, dtype=np.uint8)
    prepared = prepare_frame(frame)
    assert brightness(prepared) > brightness(frame)


def test_bright_frames_are_left_alone():
    frame = np.full((240, 320, 3), 150, dtype=np.uint8)
    prepared = prepare_frame(frame)
    assert prepared is frame or np.array_equal(prepared, frame)
