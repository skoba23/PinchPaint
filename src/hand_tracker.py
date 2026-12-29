from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from numpy.typing import NDArray

from .config import (
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID,
    LOW_LIGHT_THRESHOLD,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    TRACKER_MAX_WIDTH,
)

_CLAHE = cv2.createCLAHE(
    clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=(CLAHE_TILE_GRID, CLAHE_TILE_GRID)
)


def create_landmarker(model_path: Path) -> vision.HandLandmarker:
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )
    return vision.HandLandmarker.create_from_options(options)


def prepare_frame(frame_bgr: NDArray) -> NDArray:
    """Downscale for speed and gently lift shadows when the room is dark."""

    _, width = frame_bgr.shape[:2]
    if width > TRACKER_MAX_WIDTH:
        scale = TRACKER_MAX_WIDTH / width
        small = cv2.resize(frame_bgr, None, fx=scale, fy=scale)
    else:
        small = frame_bgr

    if cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean() < LOW_LIGHT_THRESHOLD:
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
        lab[..., 0] = _CLAHE.apply(lab[..., 0])
        small = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return small


def detect_landmarks(
    landmarker: vision.HandLandmarker,
    frame_bgr: NDArray,
    timestamp_ms: int,
) -> list[tuple[float, float]]:
    frame_rgb = cv2.cvtColor(prepare_frame(frame_bgr), cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = landmarker.detect_for_video(image, timestamp_ms)

    if not result.hand_landmarks:
        return []

    return [(point.x, point.y) for point in result.hand_landmarks[0]]
