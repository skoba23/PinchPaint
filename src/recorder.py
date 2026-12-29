"""Lightweight recording of the app window as GIF and MP4."""

from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .config import (
    RECORD_FPS,
    RECORD_JPEG_QUALITY,
    RECORD_MAX_FRAMES,
    RECORD_MAX_WIDTH,
)


@dataclass
class Recording:
    started_at: float
    frames: list[bytes]
    last_capture: float = float("-inf")

    @classmethod
    def start(cls, now: float) -> Recording:
        return cls(started_at=now, frames=[])

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    @property
    def is_full(self) -> bool:
        return len(self.frames) >= RECORD_MAX_FRAMES

    def duration(self, now: float) -> float:
        return max(0.0, now - self.started_at)

    def record(self, frame_bgr: np.ndarray, now: float) -> bool:
        """Store a frame if enough time has passed; returns True when stored."""

        if now - self.last_capture < 1.0 / RECORD_FPS:
            return False
        self.last_capture = now
        _, width = frame_bgr.shape[:2]
        if width > RECORD_MAX_WIDTH:
            scale = RECORD_MAX_WIDTH / width
            frame_bgr = cv2.resize(
                frame_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
        ok, encoded = cv2.imencode(
            ".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, RECORD_JPEG_QUALITY]
        )
        if not ok:
            return False
        self.frames.append(encoded.tobytes())
        return True


@dataclass(frozen=True)
class RecordingResult:
    gif: Path
    video: Path | None
    frames: int
    duration: float


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_recording(
    recording: Recording, output_dir: str | Path
) -> RecordingResult:
    """Encode the buffered JPEG frames into a GIF and, when possible, an MP4."""

    if not recording.frames:
        raise ValueError("There are no recorded frames to save.")

    from PIL import Image

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    stamp = _timestamp()
    gif_path = output / f"pinchpaint_{stamp}_timelapse.gif"

    images: list[Image.Image] = []
    for frame in recording.frames:
        with io.BytesIO(frame) as buffer:
            images.append(Image.open(buffer).convert("RGB").copy())

    images[0].save(
        gif_path,
        save_all=True,
        append_images=images[1:],
        duration=round(1000 / RECORD_FPS),
        loop=0,
        optimize=True,
    )

    video_path: Path | None = None
    first = cv2.imdecode(
        np.frombuffer(recording.frames[0], dtype=np.uint8), cv2.IMREAD_COLOR
    )
    if first is not None:
        height, width = first.shape[:2]
        video_candidate = output / f"pinchpaint_{stamp}_timelapse.mp4"
        writer = cv2.VideoWriter(
            str(video_candidate),
            cv2.VideoWriter_fourcc(*"mp4v"),
            RECORD_FPS,
            (width, height),
        )
        wrote_any = False
        if writer.isOpened():
            for frame in recording.frames:
                decoded = cv2.imdecode(
                    np.frombuffer(frame, dtype=np.uint8), cv2.IMREAD_COLOR
                )
                if decoded is not None:
                    writer.write(decoded)
                    wrote_any = True
        writer.release()
        if wrote_any and video_candidate.is_file() and video_candidate.stat().st_size > 0:
            video_path = video_candidate
        elif video_candidate.exists():
            video_candidate.unlink()

    return RecordingResult(
        gif=gif_path,
        video=video_path,
        frames=len(recording.frames),
        duration=len(recording.frames) / RECORD_FPS,
    )
