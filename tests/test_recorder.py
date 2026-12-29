"""Timelapse recording tests using generated frames, no camera required."""

import numpy as np
import pytest
from PIL import Image

from src.config import RECORD_FPS
from src.recorder import Recording, save_recording


def make_recording() -> Recording:
    recording = Recording.start(0.0)
    for index in range(3):
        frame = np.full((120, 200, 3), 40 + index * 60, dtype=np.uint8)
        assert recording.record(frame, index * 0.2)
    return recording


def test_frames_are_rate_limited():
    recording = Recording.start(0.0)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    assert recording.record(frame, 0.0)
    assert not recording.record(frame, 0.01)
    assert recording.record(frame, 1 / RECORD_FPS + 0.001)


def test_recording_saves_a_gif_and_counts_frames(tmp_path):
    recording = make_recording()
    result = save_recording(recording, tmp_path)
    assert result.gif.is_file()
    assert result.frames == 3
    assert result.duration == pytest.approx(3 / RECORD_FPS)
    with Image.open(result.gif) as image:
        assert image.n_frames == 3


def test_mp4_is_written_when_a_codec_is_available(tmp_path):
    recording = make_recording()
    result = save_recording(recording, tmp_path)
    if result.video is not None:
        assert result.video.is_file()
        assert result.video.stat().st_size > 0


def test_saving_without_frames_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        save_recording(Recording.start(0.0), tmp_path)
