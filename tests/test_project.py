"""Session persistence tests: JSON round-trips, redo state and autosave."""

import json

import pytest

from src.commands import StrokeCommand
from src.drawing_engine import DrawingEngine
from src.project import SessionError, autosave, load_session, save_session


def draw(engine, *points):
    for point in points:
        engine.update(point)
    engine.update(None)


def test_round_trip_keeps_drawing_and_redo_history(tmp_path):
    engine = DrawingEngine(200, 100)
    draw(engine, (20, 20), (80, 70))
    draw(engine, (40, 80), (160, 30))
    engine.undo()
    path = save_session(engine, tmp_path / "session.json")

    restored = DrawingEngine(200, 100)
    load_session(restored, path)
    assert restored.cursor == 1
    assert len(restored.history) == 2
    assert restored.redo()
    assert restored.cursor == 2


def test_loading_scales_points_and_brush_widths(tmp_path):
    engine = DrawingEngine(200, 100)
    engine.brush_size = 6
    draw(engine, (10, 20), (100, 50))
    path = save_session(engine, tmp_path / "session.json")

    restored = DrawingEngine(400, 200)
    load_session(restored, path)
    command = restored.commands[0]
    assert isinstance(command, StrokeCommand)
    assert command.points[0] == pytest.approx((20, 40))
    assert command.widths[0] == pytest.approx(12)


def test_autosave_writes_json_and_png(tmp_path):
    engine = DrawingEngine(120, 90)
    draw(engine, (10, 10), (80, 60))
    session, preview = autosave(engine, tmp_path / "autosave")
    assert session.is_file()
    assert preview.is_file()
    data = json.loads(session.read_text(encoding="utf-8"))
    assert data["app"] == "PinchPaint"
    assert data["width"] == 120


def test_corrupt_session_is_reported(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(SessionError):
        load_session(DrawingEngine(100, 100), path)


def test_unknown_version_is_rejected(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"version": 99}), encoding="utf-8")
    with pytest.raises(SessionError):
        load_session(DrawingEngine(100, 100), path)
