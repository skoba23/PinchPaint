"""Drawing engine tests. A pinch is a point; a released pinch is None."""

from math import cos, pi, sin

import numpy as np
import pytest

from src.commands import ShapeCommand, StrokeCommand
from src.config import BRUSH_SMOOTHING, MIN_BRUSH_SPEED, PALETTE
from src.drawing_engine import DrawingEngine

WIDTH, HEIGHT = 200, 100


@pytest.fixture
def engine() -> DrawingEngine:
    return DrawingEngine(WIDTH, HEIGHT)


def draw_stroke(engine: DrawingEngine, *points: tuple[float, float]) -> None:
    for point in points:
        engine.update(point)
    engine.update(None)


def test_canvas_starts_empty(engine):
    assert not engine.has_ink
    assert not engine.ink_mask.any()


def test_moving_without_pinching_draws_nothing(engine):
    engine.update(None)
    assert engine.commands == ()
    assert not engine.ink_mask.any()


def test_stroke_starts_exactly_at_the_pinch(engine):
    engine.update((50, 40))
    command = engine.commands[-1]
    assert isinstance(command, StrokeCommand)
    assert command.points[0] == (50, 40)
    assert engine.ink_mask[40, 50] == 255  # Images are indexed [y, x].


def test_separate_strokes_are_not_connected(engine):
    draw_stroke(engine, (20, 50), (40, 50))
    draw_stroke(engine, (160, 50), (180, 50))
    assert len(engine.commands) == 2
    assert not engine.ink_mask[:, 60:140].any()


def test_smoothing_moves_part_of_the_way_to_the_hand(engine):
    engine.update((0, 50))
    engine.update((100, 50))
    x, y = engine.commands[0].points[-1]
    assert x == pytest.approx(100 * BRUSH_SMOOTHING)
    assert y == pytest.approx(50)


def test_brush_catches_up_when_the_hand_stops(engine):
    engine.update((0, 50))
    for _ in range(10):
        engine.update((100, 50))
    x, _ = engine.commands[0].points[-1]
    assert x > 98
    assert 100 - x <= MIN_BRUSH_SPEED + 0.01


def test_releasing_ends_at_the_hand_position(engine):
    engine.update((0, 50))
    engine.update((100, 50))
    engine.update(None)
    assert engine.commands[0].points[-1] == pytest.approx((100, 50))


def test_hand_tremor_is_ignored(engine):
    engine.update((50, 50))
    engine.update((50.4, 50))  # below MIN_BRUSH_SPEED
    assert len(engine.commands[-1].points) == 1
    engine.update((60, 50))
    assert len(engine.commands[-1].points) == 2


def test_faster_strokes_get_a_wider_line(engine):
    engine.update((10, 50))
    engine.update((180, 50))
    widths = engine.commands[0].widths
    assert widths[1] > widths[0]


def test_coloured_stroke_uses_the_selected_colour(engine):
    engine.color = PALETTE[2]
    engine.update((50, 40))
    assert tuple(engine.ink_rgba[40, 50, :3]) == PALETTE[2]


def test_undo_restores_the_exact_previous_drawing(engine):
    draw_stroke(engine, (20, 20), (60, 70), (90, 30))
    before = engine.ink_rgba.copy()
    draw_stroke(engine, (10, 80), (190, 10))
    engine.undo()
    assert np.array_equal(engine.ink_rgba, before)


def test_undo_and_redo_can_walk_through_the_whole_session(engine):
    for y in (20, 50, 80):
        draw_stroke(engine, (20, y), (180, y))
    assert engine.cursor == 3
    assert engine.undo() and engine.undo()
    assert engine.cursor == 1
    assert engine.redo()
    assert engine.cursor == 2
    assert engine.redo()
    assert engine.cursor == 3
    assert not engine.redo()


def test_a_new_stroke_discards_the_redo_branch(engine):
    draw_stroke(engine, (20, 50), (80, 50))
    engine.undo()
    draw_stroke(engine, (20, 20), (80, 20))
    assert engine.cursor == 1
    assert len(engine.history) == 1
    assert not engine.redo()


def test_undo_after_clear_brings_the_drawing_back(engine):
    draw_stroke(engine, (20, 20), (60, 70))
    before = engine.ink_rgba.copy()
    engine.clear()
    assert not engine.ink_mask.any()
    engine.undo()
    assert np.array_equal(engine.ink_rgba, before)


def test_clear_after_redo_is_recorded(engine):
    draw_stroke(engine, (20, 20), (60, 70))
    engine.undo()
    engine.clear()
    assert engine.cursor == 0
    assert not engine.ink_mask.any()


def test_undo_on_an_empty_canvas_is_safe(engine):
    assert not engine.undo()
    assert not engine.ink_mask.any()


def test_eraser_removes_ink_and_can_be_undone(engine):
    draw_stroke(engine, (20, 50), (180, 50))
    engine.tool = "eraser"
    draw_stroke(engine, (20, 50), (180, 50))
    assert engine.ink_mask[50, 100] == 0
    assert engine.undo()
    assert engine.ink_mask[50, 100] > 0


def test_shape_preview_is_not_in_history_until_released(engine):
    engine.tool = "line"
    engine.update((20, 20))
    engine.update((180, 80))
    assert engine.commands == ()
    assert engine.has_ink
    engine.update(None)
    command = engine.commands[-1]
    assert isinstance(command, ShapeCommand)
    assert command.kind == "line"


def test_tiny_shapes_are_discarded(engine):
    engine.tool = "rect"
    engine.update((50, 50))
    engine.update((52, 52))
    engine.update(None)
    assert engine.commands == ()
    assert not engine.has_ink


def test_auto_shape_snaps_a_closed_loop(engine):
    snap_engine = DrawingEngine(400, 400)
    snap_engine.auto_shape = True
    for index in range(64):
        angle = 2 * pi * index / 64
        snap_engine.update((200 + 80 * cos(angle), 200 + 80 * sin(angle)))
    snap_engine.update(None)
    command = snap_engine.commands[-1]
    assert isinstance(command, ShapeCommand)
    assert command.kind == "ellipse"


def test_auto_shape_is_off_by_default(engine):
    assert engine.auto_shape is False


def test_ink_rgba_cannot_be_changed_from_outside(engine):
    with pytest.raises(ValueError):
        engine.ink_rgba[0, 0, 0] = 255
    with pytest.raises(ValueError):
        engine.ink_mask[0, 0] = 255


def test_overlay_paints_the_colour_onto_the_video(engine):
    engine.color = (255, 0, 0)  # RGB red
    engine.update((50, 40))
    frame = np.full((HEIGHT, WIDTH, 3), 90, dtype=np.uint8)
    engine.overlay(frame)
    assert tuple(frame[40, 50]) == (0, 0, 255)  # OpenCV frames are BGR.
    assert (frame[0, 0] == 90).all()


def test_restore_round_trips_the_history(engine):
    draw_stroke(engine, (20, 20), (60, 70))
    draw_stroke(engine, (20, 80), (60, 30))
    history = list(engine.history)
    other = DrawingEngine(WIDTH, HEIGHT)
    other.restore(history, 1)
    assert other.cursor == 1
    assert len(other.commands) == 1
    other.redo()
    assert other.cursor == 2
