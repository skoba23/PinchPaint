"""View composition and transparent PNG export tests."""

import cv2
import numpy as np

from src.canvas_renderer import (
    HEADER_HEIGHT,
    MARGIN,
    PANEL_GAP,
    ViewState,
    compose_views,
    save_rgba_png,
)
from src.drawing_engine import DrawingEngine


def test_composed_view_has_header_panels_and_footer():
    camera = np.zeros((200, 320, 3), dtype=np.uint8)
    ink = np.zeros((200, 320, 4), dtype=np.uint8)
    display = compose_views(camera, ink, ViewState())
    assert display.shape == (64 + 200 + 54, 320 * 2 + PANEL_GAP + MARGIN * 2, 3)


def test_ink_is_shown_on_the_canvas_panel_but_not_the_camera_panel():
    camera = np.zeros((200, 320, 3), dtype=np.uint8)
    ink = np.zeros((200, 320, 4), dtype=np.uint8)
    ink[40, 50] = (255, 0, 0, 255)
    display = compose_views(camera, ink, ViewState())
    canvas_x = MARGIN + 320 + PANEL_GAP
    assert tuple(display[HEADER_HEIGHT + 40, canvas_x + 50]) == (0, 0, 255)
    assert tuple(display[HEADER_HEIGHT + 40, MARGIN + 50]) == (0, 0, 0)


def test_help_overlay_changes_the_view():
    camera = np.zeros((200, 320, 3), dtype=np.uint8)
    ink = np.zeros((200, 320, 4), dtype=np.uint8)
    normal = compose_views(camera, ink, ViewState())
    help_view = compose_views(camera, ink, ViewState(show_help=True))
    assert not np.array_equal(normal, help_view)


def test_transparent_png_keeps_colour_and_alpha(tmp_path):
    ink = np.zeros((50, 60, 4), dtype=np.uint8)
    ink[10, 20] = (255, 0, 0, 255)
    path = save_rgba_png(ink, tmp_path / "art.png")
    loaded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert loaded.shape == (50, 60, 4)
    assert tuple(loaded[10, 20]) == (0, 0, 255, 255)  # BGRA
    assert loaded[0, 0, 3] == 0


def test_legacy_alpha_only_input_still_exports(tmp_path):
    ink = np.zeros((40, 40), dtype=np.uint8)
    ink[5, 5] = 255
    path = save_rgba_png(ink, tmp_path / "mask.png")
    loaded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert tuple(loaded[5, 5]) == (255, 255, 255, 255)


def test_canvas_cache_is_refreshed_when_the_ink_revision_changes():
    camera = np.zeros((200, 320, 3), dtype=np.uint8)
    ink = np.zeros((200, 320, 4), dtype=np.uint8)
    ink[40, 50] = (255, 0, 0, 255)
    first = compose_views(camera, ink, ViewState(ink_revision=1))
    ink.fill(0)
    ink[40, 50] = (0, 255, 0, 255)
    second = compose_views(camera, ink, ViewState(ink_revision=2))
    canvas_x = MARGIN + 320 + PANEL_GAP
    assert tuple(first[HEADER_HEIGHT + 40, canvas_x + 50]) == (0, 0, 255)
    assert tuple(second[HEADER_HEIGHT + 40, canvas_x + 50]) == (0, 255, 0)


def test_empty_canvas_state_does_not_need_ink():
    engine = DrawingEngine(320, 200)
    camera = np.zeros((200, 320, 3), dtype=np.uint8)
    view = compose_views(camera, engine.ink_rgba, ViewState(cursor=(10, 10)))
    assert view.shape[0] > 200
