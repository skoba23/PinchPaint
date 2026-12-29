"""Build the two-panel view and export transparent PNG artwork."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from .commands import Color
from .config import (
    BRUSH_SIZE_INDEX,
    BRUSH_SIZES,
    BRUSH_THICKNESS,
    COLOR_INDEX,
    PALETTE,
    PINCH_OFF,
    PINCH_ON,
    TOOL_BRUSH,
    TOOL_ERASER,
    TOOL_LABELS,
)

HEADER_HEIGHT = 64
FOOTER_HEIGHT = 54
PANEL_GAP = 10
MARGIN = 12

BACKGROUND = (24, 24, 29)
HEADER_BACKGROUND = (25, 25, 31)
FOOTER_BACKGROUND = (22, 22, 27)
BORDER = (56, 56, 67)
TEXT = (232, 232, 238)
MUTED = (150, 150, 162)
ACCENT = (80, 200, 255)  # BGR, warm amber


@dataclass(frozen=True)
class ViewState:
    drawing: bool = False
    fps: float = 0.0
    tool: str = TOOL_BRUSH
    color: Color = PALETTE[COLOR_INDEX]
    brush_size: float = BRUSH_THICKNESS
    color_index: int = COLOR_INDEX
    brush_index: int = BRUSH_SIZE_INDEX
    ratio: float | None = None
    auto_shape: bool = False
    recording_seconds: float | None = None
    cursor: tuple[float, float] | None = None
    show_help: bool = False
    message: str = ""
    message_color: tuple[int, int, int] = (232, 232, 238)
    undo_depth: int = 0
    redo_depth: int = 0
    ink_revision: int | None = None


def _bgr(color: Color) -> tuple[int, int, int]:
    return color[2], color[1], color[0]


def _text_size(text: str, scale: float, thickness: int = 1, font: int = cv2.FONT_HERSHEY_SIMPLEX):
    (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
    return width, height, baseline


def _rounded_rectangle(
    image: NDArray[np.uint8],
    x: int,
    y: int,
    width: int,
    height: int,
    radius: int,
    color: tuple[int, int, int],
) -> None:
    radius = max(0, min(radius, width // 2, height // 2))
    if radius == 0:
        cv2.rectangle(image, (x, y), (x + width, y + height), color, -1)
        return
    cv2.rectangle(image, (x + radius, y), (x + width - radius, y + height), color, -1)
    cv2.rectangle(image, (x, y + radius), (x + width, y + height - radius), color, -1)
    for center_x in (x + radius, x + width - radius):
        for center_y in (y + radius, y + height - radius):
            cv2.circle(image, (center_x, center_y), radius, color, -1, cv2.LINE_AA)


def _color_dot(
    image: NDArray[np.uint8],
    center: tuple[int, int],
    radius: int,
    color: Color,
    border: tuple[int, int, int] = (205, 205, 215),
) -> None:
    cv2.circle(image, center, radius + 1, border, -1, cv2.LINE_AA)
    cv2.circle(image, center, radius, _bgr(color), -1, cv2.LINE_AA)


def _pill(
    image: NDArray[np.uint8],
    x: int,
    y: int,
    width: int,
    height: int,
    text: str,
    foreground: tuple[int, int, int],
    background: tuple[int, int, int],
    *,
    dot: tuple[int, int, int] | None = None,
    dot_color: Color | None = None,
    scale: float = 0.48,
) -> None:
    _rounded_rectangle(image, x, y, width, height, height // 2, background)
    text_width, text_height, _ = _text_size(text, scale)
    content_width = text_width + (14 if dot is not None or dot_color is not None else 0)
    start_x = x + max(10, (width - content_width) // 2)
    if dot is not None or dot_color is not None:
        if dot_color is not None:
            _color_dot(image, (start_x + 4, y + height // 2), 4, dot_color)
        else:
            cv2.circle(
                image, (start_x + 4, y + height // 2), 4, dot, -1, cv2.LINE_AA
            )
        start_x += 14
    baseline = y + (height + text_height) // 2
    cv2.putText(
        image, text, (start_x, baseline), cv2.FONT_HERSHEY_SIMPLEX,
        scale, foreground, 1, cv2.LINE_AA,
    )


def _time_label(seconds: float) -> str:
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes}:{seconds:02d}"


_CANVAS_CACHE: OrderedDict[tuple, NDArray[np.uint8]] = OrderedDict()


def _cached_canvas(
    ink_rgba: NDArray[np.uint8],
    bounds: tuple[int, int, int, int],
    revision: int | None,
    width: int,
    height: int,
) -> NDArray[np.uint8]:
    background = _checkerboard(width, height)
    if revision is None:
        if bounds[2] == 0 or bounds[3] == 0:
            return background.copy()
        return _ink_over(ink_rgba, background, bounds)

    key = (ink_rgba.ctypes.data, width, height, revision)
    cached = _CANVAS_CACHE.get(key)
    if cached is not None:
        _CANVAS_CACHE.move_to_end(key)
        return cached
    if bounds[2] == 0 or bounds[3] == 0:
        view = background.copy()
    else:
        view = _ink_over(ink_rgba, background, bounds)
    _CANVAS_CACHE[key] = view
    if len(_CANVAS_CACHE) > 3:
        _CANVAS_CACHE.popitem(last=False)
    return view


@lru_cache(maxsize=4)
def _checkerboard(width: int, height: int) -> NDArray[np.uint8]:
    cell = 20
    rows, columns = np.indices((height // cell + 1, width // cell + 1))
    parity = ((rows + columns) % 2).astype(bool)
    dark = np.array((34, 34, 40), dtype=np.uint8)
    light = np.array((42, 42, 49), dtype=np.uint8)
    board = np.where(parity[..., None], light, dark).astype(np.uint8)
    board = np.repeat(board, cell, axis=0)[:height]
    board = np.repeat(board, cell, axis=1)[:, :width]
    return board


def _ink_over(
    ink_rgba: NDArray[np.uint8],
    background: NDArray[np.uint8],
    bounds: tuple[int, int, int, int] | None = None,
) -> NDArray[np.uint8]:
    if bounds is None:
        x, y, width, height = cv2.boundingRect(ink_rgba[..., 3])
    else:
        x, y, width, height = bounds

    output = background.copy()
    if width == 0 or height == 0:
        return output
    region = ink_rgba[y : y + height, x : x + width]
    alpha = region[..., 3].astype(np.float32) / 255.0
    ink_bgr = region[..., :3][..., ::-1].astype(np.float32)
    target = output[y : y + height, x : x + width]
    target[:] = np.clip(
        target.astype(np.float32) * (1.0 - alpha[..., None])
        + ink_bgr * alpha[..., None],
        0.0,
        255.0,
    ).astype(np.uint8)
    return output


def _draw_header(display: NDArray[np.uint8], state: ViewState) -> None:
    width = display.shape[1]
    display[:HEADER_HEIGHT] = HEADER_BACKGROUND
    cv2.line(display, (0, HEADER_HEIGHT - 1), (width, HEADER_HEIGHT - 1), BORDER, 1)

    _rounded_rectangle(display, MARGIN, 14, 36, 36, 10, ACCENT)
    cv2.putText(
        display, "P", (MARGIN + 11, 42), cv2.FONT_HERSHEY_DUPLEX,
        0.9, (26, 26, 30), 2, cv2.LINE_AA,
    )
    title_x = MARGIN + 48
    cv2.putText(
        display, "PINCHPAINT", (title_x, 32), cv2.FONT_HERSHEY_DUPLEX,
        0.78, TEXT, 1, cv2.LINE_AA,
    )
    cv2.putText(
        display, "TOUCHLESS DRAWING STUDIO", (title_x + 1, 51),
        cv2.FONT_HERSHEY_SIMPLEX, 0.37, MUTED, 1, cv2.LINE_AA,
    )

    history = f"UNDO {state.undo_depth}   REDO {state.redo_depth}"
    cv2.putText(
        display, history, (title_x + 258, 43), cv2.FONT_HERSHEY_SIMPLEX,
        0.4, (128, 128, 140), 1, cv2.LINE_AA,
    )

    right = width - MARGIN
    fps_text = f"{state.fps:.0f} FPS"
    fps_width, _, _ = _text_size(fps_text, 0.5)
    cv2.putText(
        display, fps_text, (right - fps_width, 40), cv2.FONT_HERSHEY_SIMPLEX,
        0.5, MUTED, 1, cv2.LINE_AA,
    )
    right -= fps_width + 16

    status_text = "DRAWING" if state.drawing else "READY"
    status_right = right
    status_width = 126
    status_x = status_right - status_width
    if state.drawing:
        _pill(
            display, status_x, 16, status_width, 32, status_text,
            (165, 240, 175), (28, 64, 38), dot=(85, 220, 110),
        )
    else:
        _pill(
            display, status_x, 16, status_width, 32, status_text,
            (195, 195, 205), (42, 42, 49), dot=(130, 130, 142),
        )
    right = status_x - 10

    if state.recording_seconds is not None:
        rec_width = 128
        rec_x = right - rec_width
        _pill(
            display, rec_x, 16, rec_width, 32,
            f"REC {_time_label(state.recording_seconds)}",
            (255, 180, 180), (76, 26, 29), dot=(80, 80, 245),
        )
        right = rec_x - 10

    snap_text = "SNAP ON" if state.auto_shape else "SNAP OFF"
    snap_width = 116
    snap_x = right - snap_width
    if state.auto_shape:
        _pill(
            display, snap_x, 16, snap_width, 32, snap_text,
            (255, 214, 130), (62, 48, 22),
        )
    else:
        _pill(
            display, snap_x, 16, snap_width, 32, snap_text,
            (150, 150, 162), (38, 38, 45),
        )
    right = snap_x - 10

    tool_text = f"{TOOL_LABELS.get(state.tool, state.tool.upper())} {int(state.brush_size)}"
    tool_width = 140
    tool_x = max(title_x + 420, right - tool_width)
    _pill(
        display, tool_x, 16, tool_width, 32, tool_text,
        (225, 225, 235), (39, 39, 46), dot_color=state.color,
    )


def _draw_footer(display: NDArray[np.uint8], state: ViewState) -> None:
    footer_y = display.shape[0] - FOOTER_HEIGHT
    display[footer_y:] = FOOTER_BACKGROUND
    cv2.line(display, (0, footer_y), (display.shape[1], footer_y), BORDER, 1)

    label_scale = 0.38
    cv2.putText(
        display, "COLOR", (MARGIN, footer_y + 24), cv2.FONT_HERSHEY_SIMPLEX,
        label_scale, MUTED, 1, cv2.LINE_AA,
    )
    swatch_start = MARGIN + 58
    swatch_spacing = 27
    swatch_y = footer_y + 20
    for index, color in enumerate(PALETTE):
        center = (swatch_start + index * swatch_spacing, swatch_y)
        cv2.circle(display, center, 13, (46, 46, 54), -1, cv2.LINE_AA)
        cv2.circle(display, center, 11, _bgr(color), -1, cv2.LINE_AA)
        if index == state.color_index:
            cv2.circle(display, center, 14, ACCENT, 2, cv2.LINE_AA)
        key = str(index + 1) if index < 9 else "0"
        key_width, _, _ = _text_size(key, 0.31)
        cv2.putText(
            display, key, (center[0] - key_width // 2, footer_y + 47),
            cv2.FONT_HERSHEY_SIMPLEX, 0.31, (145, 145, 158), 1, cv2.LINE_AA,
        )

    size_label_x = swatch_start + len(PALETTE) * swatch_spacing + 12
    cv2.putText(
        display, "SIZE", (size_label_x, footer_y + 24), cv2.FONT_HERSHEY_SIMPLEX,
        label_scale, MUTED, 1, cv2.LINE_AA,
    )
    size_start = size_label_x + 52
    size_spacing = 34
    for index, size in enumerate(BRUSH_SIZES):
        center = (size_start + index * size_spacing, swatch_y)
        cv2.circle(display, center, 14, (43, 43, 50), -1, cv2.LINE_AA)
        inner = max(2, round(size * 0.48))
        cv2.circle(display, center, inner, (205, 205, 215), -1, cv2.LINE_AA)
        if index == state.brush_index:
            cv2.circle(display, center, 15, ACCENT, 2, cv2.LINE_AA)

    hint_x = size_start + len(BRUSH_SIZES) * size_spacing + 25
    hints = (
        "B brush   E eraser   L line   R rect   O oval   A snap   [ ] size",
        "Z undo   Y redo   C clear   S save PNG   V save SVG   G record   D landmarks   F fullscreen   H help   Q quit",
    )
    for line_index, hint in enumerate(hints):
        cv2.putText(
            display, hint, (hint_x, footer_y + 23 + line_index * 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (136, 136, 149), 1, cv2.LINE_AA,
        )


def _draw_ratio_meter(
    display: NDArray[np.uint8],
    state: ViewState,
    panel_x: int,
    panel_y: int,
    panel_h: int,
) -> None:
    x = panel_x + 10
    y = panel_y + panel_h - 46
    width = 286
    height = 36
    _rounded_rectangle(display, x, y, width, height, 10, (21, 21, 26))
    cv2.circle(display, (x + 14, y + 18), 4, (70, 70, 82), -1, cv2.LINE_AA)
    if state.ratio is None:
        cv2.putText(
            display, "NO HAND", (x + 25, y + 23), cv2.FONT_HERSHEY_SIMPLEX,
            0.42, (160, 160, 172), 1, cv2.LINE_AA,
        )
        return

    color = (95, 225, 125) if state.drawing else (190, 190, 202)
    cv2.putText(
        display, f"PINCH {state.ratio:.2f}", (x + 25, y + 23),
        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA,
    )
    bar_x = x + 145
    bar_y = y + 17
    bar_width = 124
    cv2.rectangle(
        display, (bar_x, bar_y), (bar_x + bar_width, bar_y + 5),
        (52, 52, 61), -1,
    )
    fraction = min(max(state.ratio / 0.6, 0.0), 1.0)
    cv2.rectangle(
        display, (bar_x, bar_y),
        (bar_x + round(bar_width * fraction), bar_y + 5),
        (90, 210, 120) if state.drawing else (160, 160, 172), -1,
    )
    for threshold in (PINCH_ON, PINCH_OFF):
        tick_x = bar_x + round(bar_width * min(threshold / 0.6, 1.0))
        cv2.line(
            display, (tick_x, bar_y - 3), (tick_x, bar_y + 8),
            (205, 205, 215), 1, cv2.LINE_AA,
        )


def _draw_cursor(
    display: NDArray[np.uint8],
    state: ViewState,
    panel_x: int,
    panel_y: int,
    panel_width: int,
    panel_height: int,
) -> None:
    if state.cursor is None:
        return
    radius = max(6, round(state.brush_size / 2) + 1)
    px = panel_x + round(state.cursor[0])
    py = panel_y + round(state.cursor[1])
    px = max(panel_x + radius + 2, min(panel_x + panel_width - radius - 2, px))
    py = max(panel_y + radius + 2, min(panel_y + panel_height - radius - 2, py))

    color = (220, 220, 228) if state.tool == TOOL_ERASER else _bgr(state.color)
    cv2.circle(display, (px, py), radius + 2, (15, 15, 18), 4, cv2.LINE_AA)
    cv2.circle(display, (px, py), radius, color, 2, cv2.LINE_AA)
    cv2.circle(display, (px, py), 3, (245, 245, 250), -1, cv2.LINE_AA)
    if state.tool == TOOL_ERASER:
        cv2.line(
            display, (px - radius + 3, py - radius + 3),
            (px + radius - 3, py + radius - 3), (220, 220, 228), 2, cv2.LINE_AA,
        )


def _draw_panel_label(
    display: NDArray[np.uint8],
    panel_x: int,
    panel_y: int,
    text: str,
    dot_color: tuple[int, int, int],
) -> None:
    width, _, _ = _text_size(text, 0.42)
    x = panel_x + 10
    y = panel_y + 10
    _rounded_rectangle(display, x, y, width + 42, 27, 9, (22, 22, 27))
    cv2.circle(display, (x + 13, y + 14), 4, dot_color, -1, cv2.LINE_AA)
    cv2.putText(
        display, text, (x + 24, y + 18), cv2.FONT_HERSHEY_SIMPLEX,
        0.42, (225, 225, 232), 1, cv2.LINE_AA,
    )


def _draw_help(display: NDArray[np.uint8]) -> NDArray[np.uint8]:
    height, width = display.shape[:2]
    box_width = min(width - 80, 860)
    box_height = 420
    x = (width - box_width) // 2
    y = (height - box_height) // 2

    shade = display.copy()
    _rounded_rectangle(shade, x, y, box_width, box_height, 18, (15, 15, 19))
    display = cv2.addWeighted(shade, 0.93, display, 0.07, 0)

    cv2.putText(
        display, "CONTROLS", (x + 32, y + 46), cv2.FONT_HERSHEY_DUPLEX,
        0.78, TEXT, 1, cv2.LINE_AA,
    )
    cv2.putText(
        display, "Keyboard-first. H closes this panel.", (x + 32, y + 68),
        cv2.FONT_HERSHEY_SIMPLEX, 0.4, MUTED, 1, cv2.LINE_AA,
    )
    accent = (80, 200, 255)
    cv2.putText(
        display, "Pinch thumb and index finger to draw; open them to finish.",
        (x + 32, y + box_height - 26), cv2.FONT_HERSHEY_SIMPLEX,
        0.43, accent, 1, cv2.LINE_AA,
    )

    left = (
        ("B", "Brush"),
        ("E", "Eraser"),
        ("L", "Line"),
        ("R", "Rectangle"),
        ("O", "Oval"),
        ("1 ... 0", "Colour palette"),
        ("[  ]", "Brush size"),
        ("A", "Auto-shape snap"),
    )
    right = (
        ("Z / Ctrl+Z", "Undo"),
        ("Y", "Redo"),
        ("C", "Clear (undoable)"),
        ("S", "Save PNG"),
        ("V", "Save SVG"),
        ("G", "Start / stop GIF + MP4"),
        ("D", "Show hand landmarks"),
        ("H", "Toggle this help"),
        ("F", "Fullscreen presentation"),
        ("Q / Esc", "Quit"),
    )
    column_gap = 36
    column_width = (box_width - 64 - column_gap) // 2
    for column, rows in enumerate((left, right)):
        column_x = x + 32 + column * (column_width + column_gap)
        for row, (key, description) in enumerate(rows):
            row_y = y + 108 + row * 29
            cv2.putText(
                display, key, (column_x, row_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.46, accent, 1, cv2.LINE_AA,
            )
            cv2.putText(
                display, description, (column_x + 118, row_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, TEXT, 1, cv2.LINE_AA,
            )
    return display


def compose_views(
    camera_frame: NDArray[np.uint8],
    ink_rgba: NDArray[np.uint8],
    state: ViewState | None = None,
) -> NDArray[np.uint8]:
    """Build the complete window image (header, camera, canvas, footer)."""

    if state is None:
        state = ViewState()

    height, width = camera_frame.shape[:2]
    canvas_width = width * 2 + PANEL_GAP + MARGIN * 2
    canvas_height = HEADER_HEIGHT + height + FOOTER_HEIGHT
    display = np.empty((canvas_height, canvas_width, 3), dtype=np.uint8)
    display[:] = BACKGROUND

    _draw_header(display, state)
    _draw_footer(display, state)

    left_x = MARGIN
    right_x = MARGIN + width + PANEL_GAP
    panel_y = HEADER_HEIGHT

    display[panel_y : panel_y + height, left_x : left_x + width] = camera_frame

    ink_bounds = cv2.boundingRect(ink_rgba[..., 3])
    has_ink = ink_bounds[2] > 0 and ink_bounds[3] > 0
    canvas_view = _cached_canvas(
        ink_rgba, ink_bounds, state.ink_revision, width, height
    )
    display[panel_y : panel_y + height, right_x : right_x + width] = canvas_view

    cv2.rectangle(
        display, (left_x - 1, panel_y - 1),
        (left_x + width, panel_y + height), BORDER, 1,
    )
    cv2.rectangle(
        display, (right_x - 1, panel_y - 1),
        (right_x + width, panel_y + height), BORDER, 1,
    )

    _draw_panel_label(
        display, left_x, panel_y, "LIVE CAMERA", (80, 220, 110)
    )
    _draw_panel_label(
        display, right_x, panel_y, "DRAWING CANVAS", (80, 200, 255)
    )

    if not has_ink:
        prompt = "Pinch to draw"
        prompt_width, _, _ = _text_size(prompt, 0.82)
        cv2.putText(
            display, prompt,
            (right_x + (width - prompt_width) // 2, panel_y + height // 2),
            cv2.FONT_HERSHEY_DUPLEX, 0.82, (105, 105, 118), 1, cv2.LINE_AA,
        )
        sub = "Your artwork will appear here"
        sub_width, _, _ = _text_size(sub, 0.42)
        cv2.putText(
            display, sub,
            (right_x + (width - sub_width) // 2, panel_y + height // 2 + 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (82, 82, 94), 1, cv2.LINE_AA,
        )

    _draw_ratio_meter(display, state, left_x, panel_y, height)
    _draw_cursor(display, state, left_x, panel_y, width, height)

    if state.message:
        text_width, _, _ = _text_size(state.message, 0.42)
        toast_width = min(width - 20, text_width + 28)
        toast_x = right_x + width - toast_width - 10
        toast_y = panel_y + height - 44
        _rounded_rectangle(display, toast_x, toast_y, toast_width, 32, 10, (30, 30, 36))
        cv2.putText(
            display, state.message, (toast_x + 14, toast_y + 21),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, state.message_color, 1, cv2.LINE_AA,
        )

    if state.show_help:
        display = _draw_help(display)

    return display


def save_rgba_png(ink_rgba: NDArray[np.uint8], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if ink_rgba.ndim == 2:
        artwork = np.full((*ink_rgba.shape, 4), 255, dtype=np.uint8)
        artwork[..., 3] = ink_rgba
    else:
        artwork = cv2.cvtColor(np.ascontiguousarray(ink_rgba), cv2.COLOR_RGBA2BGRA)
    if not cv2.imwrite(str(target), artwork):
        raise OSError(f"Could not write {target}")
    return target


def save_artwork(ink_rgba: NDArray[np.uint8], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = output_dir / f"pinchpaint_{timestamp}.png"
    return save_rgba_png(ink_rgba, path)
