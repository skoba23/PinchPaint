"""Colour drawing surface with brush/eraser strokes, shapes and history."""

from __future__ import annotations

from math import floor, hypot
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from .commands import (
    ClearCommand,
    Color,
    Command,
    Point,
    ShapeCommand,
    StrokeCommand,
)
from .config import (
    BRUSH_SMOOTHING,
    BRUSH_THICKNESS,
    COLOR_INDEX,
    DYNAMIC_BRUSH,
    MIN_BRUSH_SPEED,
    MIN_SHAPE_SIZE,
    PALETTE,
    SHAPE_TOOLS,
    SPEED_WIDTH_GAIN,
    SPEED_WIDTH_REFERENCE,
    TOOL_BRUSH,
)
from .shape_recognition import recognize_shape
from .shapes import shape_points


def to_pixel(point: Point) -> tuple[int, int]:
    return round(point[0]), round(point[1])


class DrawingEngine:
    """Keeps strokes as commands so undo, vector export and replay stay exact."""

    def __init__(
        self,
        width: int,
        height: int,
        *,
        brush_size: float = BRUSH_THICKNESS,
        color: Color = PALETTE[COLOR_INDEX],
        tool: str = TOOL_BRUSH,
    ) -> None:
        self.width = width
        self.height = height
        self._ink = np.zeros((height, width, 4), dtype=np.uint8)

        self._commands: list[Command] = []
        self._cursor = 0
        self._active_stroke: StrokeCommand | None = None
        self._last_raw: Point | None = None

        self._active_shape: ShapeCommand | None = None
        self._shape_base: NDArray[np.uint8] | None = None

        self._brush_size = float(brush_size)
        self._color: Color = color
        self._tool = tool
        self._auto_shape = False
        self._revision = 0

    # ------------------------------------------------------------------ state
    @property
    def ink_rgba(self) -> NDArray[np.uint8]:
        """Non-writeable RGBA image in RGB channel order."""

        ink = self._ink.view()
        ink.flags.writeable = False
        return ink

    @property
    def ink_mask(self) -> NDArray[np.uint8]:
        """Alpha channel, kept for simple consumers and backwards compatibility."""

        mask = self._ink[..., 3].view()
        mask.flags.writeable = False
        return mask

    @property
    def commands(self) -> tuple[Command, ...]:
        """Commands currently visible (redo history is not included)."""

        return tuple(self._commands[: self._cursor])

    @property
    def history(self) -> tuple[Command, ...]:
        return tuple(self._commands)

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def has_ink(self) -> bool:
        return bool(self._ink[..., 3].any())

    @property
    def tool(self) -> str:
        return self._tool

    @tool.setter
    def tool(self, value: str) -> None:
        self.set_tool(value)

    @property
    def color(self) -> Color:
        return self._color

    @color.setter
    def color(self, value: Color) -> None:
        self.set_color(value)

    @property
    def brush_size(self) -> float:
        return self._brush_size

    @brush_size.setter
    def brush_size(self, value: float) -> None:
        self.set_brush_size(value)

    @property
    def auto_shape(self) -> bool:
        return self._auto_shape

    @auto_shape.setter
    def auto_shape(self, value: bool) -> None:
        self.set_auto_shape(value)

    # ------------------------------------------------------------ configuration
    def set_tool(self, tool: str) -> None:
        self.finish_active()
        self._tool = tool

    def set_color(self, color: Color) -> None:
        self.finish_active()
        self._color = color

    def set_brush_size(self, size: float) -> None:
        self.finish_active()
        self._brush_size = max(1.0, float(size))

    def set_auto_shape(self, enabled: bool) -> None:
        self.finish_active()
        self._auto_shape = bool(enabled)

    def toggle_auto_shape(self) -> bool:
        self.set_auto_shape(not self._auto_shape)
        return self._auto_shape

    # --------------------------------------------------------------- rendering
    def _touch(self) -> None:
        self._revision += 1

    @staticmethod
    def _line_mask(
        points: list[Point],
        thickness: float,
        width: int,
        height: int,
        *,
        closed: bool = False,
    ) -> tuple[NDArray[np.uint8], int, int] | None:
        """Rasterise a polyline into a small mask cropped to its bounding box."""

        if not points:
            return None

        radius = max(1, round(thickness / 2))
        pad = thickness / 2 + 2.0
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        x0 = max(0, floor(min(xs) - pad))
        y0 = max(0, floor(min(ys) - pad))
        x1 = min(width, floor(max(xs) + pad) + 1)
        y1 = min(height, floor(max(ys) + pad) + 1)
        if x1 <= x0 or y1 <= y0:
            return None

        mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        local = [
            (round(point[0] - x0), round(point[1] - y0))
            for point in points
        ]

        if len(local) > 1:
            cv2.polylines(
                mask,
                [np.asarray(local, dtype=np.int32).reshape(-1, 1, 2)],
                closed,
                255,
                max(1, round(thickness)),
                cv2.LINE_AA,
            )
        for point in local:
            cv2.circle(mask, point, radius, 255, -1, cv2.LINE_AA)
        return mask, x0, y0

    def _apply_mask(
        self,
        mask: NDArray[np.uint8],
        x: int,
        y: int,
        color: Color,
        *,
        erase: bool,
    ) -> None:
        h, w = mask.shape
        region = self._ink[y : y + h, x : x + w]
        coverage = mask.astype(np.float32) * (1.0 / 255.0)

        if erase:
            alpha = region[..., 3].astype(np.float32)
            region[..., 3] = np.clip(
                alpha * (1.0 - coverage), 0.0, 255.0
            ).astype(np.uint8)
            return

        old_alpha = region[..., 3].astype(np.float32) / 255.0
        new_alpha = coverage + old_alpha * (1.0 - coverage)
        old_rgb = region[..., :3].astype(np.float32)
        brush_rgb = np.asarray(color, dtype=np.float32)
        numerator = (
            brush_rgb[None, None, :] * coverage[..., None]
            + old_rgb * (old_alpha * (1.0 - coverage))[..., None]
        )
        safe_alpha = np.where(new_alpha > 1e-6, new_alpha, 1.0)
        region[..., :3] = np.clip(
            numerator / safe_alpha[..., None], 0.0, 255.0
        ).astype(np.uint8)
        region[..., 3] = np.clip(new_alpha * 255.0, 0.0, 255.0).astype(np.uint8)

    def _paint(
        self,
        points: list[Point],
        thickness: float,
        color: Color,
        *,
        erase: bool,
        closed: bool = False,
    ) -> None:
        raster = self._line_mask(
            points, thickness, self.width, self.height, closed=closed
        )
        if raster is None:
            return
        mask, x, y = raster
        if mask.any():
            self._apply_mask(mask, x, y, color, erase=erase)

    def _width_for_speed(self, speed: float) -> float:
        base = self._brush_size
        if not DYNAMIC_BRUSH:
            return base
        influence = min(max(speed, 0.0) / SPEED_WIDTH_REFERENCE, 1.0)
        return base * (1.0 + SPEED_WIDTH_GAIN * influence)

    def _draw_stroke_command(self, command: StrokeCommand) -> None:
        if not command.points:
            return
        widths = command.widths or [BRUSH_THICKNESS] * len(command.points)
        self._paint(
            [command.points[0]],
            widths[0],
            command.color,
            erase=command.is_eraser,
        )
        for index in range(1, len(command.points)):
            width = widths[min(index, len(widths) - 1)]
            self._paint(
                [command.points[index - 1], command.points[index]],
                width,
                command.color,
                erase=command.is_eraser,
            )

    def _draw_shape_command(self, command: ShapeCommand) -> None:
        self._paint(
            shape_points(command.kind, command.start, command.end),
            command.width,
            command.color,
            erase=False,
            closed=command.kind != "line",
        )

    def _rebuild(self) -> None:
        self._ink.fill(0)
        for command in self._commands[: self._cursor]:
            if isinstance(command, ClearCommand):
                self._ink.fill(0)
            elif isinstance(command, StrokeCommand):
                self._draw_stroke_command(command)
            elif isinstance(command, ShapeCommand):
                self._draw_shape_command(command)

    def overlay(self, frame: NDArray[np.uint8]) -> None:
        """Blend the coloured ink onto a BGR camera frame."""

        x, y, width, height = cv2.boundingRect(self._ink[..., 3])
        if width == 0 or height == 0:
            return
        region = self._ink[y : y + height, x : x + width]
        alpha = region[..., 3].astype(np.float32) / 255.0
        ink_bgr = region[..., :3][..., ::-1].astype(np.float32)
        frame_region = frame[y : y + height, x : x + width]
        frame_region[:] = np.clip(
            frame_region.astype(np.float32) * (1.0 - alpha[..., None])
            + ink_bgr * alpha[..., None],
            0.0,
            255.0,
        ).astype(np.uint8)

    # ---------------------------------------------------------------- history
    def _truncate_redo(self) -> None:
        del self._commands[self._cursor :]

    def _append_command(self, command: Command) -> None:
        self._truncate_redo()
        self._commands.append(command)
        self._cursor += 1

    def _begin_stroke(self) -> StrokeCommand:
        self._truncate_redo()
        command = StrokeCommand(self._tool, self._color)
        self._commands.append(command)
        self._cursor += 1
        self._active_stroke = command
        return command

    def _maybe_snap(
        self, command: StrokeCommand, width: int, height: int
    ) -> None:
        if not self._auto_shape or command.is_eraser:
            return
        candidate = recognize_shape(command.points, width, height)
        if candidate is None:
            return
        if self._cursor == 0 or self._commands[self._cursor - 1] is not command:
            return
        average_width = (
            sum(command.widths) / len(command.widths)
            if command.widths
            else self._brush_size
        )
        self._commands[self._cursor - 1] = ShapeCommand(
            candidate.kind,
            candidate.start,
            candidate.end,
            command.color,
            average_width,
        )
        self._rebuild()
        self._touch()

    def _update_stroke(self, midpoint: Point) -> None:
        if self._active_stroke is None:
            command = self._begin_stroke()
            width = self._width_for_speed(0.0)
            command.points.append(midpoint)
            command.widths.append(width)
            self._last_raw = midpoint
            self._paint([midpoint], width, command.color, erase=command.is_eraser)
            self._touch()
            return

        command = self._active_stroke
        previous = command.points[-1]
        smoothed = (
            previous[0] + BRUSH_SMOOTHING * (midpoint[0] - previous[0]),
            previous[1] + BRUSH_SMOOTHING * (midpoint[1] - previous[1]),
        )

        # The dead zone applies to where the brush would move, not to the raw
        # hand. That keeps tremor out while letting the brush settle when the
        # hand stops a few pixels ahead of the smoothed line.
        step = hypot(smoothed[0] - previous[0], smoothed[1] - previous[1])
        if step < MIN_BRUSH_SPEED:
            return

        speed = 0.0
        if self._last_raw is not None:
            speed = hypot(
                midpoint[0] - self._last_raw[0],
                midpoint[1] - self._last_raw[1],
            )
        self._last_raw = midpoint
        width = self._width_for_speed(speed)
        command.points.append(smoothed)
        command.widths.append(width)
        self._paint(
            [previous, smoothed], width, command.color, erase=command.is_eraser
        )
        self._touch()

    def _cancel_shape_preview(self) -> None:
        if self._active_shape is None:
            return
        if self._shape_base is not None:
            self._ink[:] = self._shape_base
        self._active_shape = None
        self._shape_base = None
        self._touch()

    def _update_shape(self, point: Point) -> None:
        if self._active_shape is None:
            self._shape_base = self._ink.copy()
            self._active_shape = ShapeCommand(
                self._tool,
                point,
                point,
                self._color,
                self._brush_size,
            )
        else:
            self._active_shape.end = point
        if self._shape_base is not None:
            self._ink[:] = self._shape_base
        self._draw_shape_command(self._active_shape)
        self._touch()

    def update(self, midpoint: Point | None) -> None:
        """Feed the brush position; None means the pinch was released."""

        if midpoint is None:
            self.finish_active()
            return
        if self._tool in SHAPE_TOOLS:
            self._update_shape(midpoint)
        else:
            self._update_stroke(midpoint)

    def finish_active(self) -> None:
        """Commit whichever action is currently being drawn."""

        if self._active_stroke is not None:
            command = self._active_stroke
            last_raw = self._last_raw
            self._active_stroke = None
            self._last_raw = None

            # End exactly where the hand was, not where the smoother trailed it.
            if command.points and last_raw is not None:
                previous = command.points[-1]
                if hypot(
                    last_raw[0] - previous[0], last_raw[1] - previous[1]
                ) > 0.5:
                    width = (
                        command.widths[-1]
                        if command.widths
                        else self._brush_size
                    )
                    self._paint(
                        [previous, last_raw],
                        width,
                        command.color,
                        erase=command.is_eraser,
                    )
                    command.points.append(last_raw)
                    command.widths.append(width)
                    self._touch()

            self._maybe_snap(command, self.width, self.height)

        if self._active_shape is not None:
            command = self._active_shape
            base = self._shape_base
            self._active_shape = None
            self._shape_base = None
            if hypot(
                command.end[0] - command.start[0],
                command.end[1] - command.start[1],
            ) < MIN_SHAPE_SIZE:
                if base is not None:
                    self._ink[:] = base
            else:
                self._append_command(command)
            self._touch()

    def undo(self) -> bool:
        if self._active_shape is not None:
            self._cancel_shape_preview()
            return True
        self.finish_active()
        if self._cursor == 0:
            return False
        self._cursor -= 1
        self._rebuild()
        self._touch()
        return True

    def redo(self) -> bool:
        if self._active_shape is not None:
            self._cancel_shape_preview()
        self.finish_active()
        if self._cursor >= len(self._commands):
            return False
        self._cursor += 1
        self._rebuild()
        self._touch()
        return True

    def clear(self) -> bool:
        self.finish_active()
        if not self.has_ink:
            return False
        self._append_command(ClearCommand())
        self._ink.fill(0)
        self._touch()
        return True

    def restore(
        self, commands: list[Command], cursor: int | None = None
    ) -> None:
        """Replace the history, used when resuming a saved session."""

        if cursor is None:
            cursor = len(commands)
        self._commands = list(commands)
        self._cursor = max(0, min(cursor, len(self._commands)))
        self._active_stroke = None
        self._last_raw = None
        self._active_shape = None
        self._shape_base = None
        self._rebuild()
        self._touch()

    # ----------------------------------------------------------------- export
    def export_svg(self, path) -> Path:
        from .svg_export import save_svg

        self.finish_active()
        return save_svg(self.commands, self.width, self.height, path)
