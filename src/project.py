"""Save and restore drawing sessions as plain JSON."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .commands import ClearCommand, Color, Command, ShapeCommand, StrokeCommand
from .config import (
    AUTOSAVE_PNG,
    SESSION_FILENAME,
    SHAPE_TOOLS,
    TOOL_BRUSH,
    TOOL_ERASER,
)
from .drawing_engine import DrawingEngine

SESSION_VERSION = 1


class SessionError(ValueError):
    """The session file cannot be read or was written by another format."""


def _color(value: Any) -> Color:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 3
        or not all(isinstance(channel, (int, float)) for channel in value)
    ):
        raise SessionError("Invalid colour in session file.")
    return (
        int(max(0, min(255, round(value[0])))),
        int(max(0, min(255, round(value[1])))),
        int(max(0, min(255, round(value[2])))),
    )


def _point(value: Any, scale_x: float, scale_y: float) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise SessionError("Invalid point in session file.")
    x, y = value
    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        raise SessionError("Invalid point in session file.")
    return float(x) * scale_x, float(y) * scale_y


def _encode_command(command: Command) -> dict[str, Any]:
    if isinstance(command, ClearCommand):
        return {"type": "clear"}
    if isinstance(command, StrokeCommand):
        return {
            "type": "stroke",
            "tool": command.tool,
            "color": list(command.color),
            "points": [[point[0], point[1]] for point in command.points],
            "widths": list(command.widths),
        }
    return {
        "type": "shape",
        "kind": command.kind,
        "start": list(command.start),
        "end": list(command.end),
        "color": list(command.color),
        "width": command.width,
    }


def _decode_command(
    item: Any, scale_x: float, scale_y: float, width_scale: float
) -> Command:
    if not isinstance(item, dict):
        raise SessionError("Invalid command in session file.")
    kind = item.get("type")
    if kind == "clear":
        return ClearCommand()

    if kind == "stroke":
        tool = item.get("tool")
        if tool not in (TOOL_BRUSH, TOOL_ERASER):
            raise SessionError(f"Unknown drawing tool: {tool!r}")
        raw_points = item.get("points")
        if not isinstance(raw_points, list):
            raise SessionError("A stroke has no point list.")
        points = [_point(point, scale_x, scale_y) for point in raw_points]
        raw_widths = item.get("widths", [])
        if not isinstance(raw_widths, list):
            raw_widths = []
        widths = [
            float(value) * width_scale
            for value in raw_widths
            if isinstance(value, (int, float))
        ]
        if len(widths) < len(points):
            widths.extend([widths[-1] if widths else 4.0] * (len(points) - len(widths)))
        return StrokeCommand(
            tool, _color(item.get("color")), points, widths[: len(points)]
        )

    if kind == "shape":
        shape_kind = item.get("kind")
        if shape_kind not in (*SHAPE_TOOLS, "triangle"):
            raise SessionError(f"Unknown shape: {shape_kind!r}")
        return ShapeCommand(
            shape_kind,
            _point(item.get("start"), scale_x, scale_y),
            _point(item.get("end"), scale_x, scale_y),
            _color(item.get("color")),
            float(item.get("width", 4.0)) * width_scale,
        )

    raise SessionError(f"Unknown command type: {kind!r}")


def save_session(engine: DrawingEngine, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    engine.finish_active()
    data = {
        "app": "PinchPaint",
        "version": SESSION_VERSION,
        "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "width": engine.width,
        "height": engine.height,
        "cursor": engine.cursor,
        "commands": [_encode_command(command) for command in engine.history],
    }
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temporary.replace(target)
    return target


def load_session(engine: DrawingEngine, path: str | Path) -> Path:
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SessionError(str(error)) from error

    if not isinstance(data, dict) or data.get("version") != SESSION_VERSION:
        raise SessionError("Unsupported session format.")
    try:
        saved_width = int(data["width"])
        saved_height = int(data["height"])
        raw_commands = data["commands"]
        cursor = int(data.get("cursor", len(raw_commands)))
    except (KeyError, TypeError, ValueError) as error:
        raise SessionError(str(error)) from error
    if saved_width <= 0 or saved_height <= 0 or not isinstance(raw_commands, list):
        raise SessionError("Invalid session dimensions or command list.")

    scale_x = engine.width / saved_width
    scale_y = engine.height / saved_height
    width_scale = (scale_x + scale_y) / 2
    commands = [
        _decode_command(command, scale_x, scale_y, width_scale)
        for command in raw_commands
    ]
    engine.restore(commands, cursor)
    return source


def session_path(directory: str | Path) -> Path:
    return Path(directory) / SESSION_FILENAME


def autosave(engine: DrawingEngine, directory: str | Path) -> tuple[Path, Path]:
    """Write the restore-able session plus a preview PNG."""

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    from .canvas_renderer import save_rgba_png

    save_session(engine, target / SESSION_FILENAME)
    png = save_rgba_png(engine.ink_rgba, target / AUTOSAVE_PNG)
    return target / SESSION_FILENAME, png
