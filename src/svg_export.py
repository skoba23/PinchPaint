"""Vector export. Strokes become SVG paths; erasers become SVG masks."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .commands import ClearCommand, Color, Command, ShapeCommand, StrokeCommand


def _hex(color: Color) -> str:
    return "#{:02x}{:02x}{:02x}".format(*color)


def _number(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _stroke_markup(command: StrokeCommand, paint: str) -> list[str]:
    if not command.points:
        return []

    widths = command.widths or []
    if not widths:
        widths = [4.0] * len(command.points)

    def width_at(index: int) -> float:
        return widths[min(index, len(widths) - 1)]

    parts: list[str] = []
    first = command.points[0]
    parts.append(
        f'<circle cx="{_number(first[0])}" cy="{_number(first[1])}" '
        f'r="{_number(width_at(0) / 2)}" fill="{paint}"/>'
    )
    for index in range(1, len(command.points)):
        start = command.points[index - 1]
        end = command.points[index]
        parts.append(
            f'<path d="M {_number(start[0])} {_number(start[1])} '
            f'L {_number(end[0])} {_number(end[1])}" fill="none" '
            f'stroke="{paint}" stroke-width="{_number(width_at(index))}" '
            'stroke-linecap="round" stroke-linejoin="round"/>'
        )
    return parts


def _shape_markup(command: ShapeCommand) -> list[str]:
    paint = _hex(command.color)
    width = _number(command.width)
    x0, x1 = sorted((command.start[0], command.end[0]))
    y0, y1 = sorted((command.start[1], command.end[1]))
    common = (
        f'fill="none" stroke="{paint}" stroke-width="{width}" '
        'stroke-linecap="round" stroke-linejoin="round"'
    )

    if command.kind == "line":
        return [
            (
                f'<line x1="{_number(command.start[0])}" '
                f'y1="{_number(command.start[1])}" '
                f'x2="{_number(command.end[0])}" '
                f'y2="{_number(command.end[1])}" {common}/>'
            )
        ]
    if command.kind == "rect":
        return [
            (
                f'<rect x="{_number(x0)}" y="{_number(y0)}" '
                f'width="{_number(x1 - x0)}" height="{_number(y1 - y0)}" '
                f'{common}/>'
            )
        ]
    if command.kind == "ellipse":
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        return [
            (
                f'<ellipse cx="{_number(cx)}" cy="{_number(cy)}" '
                f'rx="{_number((x1 - x0) / 2)}" '
                f'ry="{_number((y1 - y0) / 2)}" {common}/>'
            )
        ]
    if command.kind == "triangle":
        cx = (x0 + x1) / 2
        points = (
            f"{_number(cx)},{_number(y0)} "
            f"{_number(x1)},{_number(y1)} "
            f"{_number(x0)},{_number(y1)}"
        )
        return [f'<polygon points="{points}" {common}/>']

    raise ValueError(f"Unknown shape kind: {command.kind!r}")


def build_svg(commands: Sequence[Command], width: int, height: int) -> str:
    """Build an SVG string with transparent background."""

    content = ""
    definitions: list[str] = []
    mask_counter = 0

    for command in commands:
        if isinstance(command, ClearCommand):
            content = ""
            definitions = []
            mask_counter = 0
            continue

        if isinstance(command, StrokeCommand) and command.is_eraser:
            if not content:
                continue
            mask_counter += 1
            mask_id = f"erase-{mask_counter}"
            erase_markup = "".join(_stroke_markup(command, "#000000"))
            definitions.append(
                f'<mask id="{mask_id}" maskUnits="userSpaceOnUse" '
                f'x="0" y="0" width="{width}" height="{height}">'
                f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>'
                f"{erase_markup}</mask>"
            )
            content = f'<g mask="url(#{mask_id})">{content}</g>'
            continue

        if isinstance(command, StrokeCommand):
            content += "".join(_stroke_markup(command, _hex(command.color)))
        elif isinstance(command, ShapeCommand):
            content += "".join(_shape_markup(command))

    defs = f"<defs>{''.join(definitions)}</defs>" if definitions else ""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">\n'
        f"{defs}\n{content}\n</svg>\n"
    )


def save_svg(
    commands: Sequence[Command], width: int, height: int, path: Path | str
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(build_svg(commands, width, height), encoding="utf-8")
    return target
