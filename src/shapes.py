"""Geometry helpers for the line, rectangle, ellipse and triangle tools."""

from __future__ import annotations

from math import cos, pi, sin

from .commands import Point

ELLIPSE_SAMPLES = 64


def shape_points(kind: str, start: Point, end: Point) -> list[Point]:
    """Return the outline of a shape fitting the start/end bounding box."""

    x0, x1 = sorted((start[0], end[0]))
    y0, y1 = sorted((start[1], end[1]))

    if kind == "line":
        return [start, end]
    if kind == "rect":
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    if kind == "triangle":
        cx = (x0 + x1) / 2
        return [(cx, y0), (x1, y1), (x0, y1)]
    if kind == "ellipse":
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        rx, ry = (x1 - x0) / 2, (y1 - y0) / 2
        return [
            (
                cx + rx * cos(2 * pi * i / ELLIPSE_SAMPLES),
                cy + ry * sin(2 * pi * i / ELLIPSE_SAMPLES),
            )
            for i in range(ELLIPSE_SAMPLES)
        ]

    raise ValueError(f"Unknown shape kind: {kind!r}")
