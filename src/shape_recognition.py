"""Turn a closed freehand loop into a clean circle, rectangle or triangle."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, pi

import cv2
import numpy as np

from .commands import Point


@dataclass(frozen=True)
class ShapeCandidate:
    kind: str
    start: Point
    end: Point


def recognize_shape(
    points: list[Point], width: int, height: int
) -> ShapeCandidate | None:
    """Recognise closed rectangles, ellipses and triangles; otherwise None.

    The check is deliberately conservative: an open stroke or an ambiguous
    scribble must stay as the user drew it.
    """

    if len(points) < 12:
        return None

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    box_x, box_y = min(xs), min(ys)
    box_w = max(xs) - box_x
    box_h = max(ys) - box_y
    if min(box_w, box_h) < 16:
        return None

    closing_gap = hypot(points[-1][0] - points[0][0], points[-1][1] - points[0][1])
    if closing_gap > max(10.0, 0.28 * max(box_w, box_h)):
        return None

    mask = np.zeros((height, width), dtype=np.uint8)
    polyline = np.rint(np.asarray(points, dtype=np.float32)).astype(np.int32)
    cv2.polylines(mask, [polyline.reshape(-1, 1, 2)], True, 255, 4, cv2.LINE_AA)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if area < 150:
        return None

    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return None

    x, y, w, h = cv2.boundingRect(contour)
    if min(w, h) < 16:
        return None
    fill = area / float(w * h)
    circularity = 4.0 * pi * area / (perimeter * perimeter)
    approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
    vertices = len(approx)

    kind: str | None = None
    if circularity > 0.80 and 0.60 < fill < 0.88 and vertices >= 5:
        kind = "ellipse"
    elif fill > 0.86 and circularity > 0.65:
        kind = "rect"
    elif vertices == 3 and 0.30 < fill < 0.75:
        kind = "triangle"

    if kind is None:
        return None
    return ShapeCandidate(kind, (float(x), float(y)), (float(x + w), float(y + h)))
