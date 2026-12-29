"""Clean-shape recognition tests using synthetic closed strokes."""

from math import cos, pi, sin

import pytest

from src.shape_recognition import recognize_shape

WIDTH, HEIGHT = 400, 400


def along_polygon(corners, samples_per_side=8):
    points = []
    for index, start in enumerate(corners):
        end = corners[(index + 1) % len(corners)]
        for step in range(samples_per_side):
            t = step / samples_per_side
            points.append(
                (start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t)
            )
    points.append(points[0])
    return points


def test_rectangle_is_recognised():
    points = along_polygon([(80, 70), (320, 70), (320, 300), (80, 300)])
    result = recognize_shape(points, WIDTH, HEIGHT)
    assert result is not None
    assert result.kind == "rect"
    assert result.start == pytest.approx((80, 70), abs=12)
    assert result.end == pytest.approx((320, 300), abs=12)


def test_triangle_is_recognised():
    points = along_polygon([(200, 50), (330, 330), (70, 330)])
    result = recognize_shape(points, WIDTH, HEIGHT)
    assert result is not None
    assert result.kind == "triangle"


def test_circle_is_recognised_as_an_ellipse():
    points = [
        (200 + 110 * cos(2 * pi * index / 64), 200 + 110 * sin(2 * pi * index / 64))
        for index in range(64)
    ]
    result = recognize_shape(points, WIDTH, HEIGHT)
    assert result is not None
    assert result.kind == "ellipse"


def test_ellipse_is_recognised():
    points = [
        (200 + 130 * cos(2 * pi * index / 64), 200 + 80 * sin(2 * pi * index / 64))
        for index in range(64)
    ]
    result = recognize_shape(points, WIDTH, HEIGHT)
    assert result is not None
    assert result.kind == "ellipse"


def test_open_line_is_not_snapped():
    assert recognize_shape([(20, 20), (100, 80), (200, 200)], WIDTH, HEIGHT) is None


def test_letter_like_scribble_is_not_snapped():
    points = [(20, 20), (30, 200), (150, 200), (160, 40), (250, 250), (300, 80)]
    assert recognize_shape(points, WIDTH, HEIGHT) is None


def test_too_few_points_are_not_snapped():
    points = [(80, 70), (320, 70), (320, 300), (80, 300), (80, 70)]
    assert recognize_shape(points, WIDTH, HEIGHT) is None


def test_tiny_shape_is_not_snapped():
    points = [(50, 50), (55, 50), (55, 55), (50, 55), (50, 50)] * 3
    assert recognize_shape(points, WIDTH, HEIGHT) is None
