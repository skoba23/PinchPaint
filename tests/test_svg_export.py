"""Vector export tests: strokes, shapes, eraser masks and clear history."""

from xml.etree import ElementTree

from src.commands import ClearCommand, ShapeCommand, StrokeCommand
from src.svg_export import build_svg, save_svg


def test_svg_is_well_formed_and_uses_the_canvas_size():
    commands = [
        StrokeCommand(
            "brush", (255, 0, 0), [(10.0, 20.0), (50.0, 60.0)], [4.0, 6.0]
        )
    ]
    svg = build_svg(commands, 320, 200)
    root = ElementTree.fromstring(svg)
    assert root.tag.endswith("svg")
    assert root.attrib["width"] == "320"
    assert root.attrib["height"] == "200"
    assert "#ff0000" in svg


def test_shapes_become_native_svg_primitives():
    commands = [
        ShapeCommand("line", (10, 10), (20, 20), (0, 0, 0), 4),
        ShapeCommand("rect", (10, 10), (50, 50), (255, 0, 0), 4),
        ShapeCommand("ellipse", (10, 10), (50, 50), (0, 255, 0), 4),
        ShapeCommand("triangle", (10, 10), (50, 50), (0, 0, 255), 4),
    ]
    svg = build_svg(commands, 100, 100)
    assert "<line" in svg
    assert "<rect" in svg
    assert "<ellipse" in svg
    assert "<polygon" in svg


def test_eraser_becomes_a_mask_over_earlier_content():
    commands = [
        StrokeCommand(
            "brush", (255, 255, 255), [(20.0, 20.0), (80.0, 20.0)], [8.0, 8.0]
        ),
        StrokeCommand(
            "eraser", (0, 0, 0), [(30.0, 20.0), (60.0, 20.0)], [8.0, 8.0]
        ),
    ]
    svg = build_svg(commands, 100, 100)
    assert '<mask id="erase-1"' in svg
    assert '<g mask="url(#erase-1)">' in svg


def test_clear_discards_earlier_content_but_not_later_content():
    commands = [
        StrokeCommand("brush", (255, 0, 0), [(20.0, 20.0)], [4.0]),
        ClearCommand(),
        StrokeCommand("brush", (0, 0, 255), [(40.0, 40.0)], [4.0]),
    ]
    svg = build_svg(commands, 100, 100)
    assert "#ff0000" not in svg
    assert "#0000ff" in svg


def test_save_svg_creates_the_parent_directory(tmp_path):
    path = tmp_path / "nested" / "drawing.svg"
    saved = save_svg(
        [StrokeCommand("brush", (255, 255, 255), [(0.0, 0.0)], [4.0])],
        50,
        50,
        path,
    )
    assert saved == path
    assert path.is_file()
