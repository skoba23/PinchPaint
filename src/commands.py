"""Small immutable-ish records that make undo, redo and vector export simple."""

from dataclasses import dataclass, field

Point = tuple[float, float]
Color = tuple[int, int, int]


@dataclass(slots=True)
class StrokeCommand:
    """A freehand stroke, painted either with the brush or the eraser."""

    tool: str
    color: Color
    points: list[Point] = field(default_factory=list)
    widths: list[float] = field(default_factory=list)

    @property
    def is_eraser(self) -> bool:
        return self.tool == "eraser"


@dataclass(slots=True)
class ShapeCommand:
    """A line, rectangle, ellipse or recognised triangle."""

    kind: str
    start: Point
    end: Point
    color: Color
    width: float


@dataclass(slots=True)
class ClearCommand:
    """A full-canvas clear that can itself be undone."""


Command = StrokeCommand | ShapeCommand | ClearCommand
