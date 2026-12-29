from collections.abc import Callable
from time import perf_counter

WARMUP_FRAMES = 10
FPS_SMOOTHING = 0.1


class FrameTimer:
    """Measures frames per second and how long each stage of a frame takes."""

    def __init__(self, clock: Callable[[], float] = perf_counter) -> None:
        self._clock = clock
        self._last_mark = clock()
        self._frame_start = self._last_mark
        self._average_frame: float | None = None
        self._totals: dict[str, float] = {}
        self._frames = 0

    @property
    def fps(self) -> float:
        return 1 / self._average_frame if self._average_frame else 0.0

    def mark(self, stage: str) -> None:
        """Record the time since the previous mark as time spent in `stage`."""

        now = self._clock()
        # The first frames are slow while the camera and model start up.
        if self._frames >= WARMUP_FRAMES:
            self._totals[stage] = self._totals.get(stage, 0.0) + now - self._last_mark
        self._last_mark = now

    def end_frame(self) -> None:
        now = self._clock()
        elapsed = now - self._frame_start
        self._frame_start = now
        self._frames += 1
        if self._average_frame is None:
            self._average_frame = elapsed
        else:
            self._average_frame += FPS_SMOOTHING * (elapsed - self._average_frame)

    def summary(self) -> str:
        measured = self._frames - WARMUP_FRAMES
        if measured <= 0:
            return "Not enough frames to measure speed."

        times = {stage: 1000 * t / measured for stage, t in self._totals.items()}
        total = sum(times.values())
        lines = [f"Average over {measured} frames: {1000 / total:.1f} FPS"]
        lines += [f"  {stage:<12}{ms:6.1f} ms" for stage, ms in times.items()]
        lines.append(f"  {'total':<12}{total:6.1f} ms")
        return "\n".join(lines)