"""PinchPaint: paint in the air with a pinch gesture."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from time import monotonic, monotonic_ns

import cv2

from src.canvas_renderer import ViewState, compose_views, save_artwork
from src.config import (
    AUTOSAVE_DIRNAME,
    AUTOSAVE_INTERVAL,
    BRUSH_SIZE_INDEX,
    BRUSH_SIZES,
    CAMERA_HEIGHT,
    CAMERA_INDEX,
    CAMERA_WIDTH,
    COLOR_INDEX,
    INDEX_TIP,
    OUTPUT_DIRNAME,
    PALETTE,
    THUMB_TIP,
    TOOL_BRUSH,
    TOOL_ELLIPSE,
    TOOL_ERASER,
    TOOL_LABELS,
    TOOL_LINE,
    TOOL_RECT,
    WINDOW_NAME,
)
from src.drawing_engine import DrawingEngine
from src.frame_timer import FrameTimer
from src.gesture_detector import PinchDetector
from src.hand_tracker import create_landmarker, detect_landmarks
from src.project import (
    SessionError,
    autosave,
    load_session,
    session_path,
)
from src.recorder import Recording, save_recording

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"
OUTPUT_DIR = BASE_DIR / OUTPUT_DIRNAME
AUTOSAVE_DIR = OUTPUT_DIR / AUTOSAVE_DIRNAME

INFO_COLOR = (232, 232, 238)
SUCCESS_COLOR = (150, 240, 170)
WARNING_COLOR = (120, 220, 255)
ERROR_COLOR = (120, 120, 250)

TOOL_KEYS = {
    "b": TOOL_BRUSH,
    "e": TOOL_ERASER,
    "l": TOOL_LINE,
    "r": TOOL_RECT,
    "o": TOOL_ELLIPSE,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--camera", type=int, default=CAMERA_INDEX,
        help="Camera index passed to OpenCV (default: %(default)s).",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Restore the last autosaved session before drawing.",
    )
    parser.add_argument(
        "--no-autosave", action="store_true",
        help="Do not write the periodic autosave session.",
    )
    parser.add_argument(
        "--fullscreen", action="store_true",
        help="Start in fullscreen presentation mode (toggle with F).",
    )
    return parser.parse_args(argv)


def window_is_open() -> bool:
    try:
        return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def draw_landmarks(
    frame,
    landmarks: list[tuple[float, float]],
    width: int,
    height: int,
) -> None:
    for index, (x, y) in enumerate(landmarks):
        pixel_x = min(width - 1, max(0, int(x * width)))
        pixel_y = min(height - 1, max(0, int(y * height)))
        is_fingertip = index in (THUMB_TIP, INDEX_TIP)
        color = (0, 220, 255) if is_fingertip else (0, 220, 0)
        cv2.circle(
            frame, (pixel_x, pixel_y),
            6 if is_fingertip else 3, color, -1, cv2.LINE_AA,
        )


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not MODEL_PATH.is_file():
        print(f"Model file missing: {MODEL_PATH}")
        return 1

    camera = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    timer: FrameTimer | None = None
    drawing: DrawingEngine | None = None
    recording: Recording | None = None
    autosave_error_notified = False

    try:
        if not camera.isOpened():
            print(f"Could not open camera {args.camera}.")
            return 1

        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        camera.set(cv2.CAP_PROP_FPS, 30)

        last_timestamp_ms = -1
        pinch_detector = PinchDetector()
        show_landmarks = True
        show_help = False
        fullscreen = args.fullscreen
        wait_for_release = False
        color_index = COLOR_INDEX
        brush_index = BRUSH_SIZE_INDEX

        message = ""
        message_until = 0.0
        message_color = INFO_COLOR

        last_autosave_time = monotonic()
        last_autosave_revision = 0

        def notify(
            text: str,
            color: tuple[int, int, int] = INFO_COLOR,
            seconds: float = 2.5,
        ) -> None:
            nonlocal message, message_until, message_color
            message = text
            message_until = monotonic() + seconds
            message_color = color

        def stop_recording() -> None:
            nonlocal recording
            current = recording
            recording = None
            if current is None or not current.frames:
                return
            try:
                result = save_recording(current, OUTPUT_DIR)
            except (OSError, ValueError, RuntimeError) as error:
                print(f"Could not save recording: {error}")
                notify("Could not save recording", ERROR_COLOR, 3.0)
                return
            print(f"Saved recording to {result.gif}")
            if result.video is not None:
                print(f"Saved video to {result.video}")
            notify(f"Saved recording ({result.frames} frames)", SUCCESS_COLOR, 3.0)

        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL,
        )
        if fullscreen:
            cv2.setWindowProperty(
                WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
            )

        with create_landmarker(MODEL_PATH) as landmarker:
            timer = FrameTimer()
            while True:
                ok, frame = camera.read()
                if not ok or frame is None:
                    print("The camera opened but did not return a frame.")
                    return 1
                timer.mark("camera")

                timestamp_ms = max(
                    monotonic_ns() // 1_000_000, last_timestamp_ms + 1
                )
                last_timestamp_ms = timestamp_ms

                mirrored = cv2.flip(frame, 1)
                landmarks = detect_landmarks(
                    landmarker, mirrored, timestamp_ms
                )
                timer.mark("hand model")

                height, width = mirrored.shape[:2]
                if drawing is None:
                    drawing = DrawingEngine(
                        width,
                        height,
                        color=PALETTE[color_index],
                        brush_size=BRUSH_SIZES[brush_index],
                    )
                    last_autosave_time = monotonic()
                    saved_path = session_path(AUTOSAVE_DIR)
                    if args.resume:
                        if saved_path.is_file():
                            try:
                                load_session(drawing, saved_path)
                            except SessionError as error:
                                print(f"Could not resume the session: {error}")
                                notify("Could not resume the session", ERROR_COLOR, 3.5)
                            else:
                                print(f"Resumed session from {saved_path}")
                                notify("Resumed previous session", SUCCESS_COLOR, 3.5)
                        else:
                            print(f"No saved session found at {saved_path}")
                            notify("No saved session found", WARNING_COLOR, 3.0)
                    elif saved_path.is_file():
                        print(
                            "A previous session exists. Start with "
                            "`./run.sh --resume` (or `python main.py --resume`) "
                            "to restore it."
                        )
                    last_autosave_revision = drawing.revision

                now = monotonic()
                if message and now > message_until:
                    message = ""

                pinch = pinch_detector.update(landmarks, width, height, now)

                if not pinch.drawing:
                    wait_for_release = False

                drawing_enabled = (
                    pinch.drawing and not wait_for_release and not show_help
                )
                if not drawing_enabled:
                    drawing.update(None)
                elif pinch.midpoint is not None:
                    drawing.update(pinch.midpoint)
                # If the hand disappears for a frame, midpoint is None and the
                # stroke stays open for a moment (see MAX_LOST_FRAMES).

                drawing.overlay(mirrored)

                if show_landmarks:
                    draw_landmarks(mirrored, landmarks, width, height)

                timer.mark("drawing")

                state = ViewState(
                    drawing=drawing_enabled,
                    fps=timer.fps,
                    tool=drawing.tool,
                    color=drawing.color,
                    brush_size=drawing.brush_size,
                    color_index=color_index,
                    brush_index=brush_index,
                    ratio=pinch.ratio,
                    auto_shape=drawing.auto_shape,
                    recording_seconds=(
                        recording.duration(now) if recording is not None else None
                    ),
                    cursor=pinch.midpoint,
                    show_help=show_help,
                    message=message,
                    message_color=message_color,
                    undo_depth=drawing.cursor,
                    redo_depth=len(drawing.history) - drawing.cursor,
                    ink_revision=drawing.revision,
                )
                display = compose_views(mirrored, drawing.ink_rgba, state)
                timer.mark("two panels")

                if recording is not None:
                    recording.record(display, now)
                    if recording.is_full:
                        stop_recording()

                cv2.imshow(WINDOW_NAME, display)
                raw_key = cv2.waitKey(1)
                key = chr(raw_key & 0xFF).lower() if raw_key != -1 else ""
                timer.mark("window")
                timer.end_frame()

                if key in ("q", "\x1b") or not window_is_open():
                    return 0

                if key == "d":
                    show_landmarks = not show_landmarks
                elif key == "h":
                    show_help = not show_help
                    wait_for_release = pinch.drawing
                elif key == "a":
                    enabled = drawing.toggle_auto_shape()
                    notify(
                        f"Auto-shape snap {'ON' if enabled else 'OFF'}",
                        WARNING_COLOR if enabled else INFO_COLOR,
                    )
                    wait_for_release = pinch.drawing
                elif key in TOOL_KEYS:
                    tool = TOOL_KEYS[key]
                    drawing.tool = tool
                    notify(f"{TOOL_LABELS[tool]} tool")
                    wait_for_release = pinch.drawing
                elif key and key in "1234567890":
                    index = 9 if key == "0" else int(key) - 1
                    color_index = index
                    drawing.color = PALETTE[index]
                    wait_for_release = pinch.drawing
                elif key == "[" and brush_index > 0:
                    brush_index -= 1
                    drawing.brush_size = BRUSH_SIZES[brush_index]
                    notify(f"Brush size {BRUSH_SIZES[brush_index]} px")
                    wait_for_release = pinch.drawing
                elif key == "]" and brush_index < len(BRUSH_SIZES) - 1:
                    brush_index += 1
                    drawing.brush_size = BRUSH_SIZES[brush_index]
                    notify(f"Brush size {BRUSH_SIZES[brush_index]} px")
                    wait_for_release = pinch.drawing
                elif key in ("z", "\x1a"):
                    if not drawing.undo():
                        notify("Nothing to undo", WARNING_COLOR)
                    wait_for_release = pinch.drawing
                elif key in ("y", "\x19"):
                    if not drawing.redo():
                        notify("Nothing to redo", WARNING_COLOR)
                    wait_for_release = pinch.drawing
                elif key == "c":
                    if drawing.clear():
                        notify("Canvas cleared - Z to undo", SUCCESS_COLOR)
                    wait_for_release = pinch.drawing
                elif key == "s":
                    try:
                        path = save_artwork(drawing.ink_rgba, OUTPUT_DIR)
                    except (OSError, cv2.error) as error:
                        print(f"Could not save artwork: {error}")
                        notify("Could not save PNG", ERROR_COLOR, 3.0)
                    else:
                        print(f"Saved artwork to {path}")
                        notify(f"Saved {path.name}", SUCCESS_COLOR)
                elif key == "v":
                    path = OUTPUT_DIR / f"pinchpaint_{_timestamp()}.svg"
                    try:
                        drawing.export_svg(path)
                    except (OSError, ValueError, cv2.error) as error:
                        print(f"Could not save SVG: {error}")
                        notify("Could not save SVG", ERROR_COLOR, 3.0)
                    else:
                        print(f"Saved SVG to {path}")
                        notify(f"Saved {path.name}", SUCCESS_COLOR)
                    wait_for_release = pinch.drawing
                elif key == "g":
                    if recording is None:
                        recording = Recording.start(monotonic())
                        notify("Recording started - press G to finish", WARNING_COLOR, 3.0)
                    else:
                        stop_recording()
                elif key == "f":
                    fullscreen = not fullscreen
                    cv2.setWindowProperty(
                        WINDOW_NAME,
                        cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                    )
                    notify("Fullscreen" if fullscreen else "Windowed mode")

                if (
                    not args.no_autosave
                    and not pinch.drawing
                    and drawing.history
                    and monotonic() - last_autosave_time >= AUTOSAVE_INTERVAL
                    and drawing.revision != last_autosave_revision
                ):
                    try:
                        autosave(drawing, AUTOSAVE_DIR)
                    except (OSError, ValueError, SessionError) as error:
                        if not autosave_error_notified:
                            print(f"Autosave failed: {error}")
                            autosave_error_notified = True
                    else:
                        last_autosave_time = monotonic()
                        last_autosave_revision = drawing.revision
                        autosave_error_notified = False
    finally:
        if recording is not None:
            stop_recording()
        if drawing is not None:
            drawing.finish_active()
        if drawing is not None and drawing.history and not args.no_autosave:
            try:
                saved_path, preview_path = autosave(drawing, AUTOSAVE_DIR)
            except (OSError, ValueError, SessionError) as error:
                print(f"Could not write the final autosave: {error}")
            else:
                print(f"Final session saved to {saved_path}")
                print(f"Autosave preview: {preview_path}")
        camera.release()
        cv2.destroyAllWindows()
        if timer is not None:
            print(timer.summary())


if __name__ == "__main__":
    raise SystemExit(main())
