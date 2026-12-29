# PinchPaint

Draw in the air with your hand. Pinch your thumb and index finger to paint, and
open them to stop. All you need is a webcam.

PinchPaint shows two synchronized views: the live camera with your drawing on
top, and the drawing alone on a clean canvas. Strokes can be exported as
transparent PNGs or as vector SVG.

![Drawing a stick figure in the air by pinching two fingers](docs/demo.gif)

The clip shows the core pinch interaction; the current interface adds the
palette, shape tools, history, recording and export.

![The PinchPaint interface with a test-pattern camera panel](docs/ui-preview.png)

*Interface preview; the camera panel uses a test pattern.*

[راهنمای فارسی](README.fa.md)

## Features

### Draw

- **Colours** — ten-colour palette on keys `1`–`9` and `0`
- **Brush and eraser** — pressure-like brush width that grows slightly with speed
- **Shape tools** — line, rectangle and oval with a live preview
- **Auto-shape snap** — a closed freehand loop can become a clean
  ellipse, rectangle or triangle (toggle with `A`)
- **Multi-level undo and redo** — `Z` / `Y`, including undo after clearing
- **Distance-independent pinch** — the fingertip gap is normalised by palm size

### Export and recover

- **Transparent PNG** in full colour (`S`)
- **Vector SVG** with strokes, shapes and eraser masks (`V`)
- **Timelapse recording** of the whole window as GIF and MP4 (`G`), so the hand
  and the drawing are visible together
- **Autosave** every 30 seconds and on exit
- **Resume** a previous session, including its redo history (`--resume`)

### Interface and detection

- Two-panel layout with a live camera, checkerboard canvas, status bar, palette,
  brush sizes and history depth
- Pinch-ratio meter that explains why the brush is or is not active
- Help overlay (`H`), fullscreen presentation mode (`F`) and landmark toggle (`D`)
- One-Euro fingertip filtering plus two-frame confirmation for steady lines
- Automatic low-light enhancement (CLAHE) before hand tracking

## Getting started

You need Python 3.11 or newer, a webcam, and Linux or Ubuntu on Windows (WSL).

```bash
sudo apt update && sudo apt install -y python3-venv libgl1 libegl1 libgles2 v4l-utils
git clone https://github.com/skoba23/PinchPaint.git
cd PinchPaint
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./run.sh
```

On Linux without the WSL camera helper, run:

```bash
.venv/bin/python main.py
```

### Command-line options

`run.sh` forwards its arguments to `main.py`.

| Option | Effect |
| --- | --- |
| `--camera N` | Camera index (default `0`). Also available as `PINCHPAINT_CAMERA=N`. |
| `--resume` | Restore `outputs/autosave/session.json` before drawing. |
| `--no-autosave` | Do not write periodic autosaves. |
| `--fullscreen` | Start in fullscreen presentation mode. |

If a previous session exists, the app prints a hint at startup. It never
restores it silently; pass `--resume` when you want it back.

### Extra step on WSL

WSL cannot see the webcam by itself, so install
[usbipd-win](https://github.com/dorssel/usbipd-win). Then share the camera once,
in PowerShell **as administrator**:

```powershell
winget install usbipd
usbipd list
usbipd bind --busid <BUSID>
```

After that, `./run.sh` attaches the camera on every start and returns it to
Windows when you quit. If it picks the wrong device, choose one with
`PINCHPAINT_BUSID=<BUSID> ./run.sh`.

## Controls

Click the app window first so that it receives the keys.

| Input | Action |
| --- | --- |
| Pinch thumb and index finger | Draw (or drag the active shape) |
| `B` / `E` / `L` / `R` / `O` | Brush / eraser / line / rectangle / oval |
| `1` … `9`, `0` | Choose a palette colour |
| `[` / `]` | Smaller / larger brush |
| `A` | Toggle auto-shape snap |
| `Z` or `Ctrl+Z` | Undo |
| `Y` | Redo |
| `C` | Clear the canvas (undoable) |
| `S` | Save a transparent PNG |
| `V` | Save a vector SVG |
| `G` | Start or stop GIF + MP4 recording |
| `D` | Show or hide hand landmarks |
| `H` | Show or hide the help overlay |
| `F` | Toggle fullscreen |
| `Q` or `Esc` | Quit |

Changing a tool, colour or brush size while pinching ends the current stroke;
release and pinch again to continue. Help is modal: drawing pauses while the
help overlay is open.

### Auto-shape snap

When snap is on, a brush stroke that ends close to where it started is checked
for a clean rectangle, ellipse or triangle. The check is deliberately
conservative: open lines, letters and ambiguous scribbles are left untouched.
Undo removes the snapped shape; the freehand command has been replaced in the
history. Snap is off by default.

## Outputs

Everything is written under `outputs/`:

| Path | Content |
| --- | --- |
| `pinchpaint_<timestamp>.png` | Colour ink with a transparent background |
| `pinchpaint_<timestamp>.svg` | Vector paths, native shapes and SVG eraser masks |
| `pinchpaint_<timestamp>_timelapse.gif` | Recorded window frames (default 10 FPS) |
| `pinchpaint_<timestamp>_timelapse.mp4` | The same recording when an MP4 codec is available |
| `autosave/session.json` | Restore-able command history, cursor and canvas size |
| `autosave/autosave.png` | Preview of the last autosave |

PNG exports are transparent, so white ink is meant for a dark background; view
them over a contrasting page. The canvas panel uses a checkerboard for the same
reason.

Autosave runs when the hand is released, so a session is never split mid-stroke.
The session file also keeps the redo branch. If the camera resolution changes,
the next `--resume` scales points and brush widths to the new canvas.

## How it works

```mermaid
flowchart LR
    A[Webcam frame] --> B[Low-light prep<br/>CLAHE when dark]
    B --> C[Hand tracker<br/>21 landmarks]
    C --> D[Gesture detector<br/>pinch + brush midpoint]
    D --> E[Drawing engine<br/>colour strokes · shapes · history]
    E --> F[Camera view]
    E --> G[Canvas view]
    E --> H[PNG · SVG · session]
    F --> I[Window and recorder]
    G --> I
```

| File | Responsibility |
| --- | --- |
| `main.py` | Camera loop, CLI, keyboard, autosave and recording |
| `src/hand_tracker.py` | MediaPipe tracking plus low-light preparation |
| `src/gesture_detector.py` | Pinch hysteresis, confirmation frames and fingertip filters |
| `src/drawing_engine.py` | Coloured raster, tools, previews, undo/redo and replay |
| `src/commands.py` | Stroke, shape and clear command records |
| `src/shapes.py` | Shape geometry for lines, rectangles, ellipses and triangles |
| `src/shape_recognition.py` | Conservative freehand-to-shape recognition |
| `src/canvas_renderer.py` | Two-panel UI, HUD and PNG export |
| `src/svg_export.py` | SVG paths, native primitives and eraser masks |
| `src/project.py` | JSON session save/load and autosave |
| `src/recorder.py` | GIF and MP4 timelapse encoding |
| `src/frame_timer.py` | FPS and per-stage timing |
| `src/config.py` | Thresholds, palette, brush sizes and recording limits |

### Design decisions

**Distance does not matter.** The fingertip gap is divided by palm size, so a
pinch looks the same near the camera or far from it. Palm size is the larger of
palm length and scaled palm width, because tilting the hand usually shortens
only one of them.

**Raw landmarks decide, filtered landmarks draw.** The pinch ratio is computed
from raw landmarks so a gesture reacts within two frames. Only the two
fingertips pass through the One-Euro filter; their midpoint becomes the brush
position. Short tracking dropouts keep the stroke open for up to five frames.

**Drawings are commands, not just pixels.** Brush and eraser strokes, shapes and
clears are replayed into one RGBA image. Undo and redo move a cursor through
that command list, clear is itself undoable, and the same history feeds SVG
export and session files.

**Erasers are part of the history.** On screen an eraser reduces alpha. In SVG
it becomes a `<mask>` over everything drawn before it, preserving the exact
order of drawing and erasing.

**Smoothing is a trade-off.** Each frame, the brush moves 65% of the way to the
hand, with a small dead zone for tremor; when the pinch ends, the stroke catches
up to the last accepted hand position. Faster strokes get a modest width
increase. Hysteresis (`0.25` to start, `0.35` to stop) plus two confirmation
frames prevents flicker around the threshold.

**Low light is handled before the model.** If a frame's average brightness is
below the threshold, a CLAHE pass lifts the shadows of a downscaled copy. The
displayed camera image is not altered.

**Snap is conservative.** A freehand stroke must be closed, large enough and
stable in shape before it is replaced. This is intentionally an opt-in tool,
not something that rewrites every stroke.

## Performance

The first version ran at 13 FPS. Timing each stage showed that the app was
mostly waiting for the camera, not computing, and fixed-rate capture plus
size-limited tracking brought it near the camera's 30 FPS.

The current version keeps that target while adding colour, shapes and the
richer interface. On the development machine, an 80-frame run with no hand in
view measured 30.0 FPS: camera wait 15.8 ms, hand model 10.5 ms, and UI
composition 6.8 ms. Ink is composited only inside its bounding box, and the
canvas panel is cached between ink changes. `D` can hide landmarks, and
`--fullscreen` is useful for presentations.

Many webcams lower their frame rate in dim light. `run.sh` turns that behaviour
off when the camera supports it.

## Tests

The tests use simulated hands, synthetic frames and a fake clock, so they need
no camera. They cover the drawing engine, undo/redo, erasers, shape
recognition, SVG masks, sessions, the recorder, UI composition and gesture
thresholds.

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

## Use cases

- Teaching and presentations with a virtual board and no mouse
- Accessibility for people who cannot use a mouse or touch screen
- Medical, laboratory and food environments where touching a screen is avoided
- Interactive drawing for children, where pinching is more natural than a cursor
- Exhibition installations, live performance and quick brainstorming sketches
- Recording tutorials where the hand and the drawing appear together

## Ideas for later

- Two-hand mode: one hand draws while the other erases
- Collaborative canvas over WebSocket
- Layers and an on-screen pinch-controlled toolbar
- Replay directly from the stroke timeline (in addition to video recording)
- Optional colourisation or image-generation pass for finished sketches
- A calibration wizard for individual hand sizes and lighting
- Standalone packaging with PyInstaller

## Built with

[MediaPipe](https://github.com/google-ai-edge/mediapipe),
[OpenCV](https://opencv.org), [NumPy](https://numpy.org) and
[Pillow](https://python-pillow.org).
