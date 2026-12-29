"""Tuning values and small constants shared by the app."""

# --- MediaPipe hand landmarks -------------------------------------------------
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
INDEX_FINGER_MCP = 5
MIDDLE_FINGER_MCP = 9
PINKY_MCP = 17

# --- Pinch detection ----------------------------------------------------------
PINCH_ON = 0.25
PINCH_OFF = 0.35
PALM_LENGTH_TO_WIDTH = 1.3
MAX_LOST_FRAMES = 5

# Filtering: calm when still, responsive when moving fast. The beta value is
# tuned for normalised image coordinates (0..1), where apparent hand speed is
# much smaller than it is in pixels.
ONE_EURO_MIN_CUTOFF = 1.0
ONE_EURO_BETA = 20.0
ONE_EURO_D_CUTOFF = 1.0

# Require consecutive frames to change state; this removes flicker.
PINCH_CONFIRM_FRAMES = 2
PINCH_RELEASE_FRAMES = 2

# --- Hand tracker -------------------------------------------------------------
MIN_DETECTION_CONFIDENCE = 0.6
MIN_TRACKING_CONFIDENCE = 0.6
TRACKER_MAX_WIDTH = 480
LOW_LIGHT_THRESHOLD = 70.0
CLAHE_CLIP_LIMIT = 2.5
CLAHE_TILE_GRID = 8

# --- Drawing ------------------------------------------------------------------
TOOL_BRUSH = "brush"
TOOL_ERASER = "eraser"
TOOL_LINE = "line"
TOOL_RECT = "rect"
TOOL_ELLIPSE = "ellipse"

BRUSH_TOOLS = (TOOL_BRUSH, TOOL_ERASER)
SHAPE_TOOLS = (TOOL_LINE, TOOL_RECT, TOOL_ELLIPSE)
ALL_TOOLS = (TOOL_BRUSH, TOOL_ERASER, TOOL_LINE, TOOL_RECT, TOOL_ELLIPSE)
TOOL_LABELS = {
    TOOL_BRUSH: "BRUSH",
    TOOL_ERASER: "ERASER",
    TOOL_LINE: "LINE",
    TOOL_RECT: "RECT",
    TOOL_ELLIPSE: "OVAL",
}

BRUSH_THICKNESS = 6  # default size, kept for backwards compatibility
BRUSH_SIZES = (3, 6, 12, 20)
BRUSH_SIZE_INDEX = 1
BRUSH_SMOOTHING = 0.65

# A small dead zone removes hand tremor without adding noticeable lag.
# It is applied to the brush movement, so a lagging brush can still settle.
MIN_BRUSH_SPEED = 1.5  # pixels per frame

# Faster strokes get a slightly wider, inkier line.
DYNAMIC_BRUSH = True
SPEED_WIDTH_GAIN = 0.6
SPEED_WIDTH_REFERENCE = 18.0  # pixels per frame

# Shapes smaller than this are treated as accidental pinches.
MIN_SHAPE_SIZE = 6.0

# --- Colours (RGB, newest palette uses keys 1..9 and 0) ----------------------
PALETTE = (
    (245, 245, 245),  # 1 white
    (24, 24, 28),     # 2 ink black
    (255, 87, 87),    # 3 coral red
    (255, 159, 67),   # 4 orange
    (255, 214, 79),   # 5 yellow
    (105, 219, 124),  # 6 green
    (56, 211, 199),   # 7 turquoise
    (86, 156, 255),   # 8 blue
    (170, 119, 255),  # 9 violet
    (255, 105, 180),  # 0 pink
)
COLOR_INDEX = 0

# --- Files, sessions and recording -------------------------------------------
OUTPUT_DIRNAME = "outputs"
AUTOSAVE_DIRNAME = "autosave"
SESSION_FILENAME = "session.json"
AUTOSAVE_PNG = "autosave.png"
AUTOSAVE_INTERVAL = 30.0

RECORD_FPS = 10
RECORD_MAX_WIDTH = 720
RECORD_MAX_FRAMES = 900  # 90 seconds at 10 FPS
RECORD_JPEG_QUALITY = 88

# --- Window / layout ----------------------------------------------------------
WINDOW_NAME = "PinchPaint"
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
