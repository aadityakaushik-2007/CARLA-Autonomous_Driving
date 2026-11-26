
from pathlib import Path

# ---------------- PROJECT PATHS ----------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "deeplabv3_best.pth"


# ---------------- CARLA CONNECTION ----------------

CARLA_HOST = "localhost"
CARLA_PORT = 2000
CARLA_TIMEOUT = 10.0

VEHICLE_BLUEPRINT = "vehicle.tesla.model3"
INFERENCE_FPS = 12


# ---------------- CAMERA CONFIGURATION ----------------

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FOV = 90

CAMERA_POSITION = (1.5, 0.0, 2.4)


# ---------------- MODEL CONFIGURATION ----------------

MODEL_WIDTH = 320
MODEL_HEIGHT = 240

NUM_CLASSES = 6

CLASS_NAMES = [
    "Other",
    "Road",
    "Sidewalk",
    "Traffic",
    "Pedestrian",
    "Road line"
]

# BGR colours for OpenCV visualisation
CLASS_COLORS = [
    (0, 0, 0),        # Other
    (0, 180, 0),      # Road
    (255, 100, 0),    # Sidewalk
    (0, 0, 255),      # Traffic
    (255, 0, 255),    # Pedestrian
    (0, 255, 255)     # Road line
]


# ---------------- ROAD DETECTION ----------------

ROAD_CLASS_ID = 1

# Fraction of image height used for road detection.
# We'll tune these after visualising the road centre.
ROAD_SCAN_START = 0.60
ROAD_SCAN_END = 0.95

MIN_ROAD_PIXELS = 100


# ---------------- VEHICLE CONTROL ----------------

TARGET_SPEED = 10.0       # km/h
MAX_SPEED = 20.0          # km/h

MAX_THROTTLE = 0.35
MAX_BRAKE = 0.5
MAX_STEERING = 0.6


# ---------------- PID CONFIGURATION ----------------

PID_KP = 0.45
PID_KI = 0.0
PID_KD = 0.0

PID_OUTPUT_LIMIT = MAX_STEERING


# ---------------- DISPLAY ----------------

SHOW_DEBUG_WINDOWS = True
