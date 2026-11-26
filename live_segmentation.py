
import carla
import cv2
import numpy as np
import torch
import torch_directml
import torchvision
import time
import queue

from torchvision import transforms
from torchvision.models.segmentation import deeplabv3_resnet50
from PIL import Image

# ---------------- CONFIGURATION ----------------

CHECKPOINT = "checkpoints/deeplabv3_best.pth"

INPUT_WIDTH = 320
INPUT_HEIGHT = 240

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

CONFIDENCE_DISPLAY = False

CLASS_NAMES = [
    "Other",
    "Road",
    "Sidewalk",
    "Traffic",
    "Pedestrian",
    "Road line"
]

# BGR colours for OpenCV
PALETTE = np.array([
    [0, 0, 0],        # Other - black
    [0, 180, 0],      # Road - green
    [255, 100, 0],    # Sidewalk - blue/orange
    [0, 0, 255],      # Traffic - red
    [255, 0, 255],    # Pedestrian - magenta
    [0, 255, 255]     # Road line - yellow
], dtype=np.uint8)

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

device = torch_directml.device()

# ---------------- MODEL ----------------

print("Loading segmentation model...")

model = deeplabv3_resnet50(
    weights=None,
    weights_backbone=None,
    num_classes=6
)

checkpoint = torch.load(CHECKPOINT, map_location="cpu")
model.load_state_dict(checkpoint["model_state_dict"])

model.to(device)
model.eval()

print("Model loaded on:", device)

# ---------------- CAMERA QUEUE ----------------

frame_queue = queue.Queue(maxsize=1)

def camera_callback(image):
    array = np.frombuffer(image.raw_data, dtype=np.uint8)
    array = array.reshape((image.height, image.width, 4))

    rgb = array[:, :, :3][:, :, ::-1].copy()

    if frame_queue.full():
        try:
            frame_queue.get_nowait()
        except queue.Empty:
            pass

    try:
        frame_queue.put_nowait(rgb)
    except queue.Full:
        pass

# ---------------- VISUALIZATION ----------------

def create_legend(image):
    x = 10
    y = 25

    for i, name in enumerate(CLASS_NAMES):
        colour = tuple(int(c) for c in PALETTE[i])

        cv2.rectangle(
            image,
            (x, y - 13),
            (x + 12, y - 1),
            colour,
            -1
        )

        cv2.putText(
            image,
            name,
            (x + 17, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        x += 95

    return image


def segment_frame(rgb):
    resized = cv2.resize(
        rgb,
        (INPUT_WIDTH, INPUT_HEIGHT),
        interpolation=cv2.INTER_LINEAR
    )

    image = resized.astype(np.float32) / 255.0
    image = (image - MEAN) / STD

    tensor = torch.from_numpy(
        image.transpose(2, 0, 1).copy()
    ).unsqueeze(0).float().to(device)

    with torch.no_grad():
        output = model(tensor)["out"]
        prediction = output.argmax(dim=1)[0].cpu().numpy()

    mask = PALETTE[prediction]

    mask = cv2.resize(
        mask,
        (CAMERA_WIDTH, CAMERA_HEIGHT),
        interpolation=cv2.INTER_NEAREST
    )

    original = cv2.resize(
        rgb,
        (CAMERA_WIDTH, CAMERA_HEIGHT)
    )

    original_bgr = cv2.cvtColor(
        original,
        cv2.COLOR_RGB2BGR
    )

    overlay = cv2.addWeighted(
        original_bgr,
        0.55,
        mask,
        0.45,
        0
    )

    mask = create_legend(mask.copy())
    overlay = create_legend(overlay)

    return original_bgr, mask, overlay


# ---------------- CARLA ----------------

client = carla.Client("localhost", 2000)
client.set_timeout(10.0)

world = client.get_world()
blueprints = world.get_blueprint_library()

vehicle = None
camera = None

try:
    # Spawn vehicle
    vehicle_bp = blueprints.find("vehicle.tesla.model3")

    spawn_points = world.get_map().get_spawn_points()

    for spawn_point in spawn_points:
        vehicle = world.try_spawn_actor(vehicle_bp, spawn_point)
        if vehicle:
            break

    if vehicle is None:
        raise RuntimeError("Could not spawn vehicle. Try another CARLA map.")

    print("Vehicle spawned.")

    # Attach camera
    camera_bp = blueprints.find("sensor.camera.rgb")
    camera_bp.set_attribute("image_size_x", str(CAMERA_WIDTH))
    camera_bp.set_attribute("image_size_y", str(CAMERA_HEIGHT))
    camera_bp.set_attribute("fov", "90")
    camera_bp.set_attribute("sensor_tick", "0.0")

    camera_transform = carla.Transform(
        carla.Location(x=1.5, z=2.4)
    )

    camera = world.spawn_actor(
        camera_bp,
        camera_transform,
        attach_to=vehicle
    )

    camera.listen(camera_callback)

    vehicle.set_autopilot(True)

    print("Camera running. Press Q to quit.")

    # ---------------- MAIN LOOP ----------------

    previous_time = time.time()
    fps = 0

    while True:
        try:
            rgb = frame_queue.get(timeout=2.0)
        except queue.Empty:
            print("Waiting for camera frames...")
            continue

        original, mask, overlay = segment_frame(rgb)

        current_time = time.time()
        elapsed = current_time - previous_time

        if elapsed > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / elapsed)

        previous_time = current_time

        cv2.putText(
            overlay,
            f"Inference FPS: {fps:.1f}",
            (10, CAMERA_HEIGHT - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        combined = np.hstack([
            original,
            mask,
            overlay
        ])

        cv2.imshow(
            "CARLA - Live Semantic Segmentation",
            combined
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    print("Cleaning up...")

    if camera is not None:
        camera.stop()
        camera.destroy()

    if vehicle is not None:
        vehicle.destroy()

    cv2.destroyAllWindows()
    print("Done.")
