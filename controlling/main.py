
import carla
import cv2
import numpy as np
import torch
import torch_directml
import queue
import time
import ctypes

from torchvision.models.segmentation import deeplabv3_resnet50

from .config import *
from .road_detector import RoadDetector
from .vehicle_controller import VehicleController


# ---------------- DEVICE ----------------

device = torch_directml.device()

# ---------------- MANUAL KEYBOARD CONTROL ----------------

user32 = ctypes.windll.user32

def key_pressed(key):
    return bool(user32.GetAsyncKeyState(key) & 0x8000)


def get_manual_control():
    import ctypes
    import carla

    def pressed(key):
        return bool(ctypes.windll.user32.GetAsyncKeyState(key) & 0x8000)

    forward = pressed(ord("W"))
    reverse = pressed(ord("S"))

    steer = 0.0

    if pressed(ord("A")):
        steer = -0.45
    elif pressed(ord("D")):
        steer = 0.45

    brake = 1.0 if pressed(0x20) else 0.0

    throttle = 0.0
    is_reversing = False

    if not brake:
        if forward and not reverse:
            throttle = 0.35
        elif reverse and not forward:
            throttle = 0.35
            is_reversing = True

    return carla.VehicleControl(
        throttle=throttle,
        steer=steer,
        brake=brake,
        reverse=is_reversing
    )
# ---------------- MODEL ----------------

def load_model():

    print("Loading DeepLabV3...")

    model = deeplabv3_resnet50(
        weights=None,
        weights_backbone=None,
        num_classes=NUM_CLASSES
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu"
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    print("Model loaded:", device)

    return model


# ---------------- IMAGE PREPROCESSING ----------------

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)



def run_segmentation(model, rgb):

    resized = cv2.resize(
        rgb,
        (MODEL_WIDTH, MODEL_HEIGHT),
        interpolation=cv2.INTER_LINEAR
    )

    image = resized.astype(np.float32) / 255.0
    image = (image - MEAN) / STD

    tensor = torch.from_numpy(
        image.transpose(2, 0, 1).copy()
    ).unsqueeze(0).float().to(device)

    # Use no_grad instead of inference_mode for DirectML compatibility
    with torch.no_grad():

        output = model(tensor)["out"]

        prediction = (
            output.argmax(dim=1)[0]
            .cpu()
            .numpy()
        )

    return prediction



# ---------------- CAMERA ----------------

frame_queue = queue.Queue(maxsize=1)


def camera_callback(image):

    array = np.frombuffer(
        image.raw_data,
        dtype=np.uint8
    )

    array = array.reshape(
        (image.height, image.width, 4)
    )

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

def create_segmentation_visualization(mask):

    palette = np.asarray(CLASS_COLORS, dtype=np.uint8)

    colour_mask = palette[mask.astype(np.int64)]

    colour_mask = cv2.resize(
        colour_mask,
        (CAMERA_WIDTH, CAMERA_HEIGHT),
        interpolation=cv2.INTER_NEAREST
    )

    return colour_mask


def create_legend(image):

    x = 10
    y = 25

    for i, name in enumerate(CLASS_NAMES):

        colour = tuple(
            int(c) for c in CLASS_COLORS[i]
        )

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




def create_display(rgb, mask, control_result, fps, mode):

    # Original RGB camera feed
    original = cv2.resize(
        rgb,
        (CAMERA_WIDTH, CAMERA_HEIGHT)
    )

    original = cv2.cvtColor(
        original,
        cv2.COLOR_RGB2BGR
    )

    # Predicted segmentation mask
    palette = np.asarray(
        CLASS_COLORS,
        dtype=np.uint8
    )

    colour_mask = palette[mask.astype(np.int64)]

    colour_mask = cv2.resize(
        colour_mask,
        (CAMERA_WIDTH, CAMERA_HEIGHT),
        interpolation=cv2.INTER_NEAREST
    )

    # Controller information
    status = (
        f"Speed: {control_result['speed']:.1f} km/h | "
        f"Steer: {control_result['steer']:.2f} | "
        f"Throttle: {control_result['throttle']:.2f} | "
        f"Brake: {control_result['brake']:.2f}"
    )

    cv2.putText(
        original,
        f"MODE: {mode}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 165, 255) if mode == "AUTONOMOUS" else (0, 255, 0),
        2
    )

    cv2.putText(
        original,
        status,
        (10, CAMERA_HEIGHT - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        2
    )

    cv2.putText(
        original,
        f"FPS: {fps:.1f}",
        (10, CAMERA_HEIGHT - 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        2
    )

    original = create_legend(original)
    colour_mask = create_legend(colour_mask)

    combined = np.hstack([
        original,
        colour_mask
    ])

    cv2.imshow(
        "CARLA Autonomous Driving",
        combined
    )



# ---------------- MAIN ----------------

road_detector = RoadDetector()

def main():

    manual_mode = False

    client = carla.Client(
        CARLA_HOST,
        CARLA_PORT
    )

    client.set_timeout(CARLA_TIMEOUT)

    world = client.get_world()

    vehicle = None
    camera = None
    controller = None

    try:

        # Load model
        model = load_model()

        # Spawn vehicle
        blueprint_library = world.get_blueprint_library()

        vehicle_bp = blueprint_library.find(
            VEHICLE_BLUEPRINT
        )

        vehicle_bp.set_attribute(
            "role_name",
            "autonomous_vehicle"
        )

        spawn_points = world.get_map().get_spawn_points()

        for spawn_point in spawn_points:

            vehicle = world.try_spawn_actor(
                vehicle_bp,
                spawn_point
            )

            if vehicle is not None:
                break

        if vehicle is None:
            raise RuntimeError(
                "Could not spawn vehicle. "
                "Try another CARLA map or clear existing actors."
            )

        print("Vehicle spawned.")

        # Disable autopilot
        vehicle.set_autopilot(False)

        # Camera setup
        camera_bp = blueprint_library.find(
            "sensor.camera.rgb"
        )

        camera_bp.set_attribute(
            "image_size_x",
            str(CAMERA_WIDTH)
        )

        camera_bp.set_attribute(
            "image_size_y",
            str(CAMERA_HEIGHT)
        )

        camera_bp.set_attribute(
            "fov",
            str(CAMERA_FOV)
        )

        camera_transform = carla.Transform(
            carla.Location(
                x=CAMERA_POSITION[0],
                y=CAMERA_POSITION[1],
                z=CAMERA_POSITION[2]
            )
        )

        camera = world.spawn_actor(
            camera_bp,
            camera_transform,
            attach_to=vehicle
        )

        camera.listen(camera_callback)

        # Initialize controller
        controller = VehicleController(vehicle)

        print("\nAutonomous controller running.")
        print("M = Toggle mode | Q = Quit")
        print("Manual: W/A/S/D | SPACE = Emergency brake")

        previous_time = time.perf_counter()
        fps = 0.0
        inference_interval = 1.0 / INFERENCE_FPS
        last_inference_time = 0.0
        # ---------------- MAIN LOOP ----------------

        while True:

            try:
                rgb = frame_queue.get(timeout=2.0)

            except queue.Empty:

                vehicle.apply_control(
                    carla.VehicleControl(
                        throttle=0.0,
                        brake=1.0
                    )
                )

                continue
            current_time = time.perf_counter()
            if current_time - last_inference_time < inference_interval:
                continue
            last_inference_time = current_time

            # Segmentation
            mask = run_segmentation(model, rgb)

            # Road detection
            road_result = road_detector.detect(mask)

            # Keyboard events
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            # Toggle driving mode
            if key == ord("m"):

                manual_mode = not manual_mode

                road_detector.reset()
                controller.pid.reset()

                vehicle.apply_control(
                    carla.VehicleControl(
                        throttle=0.0,
                        brake=1.0
                    )
                )

                print(
                    "MANUAL MODE" if manual_mode
                    else "AUTONOMOUS MODE"
                )

            # ---------------- CONTROL ----------------

            if manual_mode:

                manual_control = get_manual_control()

                vehicle.apply_control(manual_control)

                control_result = {
                    "steer": manual_control.steer,
                    "throttle": manual_control.throttle,
                    "brake": manual_control.brake,
                    "speed": controller.get_speed(),
                    "road_detected": road_result["detected"]
                }

            else:

                control_result = controller.update(
                    road_result
                )

            # ---------------- FPS ----------------

            current_time = time.perf_counter()
            dt = current_time - previous_time

            if dt > 0:

                instantaneous_fps = 1.0 / dt

                fps = (
                    instantaneous_fps
                    if fps == 0
                    else 0.9 * fps + 0.1 * instantaneous_fps
                )

            previous_time = current_time

            # ---------------- DISPLAY ----------------

            mode = (
                "MANUAL"
                if manual_mode
                else "AUTONOMOUS"
            )

            create_display(
                rgb,
                mask,
                control_result,
                fps,
                mode
            )

    finally:

        print("\nStopping vehicle...")

        if controller is not None:
            controller.stop()

        if camera is not None:
            camera.stop()
            camera.destroy()

        if vehicle is not None:
            vehicle.destroy()

        cv2.destroyAllWindows()

        print("Controller shut down.")




if __name__ == "__main__":
    main()
