
import carla
import time
import queue
import numpy as np
import cv2

client = carla.Client("localhost", 2000)
client.set_timeout(10.0)

world = client.get_world()
blueprints = world.get_blueprint_library()

vehicle = None
camera = None

frame_queue = queue.Queue(maxsize=1)

# Our custom class IDs
# 0 = Other
# 1 = Road
# 2 = Sidewalk
# 3 = Vehicle
# 4 = Pedestrian
# 5 = Road line
# 6 = Traffic light

CLASS_MAP = np.zeros(256, dtype=np.uint8)

CLASS_MAP[1] = 1
CLASS_MAP[2] = 2
CLASS_MAP[[14, 15, 16, 17, 18, 19]] = 3
CLASS_MAP[12] = 4
CLASS_MAP[24] = 5
CLASS_MAP[7] = 6

# BGR colours for OpenCV
PALETTE = np.array([
    [40, 40, 40],       # Other
    [128, 64, 128],     # Road
    [232, 35, 244],     # Sidewalk
    [142, 0, 0],        # Vehicle
    [60, 20, 220],      # Pedestrian
    [50, 234, 157],     # Road line
    [30, 170, 250]      # Traffic light
], dtype=np.uint8)

CLASS_NAMES = [
    "Other",
    "Road",
    "Sidewalk",
    "Vehicle",
    "Pedestrian",
    "Road line",
    "Traffic light"
]

try:
    # Spawn vehicle
    vehicle_bp = blueprints.find("vehicle.tesla.model3")
    spawn_points = world.get_map().get_spawn_points()

    vehicle = world.try_spawn_actor(
        vehicle_bp,
        spawn_points[0]
    )

    if vehicle is None:
        raise RuntimeError("Vehicle spawn failed")

    # Create semantic segmentation camera
    camera_bp = blueprints.find(
        "sensor.camera.semantic_segmentation"
    )

    camera_bp.set_attribute("image_size_x", "640")
    camera_bp.set_attribute("image_size_y", "480")
    camera_bp.set_attribute("fov", "90")

    transform = carla.Transform(
        carla.Location(x=1.5, y=0, z=1.4)
    )

    camera = world.spawn_actor(
        camera_bp,
        transform,
        attach_to=vehicle
    )

    # Process raw semantic labels
    def process_image(image):

        array = np.frombuffer(
            image.raw_data,
            dtype=np.uint8
        ).reshape(image.height, image.width, 4)

        # CARLA semantic tag is stored in the red channel
        raw_labels = array[:, :, 2]

        # Convert original CARLA IDs to our 7 classes
        custom_labels = CLASS_MAP[raw_labels]

        # Convert class IDs to display colours
        colored_mask = PALETTE[custom_labels]

        if frame_queue.full():
            try:
                frame_queue.get_nowait()
            except queue.Empty:
                pass

        try:
            frame_queue.put_nowait(colored_mask)
        except queue.Full:
            pass

    camera.listen(process_image)

    vehicle.set_autopilot(True)

    cv2.namedWindow(
        "Custom Semantic Segmentation",
        cv2.WINDOW_NORMAL
    )

    print("Semantic camera running. Press Q to quit.")

    while True:

        try:
            frame = frame_queue.get(timeout=1.0)
        except queue.Empty:
            continue

        # Display segmentation
        display = frame.copy()

        # Display class legend
        for i, name in enumerate(CLASS_NAMES):
            y = 25 + i * 25

            color = tuple(
                int(c) for c in PALETTE[i]
            )

            cv2.putText(
                display,
                name,
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )

        cv2.imshow(
            "Custom Semantic Segmentation",
            display
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if cv2.getWindowProperty(
            "Custom Semantic Segmentation",
            cv2.WND_PROP_VISIBLE
        ) < 1:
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
