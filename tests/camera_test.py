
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

# Store only the latest camera frame
frame_queue = queue.Queue(maxsize=1)

try:
    # Spawn vehicle
    vehicle_bp = blueprints.find("vehicle.tesla.model3")
    spawn_points = world.get_map().get_spawn_points()

    vehicle = world.try_spawn_actor(
        vehicle_bp, spawn_points[0]
    )

    if vehicle is None:
        raise RuntimeError("Vehicle spawn failed")

    # Configure camera
    camera_bp = blueprints.find("sensor.camera.rgb")

    camera_bp.set_attribute("image_size_x", "800")
    camera_bp.set_attribute("image_size_y", "600")
    camera_bp.set_attribute("fov", "90")

    transform = carla.Transform(
        carla.Location(x=1.5, y=0, z=1.4)
    )

    camera = world.spawn_actor(
        camera_bp,
        transform,
        attach_to=vehicle
    )

    # Camera callback: no GUI operations here
    def process_image(image):
        array = np.frombuffer(
            image.raw_data, dtype=np.uint8
        )

        array = array.reshape(
            (image.height, image.width, 4)
        )

        frame = array[:, :, :3].copy()

        # Discard an old frame if the queue is full
        if frame_queue.full():
            try:
                frame_queue.get_nowait()
            except queue.Empty:
                pass

        try:
            frame_queue.put_nowait(frame)
        except queue.Full:
            pass

    camera.listen(process_image)

    vehicle.set_autopilot(True)

    cv2.namedWindow("CARLA RGB Camera", cv2.WINDOW_NORMAL)

    print("Camera running. Press Q or close the window to quit.")

    while True:

        try:
            frame = frame_queue.get(timeout=1.0)
            cv2.imshow("CARLA RGB Camera", frame)

        except queue.Empty:
            print("Waiting for camera frame...")
            continue

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if cv2.getWindowProperty(
            "CARLA RGB Camera",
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

    print("Cleanup complete.")
