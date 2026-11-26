
import carla
import cv2
import numpy as np
import random
import queue
import time
from pathlib import Path

# ---------------- CONFIGURATION ----------------

IMAGE_DIR = Path("dataset/images")
MASK_DIR = Path("dataset/masks")

TARGET_PEDESTRIAN_IMAGES = 1000
NUM_WALKERS = 25

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
FOV = 90

MIN_PEDESTRIAN_PIXELS = 20
SPAWN_RADIUS_MIN = 8
SPAWN_RADIUS_MAX = 20
REPLENISH_DISTANCE = 25

TM_PORT = 8000

# Seven-class mapping
# Raw CARLA semantic IDs -> our dataset IDs
CLASS_MAP = {
    1: 1,                  # Road
    2: 2,                  # Sidewalk
    7: 6,                  # Traffic light
    12: 4,                 # Pedestrian
    14: 3, 15: 3, 16: 3,  # Vehicles
    18: 3, 19: 3,          # Other road traffic
    24: 5                  # Road line
}

# ------------------------------------------------


def get_next_index():
    existing = list(IMAGE_DIR.glob("*.png"))

    if not existing:
        return 0

    indices = []

    for path in existing:
        try:
            indices.append(int(path.stem))
        except ValueError:
            continue

    return max(indices) + 1


def make_mask(raw_image):
    raw = np.frombuffer(
        raw_image.raw_data,
        dtype=np.uint8
    ).reshape((IMAGE_HEIGHT, IMAGE_WIDTH, 4))

    semantic_ids = raw[:, :, 2]

    mask = np.zeros(
        (IMAGE_HEIGHT, IMAGE_WIDTH),
        dtype=np.uint8
    )

    for source_id, target_id in CLASS_MAP.items():
        mask[semantic_ids == source_id] = target_id

    return mask


def spawn_walkers(world, blueprints, ego_location, count):
    walkers = []
    controllers = []

    navigation_locations = []

    attempts = 0

    while len(navigation_locations) < count and attempts < count * 30:
        attempts += 1

        location = world.get_random_location_from_navigation()

        if location is None:
            continue

        distance = location.distance(ego_location)

        if SPAWN_RADIUS_MIN <= distance <= SPAWN_RADIUS_MAX:
            navigation_locations.append(location)

    for location in navigation_locations:
        blueprint = random.choice(blueprints)

        if blueprint.has_attribute("is_invincible"):
            blueprint.set_attribute("is_invincible", "false")

        transform = carla.Transform(location)

        walker = world.try_spawn_actor(blueprint, transform)

        if walker is None:
            continue

        controller_bp = world.get_blueprint_library().find(
            "controller.ai.walker"
        )

        controller = world.try_spawn_actor(
            controller_bp,
            carla.Transform(),
            walker
        )

        if controller is None:
            walker.destroy()
            continue

        walkers.append(walker)
        controllers.append(controller)

    return walkers, controllers


def main():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    MASK_DIR.mkdir(parents=True, exist_ok=True)

    existing_images = list(IMAGE_DIR.glob("*.png"))
    existing_masks = list(MASK_DIR.glob("*.png"))

    if len(existing_images) != 5000 or len(existing_masks) != 5000:
        raise RuntimeError(
            "Expected exactly 5000 existing images and masks. "
            "Check the dataset folders before continuing."
        )

    next_index = get_next_index()

    if next_index != 5000:
        raise RuntimeError(
            f"Expected next index 5000, found {next_index}. "
            "Stopping to avoid overwriting files."
        )

    client = carla.Client("localhost", 2000)
    client.set_timeout(20.0)

    world = client.get_world()
    original_settings = world.get_settings()

    vehicle = None
    rgb_camera = None
    semantic_camera = None

    walkers = []
    controllers = []

    rgb_queue = queue.Queue(maxsize=2)
    semantic_queue = queue.Queue(maxsize=2)

    pedestrian_images = 0

    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        world.apply_settings(settings)

        traffic_manager = client.get_trafficmanager(TM_PORT)
        traffic_manager.set_synchronous_mode(True)

        blueprint_library = world.get_blueprint_library()

        # Spawn ego vehicle
        vehicle_bp = blueprint_library.find("vehicle.tesla.model3")

        spawn_points = world.get_map().get_spawn_points()
        random.shuffle(spawn_points)

        for spawn_point in spawn_points:
            vehicle = world.try_spawn_actor(vehicle_bp, spawn_point)

            if vehicle is not None:
                break

        if vehicle is None:
            raise RuntimeError("Could not spawn ego vehicle.")

        vehicle.set_autopilot(True, TM_PORT)

        # Attach RGB camera
        camera_transform = carla.Transform(
            carla.Location(x=1.5, z=2.4)
        )

        rgb_bp = blueprint_library.find("sensor.camera.rgb")
        rgb_bp.set_attribute("image_size_x", str(IMAGE_WIDTH))
        rgb_bp.set_attribute("image_size_y", str(IMAGE_HEIGHT))
        rgb_bp.set_attribute("fov", str(FOV))

        rgb_camera = world.spawn_actor(
            rgb_bp,
            camera_transform,
            attach_to=vehicle
        )

        # Attach semantic camera
        semantic_bp = blueprint_library.find(
            "sensor.camera.semantic_segmentation"
        )

        semantic_bp.set_attribute("image_size_x", str(IMAGE_WIDTH))
        semantic_bp.set_attribute("image_size_y", str(IMAGE_HEIGHT))
        semantic_bp.set_attribute("fov", str(FOV))

        semantic_camera = world.spawn_actor(
            semantic_bp,
            camera_transform,
            attach_to=vehicle
        )

        def rgb_callback(image):
            if rgb_queue.full():
                try:
                    rgb_queue.get_nowait()
                except queue.Empty:
                    pass
            rgb_queue.put(image)

        def semantic_callback(image):
            if semantic_queue.full():
                try:
                    semantic_queue.get_nowait()
                except queue.Empty:
                    pass
            semantic_queue.put(image)

        rgb_camera.listen(rgb_callback)
        semantic_camera.listen(semantic_callback)

        world.tick()

        # Wait for initial camera frames
        time.sleep(1)

        # Spawn pedestrians around ego
        walker_blueprints = blueprint_library.filter("walker.pedestrian.*")

        walkers, controllers = spawn_walkers(
            world,
            walker_blueprints,
            vehicle.get_location(),
            NUM_WALKERS
        )

        for controller in controllers:
            controller.start()

            destination = world.get_random_location_from_navigation()

            if destination is not None:
                controller.go_to_location(destination)

            controller.set_max_speed(random.uniform(0.8, 1.8))

        print(f"Spawned {len(walkers)} pedestrians.")
        print("Starting pedestrian-focused collection...")

        last_spawn_location = vehicle.get_location()
        last_status_time = time.time()

        while pedestrian_images < TARGET_PEDESTRIAN_IMAGES:
            frame_id = world.tick()

            rgb_image = None
            semantic_image = None

            deadline = time.time() + 5

            while time.time() < deadline:
                try:
                    candidate = rgb_queue.get(timeout=0.1)

                    if candidate.frame == frame_id:
                        rgb_image = candidate
                        break
                except queue.Empty:
                    continue

            while time.time() < deadline:
                try:
                    candidate = semantic_queue.get(timeout=0.1)

                    if candidate.frame == frame_id:
                        semantic_image = candidate
                        break
                except queue.Empty:
                    continue

            if rgb_image is None or semantic_image is None:
                continue

            raw = np.frombuffer(
                semantic_image.raw_data,
                dtype=np.uint8
            ).reshape((IMAGE_HEIGHT, IMAGE_WIDTH, 4))

            raw_ids = raw[:, :, 2]

            pedestrian_pixels = np.count_nonzero(raw_ids == 12)

            if pedestrian_pixels >= MIN_PEDESTRIAN_PIXELS:
                mask = make_mask(semantic_image)

                rgb = np.frombuffer(
                    rgb_image.raw_data,
                    dtype=np.uint8
                ).reshape((IMAGE_HEIGHT, IMAGE_WIDTH, 4))

                rgb = cv2.cvtColor(rgb, cv2.COLOR_BGRA2BGR)

                filename = f"{next_index:06d}.png"

                cv2.imwrite(str(IMAGE_DIR / filename), rgb)
                cv2.imwrite(str(MASK_DIR / filename), mask)

                next_index += 1
                pedestrian_images += 1

            # Replenish pedestrians when ego moves away
            current_location = vehicle.get_location()

            if current_location.distance(last_spawn_location) >= REPLENISH_DISTANCE:
                new_walkers, new_controllers = spawn_walkers(
                    world,
                    walker_blueprints,
                    current_location,
                    NUM_WALKERS
                )

                walkers.extend(new_walkers)
                controllers.extend(new_controllers)

                for controller in new_controllers:
                    controller.start()

                    destination = world.get_random_location_from_navigation()

                    if destination is not None:
                        controller.go_to_location(destination)

                    controller.set_max_speed(random.uniform(0.8, 1.8))

                last_spawn_location = current_location

            if time.time() - last_status_time >= 5:
                print(
                    f"Pedestrian images: {pedestrian_images}/"
                    f"{TARGET_PEDESTRIAN_IMAGES} | "
                    f"Total dataset images: {next_index}"
                )
                last_status_time = time.time()

        print("\nPedestrian collection complete.")

    except KeyboardInterrupt:
        print("\nCollection interrupted.")

    finally:
        print("Cleaning up CARLA actors...")

        if rgb_camera is not None:
            rgb_camera.stop()
            rgb_camera.destroy()

        if semantic_camera is not None:
            semantic_camera.stop()
            semantic_camera.destroy()

        for controller in controllers:
            if controller.is_alive:
                controller.stop()

        for controller in controllers:
            if controller.is_alive:
                controller.destroy()

        for walker in walkers:
            if walker.is_alive:
                walker.destroy()

        if vehicle is not None and vehicle.is_alive:
            vehicle.destroy()

        traffic_manager.set_synchronous_mode(False)
        world.apply_settings(original_settings)

        print("Cleanup complete.")


if __name__ == "__main__":
    main()
