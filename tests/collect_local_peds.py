
import carla
import cv2
import numpy as np
import random
import queue
import time
from pathlib import Path

# =====================================================
# CONFIGURATION
# =====================================================

IMAGE_DIR = Path("dataset/images")
MASK_DIR = Path("dataset/masks")

START_INDEX = 5191
TARGET_IMAGES = 1000

CENTER = carla.Location(x=65, y=13, z=0)

NUM_WALKERS = 40
NUM_BACKGROUND_VEHICLES = 10

WALKER_RADIUS = 45.0
VEHICLE_RADIUS = 65.0

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
FOV = 90

CAPTURE_EVERY = 4
MIN_PEDESTRIAN_PIXELS = 20

TM_PORT = 8000

CLASS_MAP = {
    1: 1,                  # Road
    2: 2,                  # Sidewalk
    7: 6,                  # Traffic light
    12: 4,                 # Pedestrian
    14: 3, 15: 3, 16: 3,  # Traffic
    18: 3, 19: 3,          # Traffic
    24: 5                  # Road line
}

# =====================================================
# HELPERS
# =====================================================

def get_navigation_locations(world, count, center, radius):
    locations = []

    attempts = 0

    while len(locations) < count and attempts < count * 100:
        attempts += 1

        loc = world.get_random_location_from_navigation()

        if loc is None:
            continue

        if loc.distance(center) > radius:
            continue

        # Avoid spawning walkers almost on top of each other
        if any(loc.distance(existing) < 2.0 for existing in locations):
            continue

        locations.append(loc)

    return locations


def create_mask(semantic_image):
    raw = np.frombuffer(
        semantic_image.raw_data,
        dtype=np.uint8
    ).reshape((IMAGE_HEIGHT, IMAGE_WIDTH, 4))

    source = raw[:, :, 2]

    mask = np.zeros(
        (IMAGE_HEIGHT, IMAGE_WIDTH),
        dtype=np.uint8
    )

    for source_id, target_id in CLASS_MAP.items():
        mask[source == source_id] = target_id

    return mask, source


def get_camera_frame(image_queue, frame_id, timeout=5):
    deadline = time.time() + timeout

    while time.time() < deadline:
        remaining = deadline - time.time()

        try:
            image = image_queue.get(timeout=min(0.2, remaining))

            if image.frame == frame_id:
                return image

        except queue.Empty:
            continue

    return None


def spawn_walkers(world, blueprint_library, center):
    walker_blueprints = blueprint_library.filter(
        "walker.pedestrian.*"
    )

    locations = get_navigation_locations(
        world,
        NUM_WALKERS,
        center,
        WALKER_RADIUS
    )

    walkers = []
    controllers = []

    controller_bp = blueprint_library.find(
        "controller.ai.walker"
    )

    for location in locations:
        blueprint = random.choice(walker_blueprints)

        if blueprint.has_attribute("is_invincible"):
            blueprint.set_attribute("is_invincible", "false")

        walker = world.try_spawn_actor(
            blueprint,
            carla.Transform(location)
        )

        if walker is None:
            continue

        try:
            controller = world.spawn_actor(
                controller_bp,
                carla.Transform(),
                attach_to=walker
            )
        except Exception:
            walker.destroy()
            continue

        walkers.append(walker)
        controllers.append(controller)

    # Start AI after all actors have been spawned
    world.tick()

    for controller in controllers:
        controller.start()

        # Choose a destination within the same local area
        destinations = get_navigation_locations(
            world,
            1,
            center,
            WALKER_RADIUS
        )

        if destinations:
            controller.go_to_location(destinations[0])

        controller.set_max_speed(random.uniform(0.8, 1.8))

    return walkers, controllers


def spawn_background_traffic(world, blueprint_library, center, tm_port):
    vehicle_blueprints = blueprint_library.filter("vehicle.*")

    # Exclude vehicles that aren't ordinary four-wheel road vehicles
    valid_blueprints = []

    for bp in vehicle_blueprints:
        if bp.has_attribute("number_of_wheels"):
            if bp.get_attribute("number_of_wheels").as_int() == 4:
                valid_blueprints.append(bp)

    spawn_points = world.get_map().get_spawn_points()

    nearby_points = [
        point for point in spawn_points
        if point.location.distance(center) <= VEHICLE_RADIUS
    ]

    random.shuffle(nearby_points)

    vehicles = []

    for point in nearby_points:
        if len(vehicles) >= NUM_BACKGROUND_VEHICLES:
            break

        bp = random.choice(valid_blueprints)

        vehicle = world.try_spawn_actor(bp, point)

        if vehicle is None:
            continue

        vehicle.set_autopilot(True, tm_port)
        vehicles.append(vehicle)

    return vehicles


def build_local_route(world, start_transform):
    """
    Follow actual road waypoints while staying near the
    selected intersection. This is a local route, not a
    manually drawn path through arbitrary coordinates.
    """

    carla_map = world.get_map()

    waypoint = carla_map.get_waypoint(
        start_transform.location,
        project_to_road=True,
        lane_type=carla.LaneType.Driving
    )

    if waypoint is None:
        return []

    route = []
    previous = None

    for _ in range(100):
        route.append(waypoint.transform.location)

        candidates = waypoint.next(4.0)

        candidates = [
            candidate for candidate in candidates
            if candidate.transform.location.distance(CENTER) < 60
        ]

        if not candidates:
            break

        # Prefer a forward continuation close to the intersection
        candidates.sort(
            key=lambda candidate: (
                candidate.transform.location.distance(CENTER)
                + (
                    20 if previous is not None
                    and candidate.road_id == previous.road_id
                    and candidate.lane_id == previous.lane_id
                    and candidate.s < previous.s
                    else 0
                )
            )
        )

        previous = waypoint
        waypoint = candidates[0]

    return route


# =====================================================
# MAIN
# =====================================================

def main():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    MASK_DIR.mkdir(parents=True, exist_ok=True)

    first_image = IMAGE_DIR / f"{START_INDEX:06d}.png"
    first_mask = MASK_DIR / f"{START_INDEX:06d}.png"

    if first_image.exists() or first_mask.exists():
        raise RuntimeError(
            "Image 005191 already exists. "
            "Stopping to prevent overwriting."
        )

    client = carla.Client("localhost", 2000)
    client.set_timeout(20.0)

    world = client.get_world()
    blueprint_library = world.get_blueprint_library()

    original_settings = world.get_settings()

    vehicle = None
    rgb_camera = None
    semantic_camera = None

    walkers = []
    controllers = []
    background_vehicles = []

    tm = None

    rgb_queue = queue.Queue()
    semantic_queue = queue.Queue()

    saved_images = 0
    road_candidate_images = 0
    index = START_INDEX
    tick_count = 0

    try:
        # Synchronous simulation
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        world.apply_settings(settings)

        tm = client.get_trafficmanager(TM_PORT)
        tm.set_synchronous_mode(True)

        # ---------------------------------------------
        # SPAWN EGO VEHICLE NEAR INTERSECTION
        # ---------------------------------------------

        spawn_points = world.get_map().get_spawn_points()

        spawn_points.sort(
            key=lambda point: point.location.distance(CENTER)
        )

        for point in spawn_points:
            if point.location.distance(CENTER) > 35:
                break

            vehicle = world.try_spawn_actor(
                blueprint_library.find("vehicle.tesla.model3"),
                point
            )

            if vehicle is not None:
                break

        if vehicle is None:
            raise RuntimeError(
                "Could not spawn ego vehicle near intersection."
            )

        vehicle.set_autopilot(True, TM_PORT)

        # Generate local route using road waypoints
        local_route = build_local_route(
            world,
            vehicle.get_transform()
        )

        if len(local_route) > 5:
            try:
                tm.set_path(vehicle, local_route)
                print(f"Local vehicle route configured: {len(local_route)} points")
            except Exception as error:
                print("Could not configure local route:", error)
                print("Using normal Traffic Manager autopilot.")

        # ---------------------------------------------
        # BACKGROUND VEHICLES
        # ---------------------------------------------

        background_vehicles = spawn_background_traffic(
            world,
            blueprint_library,
            CENTER,
            TM_PORT
        )

        print(
            f"Background vehicles spawned: "
            f"{len(background_vehicles)}"
        )

        # ---------------------------------------------
        # CAMERA SETUP
        # ---------------------------------------------

        camera_transform = carla.Transform(
            carla.Location(x=1.5, z=2.4)
        )

        rgb_bp = blueprint_library.find("sensor.camera.rgb")
        rgb_bp.set_attribute("image_size_x", str(IMAGE_WIDTH))
        rgb_bp.set_attribute("image_size_y", str(IMAGE_HEIGHT))
        rgb_bp.set_attribute("fov", str(FOV))

        semantic_bp = blueprint_library.find(
            "sensor.camera.semantic_segmentation"
        )
        semantic_bp.set_attribute("image_size_x", str(IMAGE_WIDTH))
        semantic_bp.set_attribute("image_size_y", str(IMAGE_HEIGHT))
        semantic_bp.set_attribute("fov", str(FOV))

        rgb_camera = world.spawn_actor(
            rgb_bp,
            camera_transform,
            attach_to=vehicle
        )

        semantic_camera = world.spawn_actor(
            semantic_bp,
            camera_transform,
            attach_to=vehicle
        )

        rgb_camera.listen(rgb_queue.put)
        semantic_camera.listen(semantic_queue.put)

        world.tick()
        time.sleep(1)

        # ---------------------------------------------
        # SPAWN NATURAL PEDESTRIAN TRAFFIC
        # ---------------------------------------------

        walkers, controllers = spawn_walkers(
            world,
            blueprint_library,
            CENTER
        )

        print(f"Pedestrians successfully spawned: {len(walkers)}")

        if len(walkers) == 0:
            raise RuntimeError("No pedestrians could be spawned.")

        print("\nStarting collection...")
        print(f"First filename: {START_INDEX:06d}.png")
        print(f"Target: {TARGET_IMAGES} images\n")

        last_status = time.time()

        # ---------------------------------------------
        # COLLECTION LOOP
        # ---------------------------------------------

        while saved_images < TARGET_IMAGES:
            frame_id = world.tick()
            tick_count += 1

            if tick_count % CAPTURE_EVERY != 0:
                continue

            rgb_image = get_camera_frame(rgb_queue, frame_id)
            semantic_image = get_camera_frame(
                semantic_queue,
                frame_id
            )

            if rgb_image is None or semantic_image is None:
                continue

            mask, raw_ids = create_mask(semantic_image)

            pedestrian_pixels = np.count_nonzero(raw_ids == 12)

            # Only save meaningful pedestrian observations
            if pedestrian_pixels < MIN_PEDESTRIAN_PIXELS:
                continue

            # Approximate indicator: pedestrian pixels in the
            # lower central camera region. This is NOT a true
            # road-overlap measurement.
            h, w = raw_ids.shape

            lower_center = raw_ids[
                int(h * 0.45):,
                int(w * 0.25):int(w * 0.75)
            ]

            if np.count_nonzero(lower_center == 12) >= 10:
                road_candidate_images += 1

            rgb = np.frombuffer(
                rgb_image.raw_data,
                dtype=np.uint8
            ).reshape((IMAGE_HEIGHT, IMAGE_WIDTH, 4))

            rgb = cv2.cvtColor(
                rgb,
                cv2.COLOR_BGRA2BGR
            )

            filename = f"{index:06d}.png"

            image_path = IMAGE_DIR / filename
            mask_path = MASK_DIR / filename

            if not cv2.imwrite(str(image_path), rgb):
                raise RuntimeError(f"Failed to save {image_path}")

            if not cv2.imwrite(str(mask_path), mask):
                image_path.unlink(missing_ok=True)
                raise RuntimeError(f"Failed to save {mask_path}")

            saved_images += 1
            index += 1

            if time.time() - last_status >= 5:
                print(
                    f"Saved: {saved_images}/{TARGET_IMAGES} | "
                    f"Road-region candidates: {road_candidate_images} | "
                    f"Next index: {index:06d}"
                )

                last_status = time.time()

        print("\nCollection complete.")
        print("Pedestrian images:", saved_images)
        print("Lower-centre pedestrian candidates:", road_candidate_images)

    except KeyboardInterrupt:
        print("\nCollection interrupted by user.")

    finally:
        print("\nCleaning up actors...")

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

        for actor in background_vehicles:
            if actor.is_alive:
                actor.destroy()

        if vehicle is not None and vehicle.is_alive:
            vehicle.destroy()

        if tm is not None:
            tm.set_synchronous_mode(False)

        world.apply_settings(original_settings)

        print("Cleanup complete.")


if __name__ == "__main__":
    main()
