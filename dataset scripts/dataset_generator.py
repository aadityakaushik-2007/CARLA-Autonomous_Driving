
import carla
import queue
import random
import time
import math
import numpy as np
import cv2

from pathlib import Path

# =====================================================
# CONFIGURATION
# =====================================================

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
IMAGE_FOV = 90

TARGET_IMAGES = 5000

SIMULATION_DELTA = 0.05

# Capture after travelling this distance
CAPTURE_DISTANCE = 2.0

# Capture occasionally if the car remains stationary
STATIONARY_CAPTURE_TIME = 3.0
STATIONARY_SPEED_LIMIT = 0.1

NUM_VEHICLES = 35
NUM_WALKERS = 15

TM_PORT = 8000

OUTPUT_DIR = Path("dataset")
IMAGE_DIR = OUTPUT_DIR / "images"
MASK_DIR = OUTPUT_DIR / "masks"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)
MASK_DIR.mkdir(parents=True, exist_ok=True)

# 0 = Other
# 1 = Road
# 2 = Sidewalk
# 3 = Traffic
# 4 = Pedestrian
# 5 = Road line
# 6 = Traffic light

CLASS_MAP = np.zeros(256, dtype=np.uint8)

CLASS_MAP[1] = 1
CLASS_MAP[2] = 2

# All road vehicles grouped together
CLASS_MAP[[14, 15, 16, 18, 19]] = 3

CLASS_MAP[12] = 4
CLASS_MAP[24] = 5
CLASS_MAP[7] = 6

# =====================================================
# SENSOR QUEUES
# =====================================================

rgb_queue = queue.Queue()
seg_queue = queue.Queue()


def get_frame(sensor_queue, target_frame):

    while True:

        data = sensor_queue.get(timeout=10.0)

        if data.frame == target_frame:
            return data

        if data.frame > target_frame:
            raise RuntimeError(
                f"Missed frame {target_frame}; "
                f"received {data.frame}"
            )


# =====================================================
# SPAWN BACKGROUND VEHICLES
# =====================================================

def spawn_vehicles(world, blueprints, traffic_manager, ego):

    vehicle_blueprints = blueprints.filter("vehicle.*")

    spawn_points = world.get_map().get_spawn_points()
    random.shuffle(spawn_points)

    vehicles = []

    for spawn_point in spawn_points:

        if len(vehicles) >= NUM_VEHICLES:
            break

        bp = random.choice(vehicle_blueprints)

        if bp.has_attribute("number_of_wheels"):
            wheels = int(
                bp.get_attribute("number_of_wheels")
            )

            if wheels != 4:
                continue

        vehicle = world.try_spawn_actor(bp, spawn_point)

        if vehicle is not None and vehicle.id != ego.id:

            vehicle.set_autopilot(True, TM_PORT)
            vehicles.append(vehicle)

    print(f"Spawned {len(vehicles)} background vehicles.")

    return vehicles


# =====================================================
# SPAWN PEDESTRIANS
# =====================================================

def spawn_walkers(world, blueprints):

    walker_blueprints = blueprints.filter(
        "walker.pedestrian.*"
    )

    controller_bp = blueprints.find(
        "controller.ai.walker"
    )

    walkers = []
    controllers = []

    attempts = 0
    max_attempts = NUM_WALKERS * 10

    while len(walkers) < NUM_WALKERS and attempts < max_attempts:

        attempts += 1

        location = world.get_random_location_from_navigation()

        if location is None:
            continue

        walker_bp = random.choice(walker_blueprints)

        if walker_bp.has_attribute("is_invincible"):
            walker_bp.set_attribute("is_invincible", "true")

        transform = carla.Transform(location)

        walker = world.try_spawn_actor(
            walker_bp,
            transform
        )

        if walker is None:
            continue

        controller = world.try_spawn_actor(
            controller_bp,
            carla.Transform(),
            attach_to=walker
        )

        if controller is None:
            walker.destroy()
            continue

        walkers.append(walker)
        controllers.append(controller)

    # Advance simulation before starting walker controllers
    world.tick()

    for controller in controllers:

        controller.start()
        controller.set_max_speed(
            random.uniform(1.0, 2.0)
        )

        destination = world.get_random_location_from_navigation()

        if destination is not None:
            controller.go_to_location(destination)

    print(f"Spawned {len(walkers)} pedestrians.")

    return walkers, controllers


# =====================================================
# IMAGE CONVERSION
# =====================================================

def convert_rgb(image):

    array = np.frombuffer(
        image.raw_data,
        dtype=np.uint8
    )

    array = array.reshape(
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        4
    )

    # BGRA -> BGR
    return array[:, :, :3]


def convert_mask(image):

    array = np.frombuffer(
        image.raw_data,
        dtype=np.uint8
    )

    array = array.reshape(
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        4
    )

    # CARLA semantic ID is encoded in the red channel
    raw_labels = array[:, :, 2]

    return CLASS_MAP[raw_labels]


# =====================================================
# MAIN
# =====================================================

client = carla.Client("localhost", 2000)
client.set_timeout(20.0)

world = client.get_world()

traffic_manager = client.get_trafficmanager(TM_PORT)

original_settings = world.get_settings()

vehicle = None
rgb_camera = None
seg_camera = None

background_vehicles = []
walkers = []
controllers = []

try:

    # -------------------------------------------------
    # Enable synchronous simulation
    # -------------------------------------------------

    settings = world.get_settings()

    settings.synchronous_mode = True
    settings.fixed_delta_seconds = SIMULATION_DELTA

    world.apply_settings(settings)

    traffic_manager.set_synchronous_mode(True)

    # Allow some pedestrians to cross roads
    world.set_pedestrians_cross_factor(0.2)

    # -------------------------------------------------
    # Spawn ego vehicle
    # -------------------------------------------------

    blueprints = world.get_blueprint_library()

    vehicle_bp = blueprints.find(
        "vehicle.tesla.model3"
    )

    spawn_points = world.get_map().get_spawn_points()
    random.shuffle(spawn_points)

    for spawn_point in spawn_points:

        vehicle = world.try_spawn_actor(
            vehicle_bp,
            spawn_point
        )

        if vehicle is not None:
            break

    if vehicle is None:
        raise RuntimeError("Could not spawn ego vehicle.")

    print("Ego vehicle spawned.")

    # -------------------------------------------------
    # Spawn background traffic
    # -------------------------------------------------

    background_vehicles = spawn_vehicles(
        world,
        blueprints,
        traffic_manager,
        vehicle
    )

    # -------------------------------------------------
    # Spawn pedestrians
    # -------------------------------------------------

    walkers, controllers = spawn_walkers(
        world,
        blueprints
    )

    # -------------------------------------------------
    # Attach cameras
    # -------------------------------------------------

    camera_transform = carla.Transform(
        carla.Location(x=1.5, y=0, z=1.4)
    )

    rgb_bp = blueprints.find("sensor.camera.rgb")

    seg_bp = blueprints.find(
        "sensor.camera.semantic_segmentation"
    )

    for bp in [rgb_bp, seg_bp]:

        bp.set_attribute(
            "image_size_x", str(IMAGE_WIDTH)
        )

        bp.set_attribute(
            "image_size_y", str(IMAGE_HEIGHT)
        )

        bp.set_attribute("fov", str(IMAGE_FOV))

    rgb_camera = world.spawn_actor(
        rgb_bp,
        camera_transform,
        attach_to=vehicle
    )

    seg_camera = world.spawn_actor(
        seg_bp,
        camera_transform,
        attach_to=vehicle
    )

    rgb_camera.listen(rgb_queue.put)
    seg_camera.listen(seg_queue.put)

    # -------------------------------------------------
    # Start ego autopilot
    # -------------------------------------------------

    vehicle.set_autopilot(True, TM_PORT)

    traffic_manager.set_global_distance_to_leading_vehicle(
        2.5
    )

    print("\nDataset collection started.")
    print(f"Target: {TARGET_IMAGES} image pairs")
    print(f"Capture distance: {CAPTURE_DISTANCE} metres")

    # -------------------------------------------------
    # Dataset collection
    # -------------------------------------------------

    sample_count = 0

    last_saved_location = vehicle.get_location()

    stationary_time = 0.0

    start_time = time.time()

    last_report_time = start_time

    while sample_count < TARGET_IMAGES:

        # Advance simulation by one frame
        frame_id = world.tick()

        # Retrieve corresponding sensor frames
        rgb_data = get_frame(rgb_queue, frame_id)

        seg_data = get_frame(seg_queue, frame_id)

        # Current vehicle position
        current_location = vehicle.get_location()

        distance = current_location.distance(
            last_saved_location
        )

        # Calculate vehicle speed
        velocity = vehicle.get_velocity()

        speed = math.sqrt(
            velocity.x ** 2 +
            velocity.y ** 2 +
            velocity.z ** 2
        )

        # Track stationary time
        if speed < STATIONARY_SPEED_LIMIT:
            stationary_time += SIMULATION_DELTA
        else:
            stationary_time = 0.0

        # Decide whether to save this frame
        should_capture = (
            sample_count == 0
            or distance >= CAPTURE_DISTANCE
            or stationary_time >= STATIONARY_CAPTURE_TIME
        )

        if should_capture:

            rgb_image = convert_rgb(rgb_data)

            mask = convert_mask(seg_data)

            filename = f"{sample_count:06d}.png"

            # Save RGB image
            cv2.imwrite(
                str(IMAGE_DIR / filename),
                rgb_image
            )

            # Save integer class-ID mask
            cv2.imwrite(
                str(MASK_DIR / filename),
                mask
            )

            sample_count += 1

            last_saved_location = current_location

            stationary_time = 0.0

            # Progress report
            if sample_count % 100 == 0:

                elapsed = time.time() - start_time

                print(
                    f"Captured {sample_count}/{TARGET_IMAGES} "
                    f"| Elapsed: {elapsed / 60:.1f} min "
                    f"| Speed: {speed * 3.6:.1f} km/h"
                )

        # Periodic status report
        now = time.time()

        if now - last_report_time >= 30:

            print(
                f"Progress: {sample_count}/{TARGET_IMAGES} "
                f"| Vehicle speed: {speed * 3.6:.1f} km/h"
            )

            last_report_time = now

    print("\nDataset collection completed!")
    print(f"Total image pairs: {sample_count}")

except KeyboardInterrupt:

    print("\nCollection interrupted by user.")

finally:

    print("\nCleaning up CARLA actors...")

    if rgb_camera is not None:
        rgb_camera.stop()
        rgb_camera.destroy()

    if seg_camera is not None:
        seg_camera.stop()
        seg_camera.destroy()

    for controller in controllers:
        controller.stop()
        controller.destroy()

    for walker in walkers:
        walker.destroy()

    for background_vehicle in background_vehicles:
        background_vehicle.destroy()

    if vehicle is not None:
        vehicle.destroy()

    # Restore original simulator configuration
    traffic_manager.set_synchronous_mode(False)

    world.apply_settings(original_settings)

    print("Cleanup complete.")
