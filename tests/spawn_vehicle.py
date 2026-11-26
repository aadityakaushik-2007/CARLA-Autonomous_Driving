
import carla
import time

# Connect to CARLA
client = carla.Client("localhost", 2000)
client.set_timeout(10.0)

world = client.get_world()

# Get the blueprint library
blueprint_library = world.get_blueprint_library()

# Select a Tesla Model 3
vehicle_bp = blueprint_library.find("vehicle.tesla.model3")

# Get a spawn location
spawn_points = world.get_map().get_spawn_points()

# Spawn the vehicle
vehicle = world.try_spawn_actor(
    vehicle_bp,
    spawn_points[0]
)

if vehicle is None:
    print("Vehicle spawn failed!")
    exit()

print("Vehicle spawned:", vehicle.type_id)

# Enable autopilot
vehicle.set_autopilot(True)

print("Autopilot enabled!")

try:
    while True:
        time.sleep(1)

except KeyboardInterrupt:
    print("\nStopping vehicle...")

finally:
    vehicle.destroy()
    print("Vehicle destroyed.")
