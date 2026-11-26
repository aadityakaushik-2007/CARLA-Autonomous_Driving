
import carla
import random

client = carla.Client("localhost", 2000)
client.set_timeout(20.0)

world = client.get_world()
carla_map = world.get_map()

print("Map:", carla_map.name)

spawn_points = carla_map.get_spawn_points()
print("Vehicle spawn points:", len(spawn_points))

traffic_lights = world.get_actors().filter("traffic.traffic_light")
print("Traffic lights:", len(traffic_lights))

blueprints = world.get_blueprint_library().filter(
    "walker.pedestrian.*"
)
print("Walker blueprints:", len(blueprints))

print("\nTesting pedestrian navigation mesh...")

locations = []

for _ in range(500):
    location = world.get_random_location_from_navigation()

    if location is not None:
        locations.append(location)

print("Valid navigation locations found:", len(locations))

if locations:
    print("\nSample navigation locations:")

    for location in random.sample(
        locations,
        min(10, len(locations))
    ):
        print(
            f"x={location.x:.2f}, "
            f"y={location.y:.2f}, "
            f"z={location.z:.2f}"
        )
