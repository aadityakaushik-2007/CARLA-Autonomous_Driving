
import carla
import random
import time

client = carla.Client("localhost", 2000)
client.set_timeout(20.0)

world = client.get_world()

# Our selected intersection
CENTER = carla.Location(x=65, y=13, z=0)

# Collect navigation points near the intersection
locations = []

for _ in range(10000):
    loc = world.get_random_location_from_navigation()

    if loc is None:
        continue

    if loc.distance(CENTER) <= 45:
        locations.append(loc)

print("Navigation points near intersection:", len(locations))

# Draw navigation points in the CARLA world
for loc in locations:
    world.debug.draw_point(
        loc + carla.Location(z=0.3),
        size=0.12,
        color=carla.Color(0, 255, 0),
        life_time=60
    )

# Draw the candidate centre
world.debug.draw_string(
    CENTER + carla.Location(z=2),
    "PEDESTRIAN AREA",
    draw_shadow=True,
    color=carla.Color(255, 0, 0),
    life_time=60
)

# Print a sample of locations
print("\nSample navigation points:")

for loc in random.sample(
    locations,
    min(40, len(locations))
):
    print(
        f"x={loc.x:.2f}, "
        f"y={loc.y:.2f}, "
        f"z={loc.z:.2f}"
    )

print("\nGreen dots represent pedestrian navigation locations.")
print("Inspect the intersection for 60 seconds.")

time.sleep(60)
