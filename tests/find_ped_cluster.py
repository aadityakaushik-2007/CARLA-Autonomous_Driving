
import carla
import random
import math
from collections import Counter

client = carla.Client("localhost", 2000)
client.set_timeout(20.0)

world = client.get_world()
carla_map = world.get_map()

# Collect navigation locations
locations = []

for _ in range(5000):
    location = world.get_random_location_from_navigation()

    if location is not None:
        locations.append(location)

print("Navigation points collected:", len(locations))

# Find areas with the most nearby navigation points
RADIUS = 20.0
best_location = None
best_count = 0

for candidate in random.sample(
    locations,
    min(300, len(locations))
):
    nearby = [
        loc for loc in locations
        if candidate.distance(loc) <= RADIUS
    ]

    if len(nearby) > best_count:
        best_count = len(nearby)
        best_location = candidate

print("\nDensest navigation cluster:")
print("Location:", best_location)
print("Points within 20m:", best_count)

# Find vehicle spawn points near the cluster
spawn_points = carla_map.get_spawn_points()

nearby_spawns = sorted(
    [
        (spawn, spawn.location.distance(best_location))
        for spawn in spawn_points
        if spawn.location.distance(best_location) < 60
    ],
    key=lambda item: item[1]
)

print("\nNearby vehicle spawn points:")

for spawn, distance in nearby_spawns[:10]:
    print(
        f"Distance: {distance:.1f}m | "
        f"Location: {spawn.location} | "
        f"Rotation: {spawn.rotation}"
    )
