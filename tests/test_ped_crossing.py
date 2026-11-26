
import carla
import random
import time
import math

client = carla.Client("localhost", 2000)
client.set_timeout(20.0)

world = client.get_world()
blueprints = world.get_blueprint_library()

# Candidate intersection centre
CENTER = carla.Location(x=65, y=13, z=0)

# IMPORTANT:
# Set this after inspecting the coordinate orientation.
# This example moves walkers along the Y axis.
CROSSING_DIRECTION = carla.Vector3D(0, 1, 0)

NUM_WALKERS = 4
SPAWN_RADIUS = 30
WALK_SPEED = 1.4

walkers = []

try:
    # Find nearby pedestrian navigation locations
    locations = []

    for _ in range(5000):
        loc = world.get_random_location_from_navigation()

        if loc is not None and loc.distance(CENTER) < SPAWN_RADIUS:
            locations.append(loc)

    if len(locations) < NUM_WALKERS:
        raise RuntimeError("Not enough nearby navigation locations.")

    random.shuffle(locations)

    walker_blueprints = blueprints.filter("walker.pedestrian.*")

    # Spawn four walkers
    for loc in locations:
        if len(walkers) >= NUM_WALKERS:
            break

        blueprint = random.choice(walker_blueprints)

        if blueprint.has_attribute("is_invincible"):
            blueprint.set_attribute("is_invincible", "false")

        walker = world.try_spawn_actor(
            blueprint,
            carla.Transform(loc)
        )

        if walker is not None:
            walkers.append(walker)

    print(f"Spawned {len(walkers)} walkers.")

    # Move walkers using direct WalkerControl
    for walker in walkers:
        walker.apply_control(
            carla.WalkerControl(
                direction=CROSSING_DIRECTION,
                speed=WALK_SPEED,
                jump=False
            )
        )

    print("Walkers are moving. Inspect their direction and animation.")
    print("Press Ctrl+C to stop.")

    while True:
        time.sleep(1)

except KeyboardInterrupt:
    print("\nStopping test.")

finally:
    for walker in walkers:
        if walker.is_alive:
            walker.destroy()

    print("Walkers cleaned up.")
