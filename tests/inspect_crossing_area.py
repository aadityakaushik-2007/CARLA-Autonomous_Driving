
import carla
import time

client = carla.Client("localhost", 2000)
client.set_timeout(20.0)

world = client.get_world()
spectator = world.get_spectator()

# Candidate area
center = carla.Location(x=65, y=13, z=0)

# Look down at the area from above
spectator.set_transform(
    carla.Transform(
        carla.Location(x=65, y=13, z=55),
        carla.Rotation(pitch=-90, yaw=0, roll=0)
    )
)

print("Spectator positioned above candidate area.")
print("Inspect the road and sidewalks in CARLA.")
print("Press Ctrl+C when finished.")

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print("Inspection finished.")
