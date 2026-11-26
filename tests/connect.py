
import carla

client = carla.Client("localhost", 2000)
client.set_timeout(10.0)

print("Connected to CARLA!")

world = client.get_world()

print("Current map:", world.get_map().name)
print("Number of actors:", len(world.get_actors()))
