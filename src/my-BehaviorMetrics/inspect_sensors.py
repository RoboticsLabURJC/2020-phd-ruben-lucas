import carla
import os

def main():
    carla_port = int(os.environ.get('CARLA_PORT', 2000))
    client = carla.Client('localhost', carla_port)
    client.set_timeout(10.0)
    world = client.get_world()
    
    print("Listing sensors attached to ego_vehicle:")
    ego_vehicle = None
    for v in world.get_actors().filter('vehicle.*'):
        if v.attributes.get('role_name') == 'ego_vehicle' or len(world.get_actors().filter('vehicle.*')) == 1:
            ego_vehicle = v
            break
            
    if not ego_vehicle:
        print("Ego vehicle not found.")
        return
        
    for actor in world.get_actors():
        if actor.parent and actor.parent.id == ego_vehicle.id:
            role_name = actor.attributes.get('role_name', 'None')
            print(f"Actor ID: {actor.id}, Type: {actor.type_id}, Role: {role_name}")
            print(f"  Transform: {actor.get_transform()}")
            # print(f"  Attributes: {actor.attributes}")

if __name__ == '__main__':
    main()
