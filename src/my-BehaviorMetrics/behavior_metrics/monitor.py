import carla
import time

def monitor_vehicle():
    client = carla.Client("localhost", 2000)
    client.set_timeout(2.0)
    world = client.get_world()
    
    print("Waiting for ego_vehicle...")
    vehicle = None
    while vehicle is None:
        for v in world.get_actors().filter('vehicle.*'):
            if v.attributes.get('role_name') == 'ego_vehicle':
                vehicle = v
                break
        time.sleep(0.1)
        
    print(f"Found ego_vehicle (ID: {vehicle.id}). Monitoring...")
    
    while True:
        try:
            if not vehicle.is_alive:
                print(f"[{time.time()}] VEHICLE IS DEAD!")
                break
                
            loc = vehicle.get_location()
            print(f"[{time.time()}] Location: x={loc.x:.2f}, y={loc.y:.2f}, z={loc.z:.2f}")
            time.sleep(0.2)
        except Exception as e:
            print(f"[{time.time()}] Exception checking vehicle: {e}")
            break

if __name__ == "__main__":
    monitor_vehicle()