import carla
import queue
import sys
import os
import numpy as np
import cv2
import json

def project_to_2d(location, intrinsic, extrinsic):
    """Projects a 3D carla.Location to 2D pixel coordinates."""
    # 1. Transform to camera space
    # Extrinsic is the camera transform. We need its inverse.
    # But CARLA gives us the world transform. 
    # Let's use the matrix math.
    
    # [x, y, z, 1] in world space
    p = np.array([location.x, location.y, location.z, 1.0]).reshape(4, 1)
    
    # Camera transform matrix
    world_2_camera = np.array(extrinsic.get_inverse_matrix())
    
    # Point in camera space
    p_camera = np.dot(world_2_camera, p)
    
    # CARLA camera coordinate system: X forward, Y right, Z up
    # We need: X right, Y down, Z forward for standard projection
    p_ros = np.array([p_camera[1, 0], -p_camera[2, 0], p_camera[0, 0]])
    
    # 2. Project to 2D
    if p_ros[2] <= 0: # Behind camera
        return None
        
    p_2d = np.dot(intrinsic, p_ros)
    p_2d /= p_2d[2]
    
    return (int(p_2d[0]), int(p_2d[1]))

if len(sys.argv) < 3:
    print("Usage: python3 take_bev.py <metrics_dir> <filename> [dots_json_path]")
    sys.exit(1)

metrics_dir = sys.argv[1]
filename = sys.argv[2]
dots_json_path = sys.argv[3] if len(sys.argv) > 3 else None
save_path = os.path.join(metrics_dir, filename)

try:
    os.makedirs(metrics_dir, exist_ok=True)
    
    # Connect to CARLA
    carla_port = int(os.environ.get('CARLA_PORT', 2000))
    client = carla.Client('localhost', carla_port)
    client.set_timeout(10.0)
    world = client.get_world()
    
    # Setup Camera
    bp_lib = world.get_blueprint_library()
    camera_bp = bp_lib.find('sensor.camera.rgb')
    img_w = 1920
    img_h = 1080
    fov = 110.0
    camera_bp.set_attribute('image_size_x', str(img_w))
    camera_bp.set_attribute('image_size_y', str(img_h))
    camera_bp.set_attribute('fov', str(fov))
    
    # Get BEV Transform (Center of town, 500m up)
    # Try to find existing spectator first to match perspective
    spectator = world.get_spectator()
    transform = spectator.get_transform()
    # Ensure it is high enough
    if transform.location.z < 100:
        transform.location.z = 500.0
        transform.rotation.pitch = -90.0
        transform.rotation.yaw = 0.0
        transform.rotation.roll = 0.0
    
    # Spawn and Capture
    camera = world.spawn_actor(camera_bp, transform)
    image_queue = queue.Queue()
    camera.listen(image_queue.put)
    
    settings = world.get_settings()
    image = None
    
    # In synchronous mode, CARLA waits for a tick to render. Since this script
    # blocks the main tick loop, we must tick the world ourselves here.
    for _ in range(3):
        if settings.synchronous_mode:
            world.tick()
        try:
            image = image_queue.get(timeout=10.0)
            if image is not None:
                break
        except queue.Empty:
            continue
            
    if image is None:
        raise RuntimeError("Timed out waiting for camera frame after 3 ticks.")
    
    # Convert CARLA image to OpenCV BGR
    array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
    array = np.reshape(array, (image.height, image.width, 4))
    img_bgr = array[:, :, :3].copy()
    
    # Paint dots if requested
    if dots_json_path and os.path.exists(dots_json_path):
        with open(dots_json_path, 'r') as f:
            dots_data = json.load(f)
            
        # Intrinsic matrix
        focal = img_w / (2.0 * np.tan(fov * np.pi / 360.0))
        K = np.identity(3)
        K[0, 0] = K[1, 1] = focal
        K[0, 2] = img_w / 2.0
        K[1, 2] = img_h / 2.0
        
        extrinsic = transform
        
        for dot in dots_data:
            loc = carla.Location(x=dot['x'], y=dot['y'], z=dot['z'])
            color = (0, 255, 0) if dot['correct'] else (0, 0, 255) # BGR
            
            pixel = project_to_2d(loc, K, extrinsic)
            if pixel and 0 <= pixel[0] < img_w and 0 <= pixel[1] < img_h:
                cv2.circle(img_bgr, pixel, 4, color, -1)

    cv2.imwrite(save_path, img_bgr)
    
    camera.stop()
    camera.destroy()
    print(f"Successfully saved {save_path}")
    
except Exception as e:
    print(f"Error saving BEV: {e}")
    import traceback
    traceback.print_exc()
