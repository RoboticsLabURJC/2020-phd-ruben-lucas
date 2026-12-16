import numpy as np
import cv2
from collections import deque

class BEVGenerator:
    def __init__(self, config):
        self.width = config.get("width", 1280)
        self.height = config.get("height", 720)
        self.fov = config.get("fov", 80)
        self.camera_height = config.get("height_m", 1.5)
        self.camera_x_offset = config.get("x_offset_m", 2.0)
        self.pitch_deg = config.get("pitch_deg", 5) # 5 degrees DOWN
        
        # BEV parameters
        self.x_range = (-10, 10) # Lateral (meters, Y in Carla)
        self.y_range = (0, 40)   # Longitudinal (meters, X in Carla)
        self.resolution = 0.25    # meters per pixel
        
        self.bev_width = int((self.x_range[1] - self.x_range[0]) / self.resolution)
        self.bev_height = int((self.y_range[1] - self.y_range[0]) / self.resolution)
        
        self.H_i2g = self.compute_ground_homography()
        self.history = deque(maxlen=4)

    def compute_ground_homography(self):
        # 1. Intrinsic Matrix K
        f = self.width / (2 * np.tan(np.deg2rad(self.fov) / 2))
        Cu = self.width / 2.0
        Cv = self.height / 2.0

        # 2. Pick 4 points on the ground in Carla vehicle frame
        # (X_veh, Y_veh) - X is forward, Y is right
        pts_ground = np.array([
            [10, -4], [10, 4], [35, -4], [35, 4]
        ], dtype=np.float32)

        # 3. Project these points to the image
        # Pitch theta (degrees DOWN).
        theta = np.deg2rad(self.pitch_deg)
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        
        pts_img = []
        for x_v, y_v in pts_ground:
            # Transformation from Vehicle to Camera-Aligned frame
            # 1. Translate relative to camera mounting point
            dx = x_v - self.camera_x_offset
            dy = y_v
            dz = -self.camera_height # Ground is at Z=0, Camera at Z=1.5
            
            # 2. Rotate by pitch (looking DOWN rotates the world UP in camera frame)
            # x_c: Forward in camera frame
            # y_c: Right in camera frame
            # z_c: Up in camera frame
            x_c = dx * cos_t - dz * sin_t
            y_c = dy
            z_c = dx * sin_t + dz * cos_t
            
            # 3. Axis swap for CV coordinate system (z-forward, x-right, y-down)
            x_cv = y_c
            y_cv = -z_c
            z_cv = x_c
            
            # 4. Project using pinhole model
            u = f * x_cv / z_cv + Cu
            v = f * y_cv / z_cv + Cv
            pts_img.append([u, v])
            
        pts_img = np.array(pts_img, dtype=np.float32)

        # 4. Map these same ground points to BEV grid coordinates
        # u_bev corresponds to Y_veh (lateral)
        # v_bev corresponds to X_veh (longitudinal)
        pts_bev = []
        for x_v, y_v in pts_ground:
            u_b = (y_v - self.x_range[0]) / self.resolution
            v_b = self.bev_height - (x_v - self.y_range[0]) / self.resolution
            pts_bev.append([u_b, v_b])
            
        pts_bev = np.array(pts_bev, dtype=np.float32)

        # 5. Compute Homography from Image to BEV
        H = cv2.getPerspectiveTransform(pts_img, pts_bev)
        return H

    def generate_bev(self, lane_mask, drivable_mask):
        # Ensure masks are 0-255
        if lane_mask.max() == 1:
            lane_mask = (lane_mask * 255).astype(np.uint8)
        if drivable_mask.max() == 1:
            drivable_mask = (drivable_mask * 255).astype(np.uint8)

        # Warp masks to BEV
        bev_lane = cv2.warpPerspective(lane_mask, self.H_i2g, (self.bev_width, self.bev_height))
        bev_drivable = cv2.warpPerspective(drivable_mask, self.H_i2g, (self.bev_width, self.bev_height))
        
        # Binarize
        _, bev_lane = cv2.threshold(bev_lane, 1, 255, cv2.THRESH_BINARY)
        _, bev_drivable = cv2.threshold(bev_drivable, 1, 255, cv2.THRESH_BINARY)
        
        # Channel 2: Obstacles (zeros)
        bev_obstacles = np.zeros((self.bev_height, self.bev_width), dtype=np.uint8)
        
        # Channel 3: Ego vehicle
        bev_ego = np.zeros((self.bev_height, self.bev_width), dtype=np.uint8)
        # Ego at (0, 0) in vehicle frame
        u_ego = int((0 - self.x_range[0]) / self.resolution)
        v_ego = self.bev_height - int((0 - self.y_range[0]) / self.resolution) - 1
        
        # Draw a small rectangle for ego (e.g. 4.5m x 2m)
        cv2.rectangle(bev_ego, (u_ego - 4, v_ego - 9), (u_ego + 4, v_ego + 9), 255, -1)
        
        # Stack channels
        bev = np.stack([
            bev_drivable,
            bev_lane,
            bev_obstacles,
            bev_ego
        ], axis=0).astype(np.uint8)
        
        return bev

    def update_history(self, bev):
        self.history.append(bev)
        
        # If history not full, repeat newest frame
        while len(self.history) < 4:
            self.history.append(bev)
            
        # Concatenate along channel dimension: (16, 160, 80)
        obs = np.concatenate(list(self.history), axis=0)
        return obs
