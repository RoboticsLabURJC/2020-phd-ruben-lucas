import numpy as np

class CarlaObservationBuilder:
    """
    A unified class to construct the observation state vector for Reinforcement Learning.
    By keeping this logic here, both the training environment (RL-Studio) and the
    inference engine (my-BehaviorMetrics) are guaranteed to use identical inputs.
    """
    
    NON_DETECTED = -1

    @classmethod
    def normalize_centers(cls, centers, cam_w, cam_h, num_points):
        centers = np.array(centers)

        if len(centers) == 0:
            x_centers = np.full(num_points, cls.NON_DETECTED, dtype=float)
            y_centers = np.full(num_points, cls.NON_DETECTED, dtype=float)
        else:
            x_centers = centers[:, 0].astype(float)
            y_centers = centers[:, 1].astype(float)

        x_mask = (x_centers != cls.NON_DETECTED) & (x_centers != 0)
        y_mask = (y_centers != cls.NON_DETECTED) & (y_centers != 0)

        x_centers_normalized = x_centers.copy()
        x_centers_normalized[x_mask] = x_centers_normalized[x_mask] / cam_w

        y_centers_normalized = y_centers.copy()
        y_centers_normalized[y_mask] = y_centers_normalized[y_mask] / cam_h

        x_centers_normalized = x_centers_normalized.tolist()
        y_centers_normalized = y_centers_normalized.tolist()

        states = x_centers_normalized + y_centers_normalized # Returns a list
        return states, x_centers_normalized, y_centers_normalized

    @classmethod
    def normalize_centers_s2r(cls, centers, cam_w, cam_h, num_points, 
                              force_centered_centers=False, smooth_output=False, 
                              prev_x_centers=None, return_prev_centers=False):
        """
        S2R-enhanced lane center normalization with anomaly filtering and hood anchor guards.
        Shared between RL-Studio (training) and BehaviorMetrics (evaluation/inference).
        """
        centers = np.array(centers)

        if len(centers) == 0:
            x_centers = np.full(num_points, cls.NON_DETECTED, dtype=float)
            y_centers = np.full(num_points, cls.NON_DETECTED, dtype=float)
        else:
            x_centers = centers[:, 0].astype(float)
            y_centers = centers[:, 1].astype(float)

        # --- SIMPLE GATED FRAME-LEVEL FILTER (Bypasses filtering unless a clear shift/anomaly is detected) ---
        if smooth_output and prev_x_centers is not None:
            prev_arr = np.array(prev_x_centers, dtype=float)
            valid_mask = (x_centers != cls.NON_DETECTED) & (x_centers != 0) & \
                         (prev_arr != cls.NON_DETECTED) & (prev_arr != 0)
            if np.sum(valid_mask) > 0:
                mean_shift = np.mean(np.abs(x_centers[valid_mask] - prev_arr[valid_mask]))
                if mean_shift > 45.0:
                    x_centers = 0.90 * prev_arr + 0.10 * x_centers

        new_prev_x_centers = None
        if np.sum((x_centers != cls.NON_DETECTED) & (x_centers != 0)) > 0:
            new_prev_x_centers = x_centers.copy()
        elif prev_x_centers is not None:
            new_prev_x_centers = np.array(prev_x_centers, dtype=float).copy()

        # --- SAFETY ANCHOR: Force-centered lower points if enabled ---
        if force_centered_centers:
            center_x = cam_w / 2.0
            for idx in [8, 9]:
                if idx < len(x_centers):
                    if x_centers[idx] != cls.NON_DETECTED and x_centers[idx] != 0:
                        dist_from_center = abs(x_centers[idx] - center_x)
                        if dist_from_center > 120.0:
                            x_centers[idx] = center_x

        # Protect NON_DETECTED (-1) and pure 0 flags from being mathematically normalized
        x_mask = (x_centers != cls.NON_DETECTED) & (x_centers != 0)
        y_mask = (y_centers != cls.NON_DETECTED) & (y_centers != 0)

        x_centers_normalized = x_centers.copy()
        x_centers_normalized[x_mask] = x_centers_normalized[x_mask] / cam_w

        y_centers_normalized = y_centers.copy()
        y_centers_normalized[y_mask] = y_centers_normalized[y_mask] / cam_h

        x_centers_normalized = x_centers_normalized.tolist()
        y_centers_normalized = y_centers_normalized.tolist()

        states = x_centers_normalized + y_centers_normalized
        if return_prev_centers:
            return states, x_centers_normalized, y_centers_normalized, new_prev_x_centers
        return states, x_centers_normalized, y_centers_normalized

    @classmethod
    def calculate_v_goal(self, cumulative_angle, center_distance, deviated_points, current_v, unused):
        # --- Hybrid Strategy: "Fast on Straights, Robust on Curves" ---

        # 1️⃣ CURVATURE: Increase base speed to 32m/s (~115km/h) but apply much steeper curvature drops
        curvature_threshold = 0.4  # Relaxed from 0.3 to ignore higher centerline-based perspective jitter on straights
        effective_angle = max(0, cumulative_angle - curvature_threshold)
        curvature_penalty = 35.0 * effective_angle  # Increased from 25.0 for steeper curve drops

        # 3️⃣ LATERAL ERROR: Distance-based penalty (Direct from GT logic)
        dist_penalty = abs(center_distance) * 10.0

        # 4️⃣ COMBINE & CLIP
        # Base speed raised to 32.0 m/s so that even with standard straight-line noise penalties, the target stays around 80-90 km/h
        # Minimum floor decreased to 4.0 m/s (~14.4 km/h) for highly safe curve cornering
        v_goal = 30.0 - curvature_penalty - dist_penalty
        v_goal = np.clip(v_goal, 4.0, 32.0)

        # if self.step_count % 20 == 0:
        #     print(f"--- Hybrid V_GOAL Monitor ---")
        #     print(f"Curvature Penalty: {curvature_penalty:.2f} (Angle: {cumulative_angle:.2f})")
        #     print(f"Deviation Penalty: {deviation_penalty:.2f} (Points: {deviated_points})")
        #     print(f"Distance Penalty:  {dist_penalty:.2f} (Dist: {center_distance:.2f})")
        #     print(f"Final V_GOAL:      {v_goal:.2f}")

        return v_goal

    @classmethod
    def build_state(cls, centers, cam_w, cam_h, num_points, 
                    mean_curvature, speed, w_angle, previous_action):
        """
        Full orchestration to build the exact state array consumed by model.predict()
        """
        states, x_centers_normalized, y_normalized = cls.normalize_centers(centers, cam_w, cam_h, num_points)
        
        x_normalized = np.array(x_centers_normalized)
        deviated_points = np.sum(np.abs(x_normalized - 0.5) > 0.1)
        
        v_goal = cls.calculate_v_goal(mean_curvature, deviated_points, num_points)
        
        # Assemble the final vector (following the FollowLaneEnv appending logic)
        states.append(speed / 25.0)
        states.append(v_goal / 25.0)
        states.append(w_angle)
        states.append(previous_action[0])
        states.append(previous_action[1])
        
        return states, v_goal

