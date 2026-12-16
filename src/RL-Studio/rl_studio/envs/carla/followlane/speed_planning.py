import numpy as np

def calculate_mask_drift(mask):
    """
    Measures the lateral drift between the look-ahead horizon (top of the image)
    and the base region (bottom of the image) in a binary segmentation mask.
    Returns a normalized value between 0.0 (straight) and 1.0 (maximum curvature).
    """
    if mask is None or np.sum(mask) == 0:
        return 0.0

    if len(mask.shape) == 3:
        mask = mask[:, :, 0]

    H, W = mask.shape[:2]

    # Define vertical horizontal bands (slices)
    # Look-ahead slice represents the upcoming road far ahead
    lookahead_top = int(0.35 * H)
    lookahead_bottom = int(0.50 * H)

    # Base slice represents the immediate stable road in the mid-range (ignoring bottom hood noise)
    base_top = int(0.55 * H)
    base_bottom = int(0.70 * H)

    # Extract slices and locate active (white) pixels
    lookahead_slice = mask[lookahead_top:lookahead_bottom, :]
    base_slice = mask[base_top:base_bottom, :]

    la_y, la_x = np.where(lookahead_slice > 0)
    ba_y, ba_x = np.where(base_slice > 0)

    if len(la_x) == 0 or len(ba_x) == 0:
        return 0.0

    # Calculate horizontal mean (centroid) for both zones
    la_centroid = np.mean(la_x)
    ba_centroid = np.mean(ba_x)

    # Normalized lateral drift relative to image width
    return abs(la_centroid - ba_centroid) / W

def calculate_v_goal_extreme_conservative(cumulative_angle, center_distance, deviated_points, current_v, ll_segment=None, da_seg=None, show_telemetry=False, town_name=None):
    """
    0508_extreme_conservative:
    Analyzes raw pixel coordinates of the Lane Lines and Drivable Area masks, combined
    with waypoint-fitting center geometry, to calculate a unified Curvature Index (CI).
    CI maps linearly to precise velocity goals requested by the user:
    - Straight segments: maximum allowed town speed (50 or 90 km/h).
    - Slight curves: Target of ~40 km/h.
    - Abrupt/Severe curves: Target of ~15 km/h.
    """
    # 1. Determine active base speed per town (Highway towns are set to 90 km/h, city/tight towns are capped at 50 km/h)
    max_town_speed = 50.0  # Default limit for low-speed towns (Town01, Town03, etc.)
    if town_name is not None:
        town_lower = str(town_name).lower()
        if "town04" in town_lower or "town10" in town_lower:
            max_town_speed = 90.0

    # 2. Compute visual drift from both drivable area and lane line masks
    da_drift = calculate_mask_drift(da_seg)
    ll_drift = calculate_mask_drift(ll_segment)
    max_visual_drift = max(da_drift, ll_drift)

    # 3. Calculate unified Curvature Index (CI) blending both modalities
    curvature_index = (0.5 * cumulative_angle) + (1.0 * max_visual_drift)

    # 4. Map Curvature Index directly to target speed (km/h) via piece-wise linear interpolation
    base_speed_kmh = max_town_speed
    
    if base_speed_kmh == 90.0:
        # High-Speed Highway Profile (Town04, Town09, Town10):
        # We allow a wider straight-line tolerance (CI <= 0.18) to absorb high-speed visual mask jitter.
        if curvature_index <= 0.18:
            target_v_kmh = 90.0
        elif curvature_index <= 0.35:
            # Gentle, progressive decay to 65 km/h for slight curves
            t = (curvature_index - 0.18) / (0.35 - 0.18)
            target_v_kmh = 90.0 - t * (90.0 - 65.0)
        elif curvature_index <= 0.65:
            # Decelerate down to 25 km/h for abrupt/medium curves
            t = (curvature_index - 0.35) / (0.65 - 0.35)
            target_v_kmh = 65.0 - t * (65.0 - 25.0)
        else:
            # Super-abrupt curves -> decay to physical safety floor (11 km/h)
            t = min(1.0, (curvature_index - 0.65) / 0.35)
            target_v_kmh = 25.0 - t * (25.0 - 11.0)
    else:
        # Standard City/Low-Speed Profile (Town01, Town03, etc.):
        # We allow a wider straight-line tolerance (CI <= 0.15) to maintain 50 km/h cruising.
        if curvature_index <= 0.15:
            target_v_kmh = 50.0
        elif curvature_index <= 0.30:
            # Gentle, progressive decay to 42 km/h for slight curves
            t = (curvature_index - 0.15) / (0.30 - 0.15)
            target_v_kmh = 50.0 - t * (50.0 - 42.0)
        elif curvature_index <= 0.60:
            # Decelerate down to 18 km/h for abrupt curves
            t = (curvature_index - 0.30) / (0.60 - 0.30)
            target_v_kmh = 42.0 - t * (42.0 - 18.0)
        else:
            # Super-abrupt curves -> decay to physical safety floor (11 km/h)
            t = min(1.0, (curvature_index - 0.60) / 0.40)
            target_v_kmh = 18.0 - t * (18.0 - 11.0)

    # Enforce standard physical limits and convert to m/s
    v_goal = target_v_kmh / 3.6
    v_goal = np.clip(v_goal, 3.0 / 3.6, max_town_speed / 3.6)

    # Convert values to km/h for intuitive diagnostic logs
    if show_telemetry:
        v_goal_kmh = v_goal * 3.6
        current_v_kmh = current_v * 3.6 if current_v is not None else 0.0
        cumulative_angle_deg = np.rad2deg(cumulative_angle)

        print(f"[0508_TELEMETRY] Town: {town_name} (Limit: {max_town_speed} km/h) | "
              f"Speed: {current_v_kmh:.1f} km/h | V_Goal: {v_goal_kmh:.1f} km/h | "
              f"CI: {curvature_index:.3f} (Angle: {cumulative_angle_deg:.1f}°, Drift: {max_visual_drift:.3f})")

    return v_goal

def calculate_v_goal(cumulative_angle, center_distance, deviated_points, current_v):
    """
    Tuned speed planner configured for:
    - 90 km/h (25.0 m/s) on straights (angle < 65 degrees)
    - 30-40 km/h (approx 35 km/h) in slight curves (angle 76 - 83 degrees)
    - 10 km/h (2.78 m/s) floor in sharp curves (angle >= 91 degrees)
    """
    # Convert cumulative angle from radians to degrees for intuitive, robust scaling
    cumulative_angle_deg = np.rad2deg(cumulative_angle)

    # 1️⃣ CURVATURE: Telemetry-Calibrated Linear Penalty (threshold 65.0 deg, slope 1.02)
    # - Completely ignores minor straight-line tracking adjustments (under 65 degrees)
    # - Drops speed progressively to ~23-47 km/h (averaging 35 km/h) on slight curves (76 - 83 degrees)
    # - Safely locks to the speed floor of 10 km/h (2.78 m/s) on sharp turns (>= 91 degrees)
    curvature_threshold_deg = 65.0
    effective_angle_deg = max(0.0, cumulative_angle_deg - curvature_threshold_deg)
    curvature_penalty = 1.02 * effective_angle_deg

    # 2️⃣ PROACTIVE DEVIATION: Triggers only for significant turn bends ahead (3+ points)
    deviation_penalty = 0.0
    if deviated_points >= 3:
        deviation_penalty = 2.0 + 1.0 * (deviated_points - 3)

    # 3️⃣ LATERAL ERROR: Distance-based penalty (Direct from GT logic)
    dist_penalty = abs(center_distance) * 10.0

    # 4️⃣ COMBINE & CLIP
    # Base is set to exactly 90 km/h (25.0 m/s). Floor is set to exactly 10 km/h (2.78 m/s)
    v_goal = 25.0 - curvature_penalty - deviation_penalty - dist_penalty
    v_goal = np.clip(v_goal, 2.78, 25.0)

    # Active print logging to extract real-world telemetry for perfect curve speed tuning
    # print(f"[TELEMETRY] Cumulative Angle (Deg): {cumulative_angle_deg:.2f} | Deviated Points: {deviated_points} | Final V_Goal: {v_goal * 3.6:.1f} km/h")

    return v_goal

def calculate_v_goal_0707(cumulative_angle, center_distance, deviated_points, current_v):
    """
    Deprecated conservative speed planner (as of 0707).
    Triggers early and steep curve slowdowns down to a safe cornering floor of 3.0 m/s.
    """
    # 1️⃣ CURVATURE: Curvature threshold 0.3 to trigger slowdown early
    curvature_threshold = 0.3
    effective_angle = max(0, cumulative_angle - curvature_threshold)
    curvature_penalty = 45.0 * effective_angle

    # 2️⃣ PROACTIVE DEVIATION: Triggers as soon as any look-ahead point starts to bend
    deviation_penalty = 0.0
    if deviated_points >= 1:
        # Baseline proactive slowdown of 5.0 m/s plus 1.5 m/s for each additional deviated point
        deviation_penalty = 5.0 + 1.5 * deviated_points

    # 3️⃣ LATERAL ERROR: Distance-based penalty (Direct from GT logic)
    dist_penalty = abs(center_distance) * 10.0

    # 4️⃣ COMBINE & CLIP
    # Base speed lowered to 22.0 m/s (80 km/h)
    # Minimum floor decreased to 3.0 m/s (~10.8 km/h)
    v_goal = 22.0 - curvature_penalty - deviation_penalty - dist_penalty
    v_goal = np.clip(v_goal, 3.0, 22.0)
    return v_goal

def calculate_v_goal_gt(mean_curvature, center_distance, deviated_points, appended_states=10):
    """
    Ground Truth v_goal calculation from original backup code.
    Designed for higher speed, larger curvature thresholds, and step-wise penalties.
    """
    dist_error = abs(center_distance) * 10
    close_error = 0

    mean_curv = max(0, mean_curvature - 1.0) * 10.0

    if deviated_points >= appended_states / 2:
        mean_curv = max(0, mean_curvature - 1.0) * 30.0
        close_error = 9

    elif deviated_points >= appended_states / 3:
        mean_curv = max(0, mean_curvature - 1.0) * 20.0
        close_error = 6

    elif deviated_points >= appended_states / 4:
        mean_curv = max(0, mean_curvature - 1.0) * 10.0
        close_error = 3

    v_goal = max(8, 25.0 - (mean_curv + dist_error))
    v_goal = max(2, v_goal - close_error)

    return v_goal
