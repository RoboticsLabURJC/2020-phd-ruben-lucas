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

    # Look-ahead slice represents the upcoming road far ahead
    lookahead_top = int(0.35 * H)
    lookahead_bottom = int(0.50 * H)

    # Base slice represents the immediate stable road in the mid-range (ignoring bottom hood noise)
    base_top = int(0.55 * H)
    base_bottom = int(0.70 * H)

    lookahead_slice = mask[lookahead_top:lookahead_bottom, :]
    base_slice = mask[base_top:base_bottom, :]

    la_y, la_x = np.where(lookahead_slice > 0)
    ba_y, ba_x = np.where(base_slice > 0)

    if len(la_x) == 0 or len(ba_x) == 0:
        return 0.0

    la_centroid = np.mean(la_x)
    ba_centroid = np.mean(ba_x)

    return abs(la_centroid - ba_centroid) / W


def calculate_v_goal_extreme_conservative(
    cumulative_angle,
    center_distance,
    deviated_points,
    current_v,
    ll_segment=None,
    da_seg=None,
    show_telemetry=False,
    town_name=None,
):
    """
    0508_extreme_conservative:
    Analyzes raw pixel coordinates of the Lane Lines and Drivable Area masks, combined
    with waypoint-fitting center geometry, to calculate a unified Curvature Index (CI).
    """
    max_town_speed = 50.0
    if town_name is not None:
        town_lower = str(town_name).lower()
        if "town04" in town_lower or "town10" in town_lower:
            max_town_speed = 90.0

    da_drift = calculate_mask_drift(da_seg)
    ll_drift = calculate_mask_drift(ll_segment)
    max_visual_drift = max(da_drift, ll_drift)

    curvature_index = (0.5 * cumulative_angle) + (1.0 * max_visual_drift)
    base_speed_kmh = max_town_speed

    if base_speed_kmh == 90.0:
        if curvature_index <= 0.18:
            target_v_kmh = 90.0
        elif curvature_index <= 0.35:
            t = (curvature_index - 0.18) / (0.35 - 0.18)
            target_v_kmh = 90.0 - t * (90.0 - 65.0)
        elif curvature_index <= 0.65:
            t = (curvature_index - 0.35) / (0.65 - 0.35)
            target_v_kmh = 65.0 - t * (65.0 - 25.0)
        else:
            t = min(1.0, (curvature_index - 0.65) / 0.35)
            target_v_kmh = 25.0 - t * (25.0 - 11.0)
    else:
        if curvature_index <= 0.15:
            target_v_kmh = 50.0
        elif curvature_index <= 0.30:
            t = (curvature_index - 0.15) / (0.30 - 0.15)
            target_v_kmh = 50.0 - t * (50.0 - 42.0)
        elif curvature_index <= 0.60:
            t = (curvature_index - 0.30) / (0.60 - 0.30)
            target_v_kmh = 42.0 - t * (42.0 - 18.0)
        else:
            t = min(1.0, (curvature_index - 0.60) / 0.40)
            target_v_kmh = 18.0 - t * (18.0 - 11.0)

    v_goal = target_v_kmh / 3.6
    v_goal = np.clip(v_goal, 3.0 / 3.6, max_town_speed / 3.6)

    if show_telemetry:
        v_goal_kmh = v_goal * 3.6
        current_v_kmh = current_v * 3.6 if current_v is not None else 0.0
        cumulative_angle_deg = np.rad2deg(cumulative_angle)

        print(
            f"[0508_TELEMETRY] Town: {town_name} (Limit: {max_town_speed} km/h) | "
            f"Speed: {current_v_kmh:.1f} km/h | V_Goal: {v_goal_kmh:.1f} km/h | "
            f"CI: {curvature_index:.3f} (Angle: {cumulative_angle_deg:.1f}°, Drift: {max_visual_drift:.3f})"
        )

    return v_goal


def calculate_v_goal_angle_degree(cumulative_angle, center_distance, deviated_points, current_v):
    """
    Tuned speed planner configured for:
    - 90 km/h (25.0 m/s) on straights (angle < 65 degrees)
    - 30-40 km/h (approx 35 km/h) in slight curves (angle 76 - 83 degrees)
    - 10 km/h (2.78 m/s) floor in sharp curves (angle >= 91 degrees)
    """
    cumulative_angle_deg = np.rad2deg(cumulative_angle)

    curvature_threshold_deg = 65.0
    effective_angle_deg = max(0.0, cumulative_angle_deg - curvature_threshold_deg)
    curvature_penalty = 1.02 * effective_angle_deg

    deviation_penalty = 0.0
    if deviated_points >= 3:
        deviation_penalty = 2.0 + 1.0 * (deviated_points - 3)

    dist_penalty = abs(center_distance) * 10.0

    v_goal = 25.0 - curvature_penalty - deviation_penalty - dist_penalty
    v_goal = np.clip(v_goal, 2.78, 25.0)
    return v_goal


def calculate_v_goal_0707(cumulative_angle, center_distance, deviated_points, current_v):
    """
    Deprecated conservative speed planner (as of 0707).
    Triggers early and steep curve slowdowns down to a safe cornering floor of 3.0 m/s.
    """
    curvature_threshold = 0.3
    effective_angle = max(0, cumulative_angle - curvature_threshold)
    curvature_penalty = 45.0 * effective_angle

    deviation_penalty = 0.0
    if deviated_points >= 1:
        deviation_penalty = 5.0 + 1.5 * deviated_points

    dist_penalty = abs(center_distance) * 10.0

    v_goal = 22.0 - curvature_penalty - deviation_penalty - dist_penalty
    v_goal = np.clip(v_goal, 3.0, 22.0)
    return v_goal


def _polyline_bend_metrics(xs, ys):
    """
    Computes yaw-invariant (slope_change, max_residual) for a y-sorted polyline.
    Requires len(xs) >= 4.
    """
    k = len(xs)
    if k < 4 or (ys[-1] - ys[0]) < 1e-3:
        return 0.0, 0.0

    # 1. Global straight-line fit residual: x(y) = m * y + c
    m, c = np.polyfit(ys, xs, 1)
    max_residual = float(np.clip(np.max(np.abs(xs - (m * ys + c))), 0.0, 0.5))

    # 2. Upper-vs-lower slope change (linear yaw tilt cancels out)
    top_k = max(1, min(2, k // 3))
    bot_k = max(2, min(3, k // 3))
    mid_start = top_k
    mid_end = max(mid_start + 1, k - bot_k)

    x_top, y_top = float(np.mean(xs[:top_k])), float(np.mean(ys[:top_k]))
    x_mid, y_mid = float(np.mean(xs[mid_start:mid_end])), float(np.mean(ys[mid_start:mid_end]))
    x_bot, y_bot = float(np.mean(xs[-bot_k:])), float(np.mean(ys[-bot_k:]))

    dy_upper = y_top - y_mid
    dy_lower = y_mid - y_bot
    if abs(dy_upper) < 1e-3 or abs(dy_lower) < 1e-3:
        slope_change = 0.0
    else:
        s_upper = (x_top - x_mid) / dy_upper
        s_lower = (x_mid - x_bot) / dy_lower
        slope_change = float(np.clip(abs(s_upper - s_lower), 0.0, 2.0))

    return slope_change, max_residual


def compute_yaw_invariant_bend(x_centers_normalized, y_normalized=None, near_fraction=None):
    """
    Computes two-zone yaw-invariant road curvature metrics from normalized lane points:
    - Far zone (full look-ahead): detects upcoming curves at the horizon.
    - Near/mid zone (lower ~70% of points): measures curvature actually approaching/under the car.
    Returns (far_slope, far_residual, near_slope, near_residual, num_valid).
    """
    if x_centers_normalized is None or len(x_centers_normalized) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0

    xs_raw = list(x_centers_normalized)
    if y_normalized is not None and len(y_normalized) == len(xs_raw):
        ys_raw = list(y_normalized)
        valid = [
            (float(x), float(y))
            for x, y in zip(xs_raw, ys_raw)
            if x is not None and y is not None and 0.0 < float(x) < 1.0 and 0.0 < float(y) <= 1.0
        ]
    else:
        ys_fallback = np.linspace(0.45, 1.0, len(xs_raw))
        valid = [
            (float(x), float(y))
            for x, y in zip(xs_raw, ys_fallback)
            if x is not None and 0.0 < float(x) < 1.0
        ]

    n = len(valid)
    if n < 4:
        return 0.0, 0.0, 0.0, 0.0, n

    # Sort top (smallest y = farthest look-ahead) -> bottom (largest y = closest to bumper)
    valid.sort(key=lambda p: p[1])
    xs = np.array([p[0] for p in valid], dtype=np.float64)
    ys = np.array([p[1] for p in valid], dtype=np.float64)

    far_slope, far_residual = _polyline_bend_metrics(xs, ys)

    # Exclude farthest ~30% horizon points so distant curves stage down to 50 km/h instead of 15 km/h
    near_start = max(2, n // 2) if near_fraction == "half" else max(1, n // 3)
    if (n - near_start) >= 4:
        near_slope, near_residual = _polyline_bend_metrics(xs[near_start:], ys[near_start:])
    else:
        near_slope, near_residual = far_slope, far_residual

    return far_slope, far_residual, near_slope, near_residual, n


def calculate_v_goal_stepwise_rad(
    mean_curvature,
    center_distance,
    deviated_points=0,
    appended_states=10,
    x_centers_normalized=None,
    y_normalized=None,
    refined=False,
):
    """
    Two-zone yaw-invariant v_goal planner for default / stepwise_rad mode:
    - Far-horizon bend alone stages speed down to 50 km/h (13.89 m/s) for smooth approach.
    - Mid/near bend has full authority down to the 15 km/h (4.17 m/s) cornering floor.
    - Preserves legacy stepwise fallback when called without normalized lane points (e.g. curves_aware).
    """
    V_MAX = 25.0                                   # 90.0 km/h
    V_APPROACH_FLOOR = 12.5                        # 45.0 km/h
    V_MIN = 4.17                                   # 15.0 km/h

    dist_error = abs(center_distance) * 10.0

    # Legacy fallback when called without normalized center points (keeps curves_aware identical)
    if x_centers_normalized is None:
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
        v_goal = max(8, V_MAX - (mean_curv + dist_error))
        v_goal = max(2, v_goal - close_error)
        return float(v_goal)

    far_slope, far_res, near_slope, near_res, num_valid = compute_yaw_invariant_bend(
        x_centers_normalized, y_normalized, near_fraction=("half" if refined else None)
    )

    if num_valid >= 4:
        # Zone 1: Far horizon -> proactive approach slowdown, capped at 50 km/h
        far_penalty = max(
            28.0 * max(0.0, far_slope - 0.08),
            280.0 * max(0.0, far_res - 0.010),
        )
        v_far = max(V_APPROACH_FLOOR, V_MAX - far_penalty)

        # Zone 2: Mid/near road -> full cornering authority down to 15 km/h
        near_penalty = max(
            40.0 * max(0.0, near_slope - 0.10),
            520.0 * max(0.0, near_res - 0.010),
        )
        v_near = V_MAX - near_penalty

        v_curve = min(v_far, v_near)
    else:
        # Lost perception (< 4 valid points): cap conservatively at ~43 km/h
        fallback_pen = max(13.0, max(0.0, float(mean_curvature) - 1.0) * 15.0)
        v_curve = V_MAX - fallback_pen

    v_goal = v_curve - dist_error
    return float(np.clip(v_goal, V_MIN, V_MAX))


def calculate_v_goal_curves_aware(
    mean_curvature,
    center_distance,
    deviated_points,
    x_centers_normalized,
    appended_states=10,
):
    """
    Curve-aware v_goal planner that starts reducing target speed as soon as the
    farthest (top) horizon point misaligns from the lower lane points.
    """
    base_v_goal = calculate_v_goal_stepwise_rad(
        mean_curvature, center_distance, deviated_points, appended_states
    )

    valid_x = [
        float(x)
        for x in (x_centers_normalized or [])
        if x is not None and 0.0 < float(x) < 1.0
    ]

    horizon_penalty = 0.0
    if len(valid_x) >= 4:
        x_top = valid_x[0]
        x_base = float(np.mean(valid_x[-3:]))
        x_upper_mid = float(np.mean(valid_x[1:4]))

        horizon_drift = abs(x_top - x_base)
        top_kink = abs(x_top - x_upper_mid)
        misalignment = max(horizon_drift, 1.25 * top_kink)

        deadband = 0.035
        if misalignment > deadband:
            horizon_penalty = 85.0 * (misalignment - deadband)

    dist_error = abs(center_distance) * 10.0
    v_goal_horizon = 25.0 - horizon_penalty - dist_error
    v_goal = min(base_v_goal, v_goal_horizon)
    return float(np.clip(v_goal, 2.78, 25.0))


def plan_v_goal(
    planner_type,
    mean_curvature,
    center_distance,
    deviated_points=0,
    current_v=0.0,
    appended_states=10,
    x_centers_normalized=None,
    y_normalized=None,
    ll_segment=None,
    da_seg=None,
    show_telemetry=False,
    town_name=None,
    v_goal_buffer=None,
    v_goal_filtered=None,
    apply_legacy_ema=False,
):
    """
    Unified v_goal speed planner dispatcher and smoother shared by RL-Studio and BehaviorMetrics brains.
    Returns (v_goal, updated_v_goal_filtered).
    """
    planner_key = str(planner_type or "default").lower()
    abs_dist = abs(center_distance)

    if planner_key == "curves_aware":
        raw_v_goal = calculate_v_goal_curves_aware(
            mean_curvature,
            abs_dist,
            deviated_points,
            x_centers_normalized,
            appended_states,
        )
        if v_goal_filtered is None:
            v_goal_filtered = raw_v_goal
        else:
            alpha = 0.80 if raw_v_goal < v_goal_filtered else 0.15
            v_goal_filtered = alpha * raw_v_goal + (1.0 - alpha) * v_goal_filtered
        return float(v_goal_filtered), float(v_goal_filtered)

    if planner_key in ("default", "stepwise_rad"):
        raw_v_goal = calculate_v_goal_stepwise_rad(
            mean_curvature,
            abs_dist,
            deviated_points,
            appended_states,
            x_centers_normalized=x_centers_normalized,
            y_normalized=y_normalized,
            refined=False,
        )
        if v_goal_filtered is None:
            v_goal_filtered = raw_v_goal
        else:
            alpha = 0.75 if raw_v_goal < v_goal_filtered else 0.15
            v_goal_filtered = alpha * raw_v_goal + (1.0 - alpha) * v_goal_filtered
        return float(v_goal_filtered), float(v_goal_filtered)

    if planner_key == "refined":
        raw_v_goal = calculate_v_goal_stepwise_rad(
            mean_curvature,
            abs_dist,
            deviated_points,
            appended_states,
            x_centers_normalized=x_centers_normalized,
            y_normalized=y_normalized,
            refined=True,
        )
        if v_goal_filtered is None:
            v_goal_filtered = raw_v_goal
        elif raw_v_goal < v_goal_filtered:
            ema_cand = 0.45 * raw_v_goal + 0.55 * v_goal_filtered
            v_goal_filtered = max(raw_v_goal, max(v_goal_filtered - 2.2, ema_cand))
        else:
            alpha = 0.15
            v_goal_filtered = alpha * raw_v_goal + (1.0 - alpha) * v_goal_filtered
        return float(v_goal_filtered), float(v_goal_filtered)

    if planner_key == "gt_vgoal":
        raw_v_goal = calculate_v_goal_stepwise_rad(
            mean_curvature,
            abs_dist,
            deviated_points,
            appended_states,
            x_centers_normalized=None,
        )
    elif planner_key == "0707_vgoal":
        raw_v_goal = calculate_v_goal_0707(mean_curvature, abs_dist, deviated_points, current_v)
    elif planner_key in ("conservative", "0508_extreme_conservative", "extreme_conservative"):
        raw_v_goal = calculate_v_goal_extreme_conservative(
            mean_curvature,
            abs_dist,
            deviated_points,
            current_v,
            ll_segment=ll_segment,
            da_seg=da_seg,
            show_telemetry=show_telemetry,
            town_name=town_name,
        )
    else:
        raw_v_goal = calculate_v_goal_angle_degree(mean_curvature, abs_dist, deviated_points, current_v)

    if v_goal_buffer is not None:
        v_goal_buffer.append(raw_v_goal)
        v_goal = float(sum(v_goal_buffer) / len(v_goal_buffer))
    else:
        v_goal = float(raw_v_goal)

    if apply_legacy_ema and planner_key != "gt_vgoal":
        if v_goal_filtered is None:
            v_goal_filtered = v_goal
        else:
            alpha = 0.85 if v_goal < v_goal_filtered else 0.15
            v_goal_filtered = alpha * v_goal + (1.0 - alpha) * v_goal_filtered
        v_goal = float(v_goal_filtered)

    return float(v_goal), v_goal_filtered
