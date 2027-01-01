import math
import numpy as np


class AutoCarlaRewards:
    # =========================================================================
    # 1. BASE FOLLOW-LANE REWARD (Stage 1 & Open-Road Baseline)
    # =========================================================================
    def reward_followlane(
        self,
        center_distance: float,
        velocity: float,
        v_goal: float,
        angular_velocity: float = 0.0,
        prev_steering: float = 0.0,
        current_steering: float = 0.0,
        deviation_importance: float = 2.0,
        beta: float = 1.0,
        punish_deviation: float = 100.0,
        punish_ineffective_vel: float = 0.0,
        punish_zig_zag_value: float = 0.0,
        punish_lateral_velocity: float = 0.0,
        punish_stopped: float = 2.0,
        steps_stopped: int = 0,
        step_count: int = 0,
        estimated_steps: int = 200,
        is_out=None,
        has_crashed=None,
        reward_mode: str = "default",
        prev_center_distance: float = None,
        lane_alignment: float = 1.0,
        **kwargs,
    ):
        """
        Canonical Follow-Lane reward (used directly by base/S2R environments and
        inherited as the foundation for ACC and SOTA-ACC rewards).
        Supports reward_mode: 'default' (MTAP paper Section 3.2.3), 'enhanced', 'hybrid_sigma25', 'curve_barrier'.
        """
        return self._reward_followlane_impl(
            center_distance=center_distance,
            velocity=velocity,
            v_goal=v_goal,
            angular_velocity=angular_velocity,
            prev_steering=prev_steering,
            current_steering=current_steering,
            deviation_importance=deviation_importance,
            beta=beta,
            punish_deviation=punish_deviation,
            punish_ineffective_vel=punish_ineffective_vel,
            punish_zig_zag_value=punish_zig_zag_value,
            punish_lateral_velocity=punish_lateral_velocity,
            punish_stopped=punish_stopped,
            steps_stopped=steps_stopped,
            step_count=step_count,
            estimated_steps=estimated_steps,
            is_out=is_out,
            has_crashed=has_crashed,
            reward_mode=reward_mode,
            prev_center_distance=prev_center_distance,
            lane_alignment=lane_alignment,
            current_action=kwargs.get("current_action", None),
        )

    def reward_followlane_v2(
        self,
        center_distance: float,
        velocity: float,
        v_goal: float,
        angular_velocity: float = 0.0,
        prev_steering: float = 0.0,
        current_steering: float = 0.0,
        deviation_importance: float = 2.0,
        beta: float = 1.0,
        punish_deviation: float = 100.0,
        punish_ineffective_vel: float = 0.0,
        punish_zig_zag_value: float = 0.0,
        punish_lateral_velocity: float = 0.0,
        punish_stopped: float = 2.0,
        steps_stopped: int = 0,
        step_count: int = 0,
        estimated_steps: int = 200,
        is_out=None,
        has_crashed=None,
        **kwargs,
    ):
        """
        Follow-Lane reward with sigma=25 hybrid velocity progression
        and asymmetric Huber-style curve over-speed penalization.
        """
        return self._reward_followlane_impl(
            center_distance=center_distance,
            velocity=velocity,
            v_goal=v_goal,
            angular_velocity=angular_velocity,
            prev_steering=prev_steering,
            current_steering=current_steering,
            deviation_importance=deviation_importance,
            beta=beta,
            punish_deviation=punish_deviation,
            punish_ineffective_vel=punish_ineffective_vel,
            punish_zig_zag_value=punish_zig_zag_value,
            punish_lateral_velocity=punish_lateral_velocity,
            punish_stopped=punish_stopped,
            steps_stopped=steps_stopped,
            step_count=step_count,
            estimated_steps=estimated_steps,
            is_out=is_out,
            has_crashed=has_crashed,
            reward_mode="hybrid_sigma25",
        )

    def _reward_followlane_impl(
        self,
        center_distance: float,
        velocity: float,
        v_goal: float,
        angular_velocity: float = 0.0,
        prev_steering: float = 0.0,
        current_steering: float = 0.0,
        deviation_importance: float = 2.0,
        beta: float = 1.0,
        punish_deviation: float = 100.0,
        punish_ineffective_vel: float = 0.0,
        punish_zig_zag_value: float = 0.0,
        punish_lateral_velocity: float = 0.0,
        punish_stopped: float = 2.0,
        steps_stopped: int = 0,
        step_count: int = 0,
        estimated_steps: int = 200,
        is_out=None,
        has_crashed=None,
        reward_mode: str = "default",
        prev_center_distance: float = None,
        lane_alignment: float = 1.0,
        current_action=None,
    ):
        """Shared implementation for default (MTAP paper), enhanced, hybrid_sigma25, and curve_barrier reward modes."""
        mode = str(reward_mode or "default").lower()
        info = {
            "v_component": 0.0,
            "d_reward": 0.0,
            "v_eff_reward": 0.0,
            "zig_zag_punish_delta": 0.0,
            "edge_barrier_penalty": 0.0,
            "recovery_bonus": 0.0,
            "acc_penalty": 0.0,
            "sota_delta": 0.0,
            "eff_v_goal": v_goal,
            "steps_stopped": steps_stopped,
            "is_stopped": False,
            "done_reason": None,
        }

        # 1. Out-of-bounds / Crash termination
        is_car_out = (
            is_out(center_distance)
            if callable(is_out)
            else (bool(is_out) if is_out is not None else abs(center_distance) > 1.0)
        )
        is_car_crashed = (
            has_crashed()
            if callable(has_crashed)
            else (bool(has_crashed) if has_crashed is not None else False)
        )
        if is_car_out or is_car_crashed:
            info["done_reason"] = "crash" if is_car_crashed else "deviated"
            return -punish_deviation, True, is_car_crashed, info

        # 2. Polynomial lane-centering reward (with heading alignment in enhanced/curve_barrier modes)
        if mode in ("enhanced", "curve_barrier"):
            # cos(psi_err)^6: ~0.98 at 5 deg, ~0.91 at 10 deg, ~0.81 at 15 deg
            # Immediately penalizes pointing the nose into a curve while still on the straightaway
            exponent = deviation_importance if deviation_importance is not None else 2.5
            heading_factor = min(1.0, abs(float(lane_alignment))) ** 6
            d_reward = ((max(0.0, 1.0 - abs(center_distance))) ** exponent) * heading_factor
        else:
            exponent = deviation_importance if deviation_importance is not None else 2.0
            heading_factor = 1.0
            d_reward = (max(0.0, 1.0 - abs(center_distance))) ** exponent
        info["d_reward"] = d_reward

        # 3. Velocity tracking
        v_goal_km = v_goal * 3.6
        v_km = velocity * 3.6
        p_over = 0.0
        sigma = 25.0
        max_v_diff = 120.0
        progression_term = 1.0 - (min(max_v_diff, abs(v_km - v_goal_km)) / max_v_diff)

        if mode == "hybrid_sigma25":
            precision_peak = math.exp(-((v_km - v_goal_km) ** 2) / (2.0 * (sigma ** 2)))
            v_component = 3.0 * precision_peak + 1.0 * progression_term

            curve_speed_threshold_kmh = 40.0
            if v_km > v_goal_km and v_goal_km < curve_speed_threshold_kmh:
                over_speed_diff = v_km - v_goal_km
                if over_speed_diff <= 10.0:
                    base_penalty = 0.015 * (over_speed_diff ** 2)
                else:
                    base_penalty = 1.5 + 0.3 * (over_speed_diff - 10.0)
                v_component = max(-5.0, v_component - base_penalty * exponent)
        elif mode in ("enhanced", "curve_barrier"):
            sigma_over = 6.0  # Sharper overspeed drop-off
            sigma_under = 10.0  # Tighter speed matching
            eff_sigma = sigma_over if v_km > v_goal_km else sigma_under

            max_v_diff_enhanced = 90.0  # Aligned with max v_goal (90 km/h) instead of 120 km/h
            progression_enhanced = 1.0 - (min(max_v_diff_enhanced, abs(v_km - v_goal_km)) / max_v_diff_enhanced)

            precision_peak = math.exp(-((v_km - v_goal_km) ** 2) / (2.0 * (eff_sigma ** 2)))
            v_component = 3.5 * precision_peak + 1.25 * progression_enhanced + 0.25

            if v_km > v_goal_km:
                over_speed_diff = v_km - v_goal_km
                curve_weight = min(1.0, max(0.0, (50.0 - v_goal_km) / 25.0))
                if over_speed_diff <= 10.0:
                    p_curve = 0.035 * (over_speed_diff ** 2)
                else:
                    p_curve = 3.5 + 0.25 * (over_speed_diff - 10.0)
                over_straight = max(0.0, over_speed_diff - 2.0)
                if over_straight <= 10.0:
                    p_straight = 0.015 * (over_straight ** 2)
                else:
                    p_straight = 1.5 + 0.20 * (over_straight - 10.0)
                p_over = min(4.5, curve_weight * p_curve + (1.0 - curve_weight) * p_straight)

                applied_throttle = (
                    float(current_action[0])
                    if current_action is not None and len(current_action) > 0
                    else 0.0
                )
                if applied_throttle < -0.05 and over_speed_diff > 2.0:
                    straight_gate = max(0.0, 1.0 - abs(current_steering - prev_steering) / 0.12) * heading_factor
                    brake_credit = p_over * 0.70 * min(1.0, abs(applied_throttle)) * straight_gate
                    p_over -= brake_credit
        else:
            # 'default': MTAP paper Section 3.2.3 (asymmetric sigma in {8, 25} km/h, +1.0 baseline, piecewise Huber P_over)
            sigma_over = 8.0
            sigma_under = 25.0
            eff_sigma = sigma_over if v_km > v_goal_km else sigma_under

            precision_peak = math.exp(-((v_km - v_goal_km) ** 2) / (2.0 * (eff_sigma ** 2)))
            v_component = 3.0 * precision_peak + 1.0 * progression_term + 1.0

            if v_km > v_goal_km:
                over_speed_diff = v_km - v_goal_km
                if v_goal_km < 40.0:
                    if over_speed_diff <= 10.0:
                        p_over = 0.04 * (over_speed_diff ** 2)
                    else:
                        p_over = 4.0 + 0.6 * (over_speed_diff - 10.0)
                else:
                    over_straight = max(0.0, over_speed_diff - 2.0)
                    if over_straight <= 10.0:
                        p_over = 0.015 * (over_straight ** 2)
                    else:
                        p_over = 1.5 + 0.3 * (over_straight - 10.0)

        v_eff_reward = v_component * d_reward
        info["v_component"] = v_component
        info["v_eff_reward"] = v_eff_reward

        function_reward = beta * d_reward + (1.0 - beta) * v_eff_reward

        # 4. Stopped / stalling check (free-flow patience = 100 steps)
        if velocity < punish_ineffective_vel:
            info["is_stopped"] = True
            info["steps_stopped"] += 1

            if info["steps_stopped"] > 100:
                info["done_reason"] = "stopped"
                return -punish_deviation, True, False, info

            stopped_reward = (
                -punish_deviation * (1.0 - d_reward) if punish_stopped else 0.0
            )
            info["v_component"] = 0.0
            info["v_eff_reward"] = stopped_reward
            return stopped_reward, False, False, info
        else:
            info["steps_stopped"] = 0

        # 5. Steering-rate & high-speed lateral damping (bounded)
        curve_relax = 1.0
        steering_change = abs(current_steering - prev_steering)
        if mode in ("enhanced", "curve_barrier"):
            # Scale steering-change penalty up at high speed so straights stay rock-solid
            # without restricting fast steering in slow 90-degree corners
            speed_ratio = min(1.0, max(0.0, velocity) / 25.0)
            eff_zig_zag = punish_zig_zag_value * (1.0 + 0.5 * speed_ratio)
            steer_factor = min(0.6, max(0.0, eff_zig_zag * steering_change))
            ref_scale = max(0.0, max(function_reward, 3.0 * speed_ratio))
            zig_zag_punish = ref_scale * steer_factor

            # Penalize lateral slide / premature swerving at high speed (angular_velocity = lateral_vel in m/s)
            overspeed_ratio = min(1.0, max(0.0, v_km - v_goal_km) / 20.0)
            lat_vel_pen = min(2.5, (0.6 + 0.6 * overspeed_ratio) * speed_ratio * abs(angular_velocity))

            function_reward = function_reward - zig_zag_punish - lat_vel_pen - p_over
        elif mode == "hybrid_sigma25":
            zig_zag_punish = (punish_zig_zag_value * curve_relax) * steering_change
            if function_reward > 0:
                zig_zag_punish = min(zig_zag_punish, 0.5 * function_reward)
            function_reward -= zig_zag_punish
        else:
            # 'default': R_steer_rate = R_positive * clip(3 * |steer_t - steer_{t-1}|, 0.0, 0.5)
            steer_factor = min(0.5, max(0.0, punish_zig_zag_value * steering_change))
            zig_zag_punish = max(0.0, function_reward) * steer_factor
            function_reward = function_reward - zig_zag_punish - p_over
        info["zig_zag_punish_delta"] = zig_zag_punish

        if mode == "curve_barrier":
            abs_d = abs(center_distance)
            if abs_d > 0.6:
                edge_pen = 2.0 * ((abs_d - 0.6) / 0.4) ** 2
                function_reward -= edge_pen
                info["edge_barrier_penalty"] = edge_pen
            if prev_center_distance is not None:
                recovery_bonus = 2.0 * (abs(prev_center_distance) - abs_d)
                function_reward += recovery_bonus
                info["recovery_bonus"] = recovery_bonus

        if punish_lateral_velocity:
            function_reward -= (punish_lateral_velocity * curve_relax) * abs(angular_velocity)

        # 6. Episode horizon
        if step_count > estimated_steps:
            info["done_reason"] = "finished"
            return function_reward, True, False, info

        return function_reward, False, False, info

    # =========================================================================
    # 2. ACC REWARD = reward_followlane + Car-Following Headway & Queueing
    # =========================================================================
    def reward_acc(
            self,
            center_distance: float,
            velocity: float,
            v_goal: float = None,
            lidar_front_distance: float = 100.0,
            lead_velocity=None,
            d_standstill: float = 8.0,
            t_headway: float = 1.4,
            kp_gap: float = 0.5,
            detection_range: float = 40.0,
            **kwargs,
    ):
        lead_v_val = (
            (lead_velocity() if callable(lead_velocity) else float(lead_velocity))
            if lead_velocity is not None
            else None
        )
        has_lead_car = lead_v_val is not None and lidar_front_distance < detection_range

        # Compute adaptive speed target (equals road v_goal when road is clear)
        v_road = v_goal if v_goal is not None else velocity
        if has_lead_car:
            d_safe = d_standstill + t_headway * max(0.0, velocity)
            v_acc = max(0.0, lead_v_val + kp_gap * (lidar_front_distance - d_safe))
            effective_v_goal = min(v_road, v_acc)
        else:
            effective_v_goal = v_road

        # Inherit exact base Follow-Lane reward
        reward, done, has_crashed, info = self.reward_followlane(
            center_distance=center_distance,
            velocity=velocity,
            v_goal=effective_v_goal,
            **kwargs,
        )

        # Hard failures or open road: return base result untouched
        if info["done_reason"] in ("crash", "deviated") or not has_lead_car:
            return reward, done, has_crashed, info

        current_action = kwargs.get("current_action", None)
        applied_throttle = (
            float(current_action[0])
            if current_action is not None and len(current_action) > 0
            else 0.0
        )

        # ACC Addition A: Queueing behind a stopped/slow lead vehicle
        lead_is_stopped = lead_v_val < 0.5
        in_standstill_zone = lidar_front_distance <= (d_standstill + 1.5)

        if info["is_stopped"]:
            punish_deviation = kwargs.get("punish_deviation", 100.0)
            # Only penalize prolonged stopping if the lead car has moved away
            if not lead_is_stopped and info["steps_stopped"] > 200:
                info["done_reason"] = "stopped"
                return -punish_deviation, True, False, info

            # Reward holding still when close to lead car; penalize creeping throttle
            if in_standstill_zone:
                queue_reward = (
                    0.2 * info["d_reward"]
                    if applied_throttle <= 0.0
                    else -1.0 * applied_throttle
                )
            else:
                # Lead car is still > 9.5m away: gentle creep is allowed until d_standstill
                queue_reward = 0.1 * info["d_reward"] if applied_throttle >= 0.0 else 0.0

            info["v_component"] = 0.0
            info["v_eff_reward"] = queue_reward
            reward = queue_reward
            info["done_reason"] = None

            if kwargs.get("step_count", 0) > kwargs.get("estimated_steps", 200):
                info["done_reason"] = "finished"
                return reward, True, False, info

        # ACC Addition B: Repulsive headway barrier + anti-creep damping + Granular Braking Credit
        d_safe = d_standstill + t_headway * max(0.0, velocity)
        if lidar_front_distance < d_safe:
            penetration = (d_safe - lidar_front_distance) / d_safe
            acc_penalty = 5.0 * (penetration ** 2)

            # Granular Braking Feedback:
            # When within danger range (< d_safe), rewarding braking (negative throttle)
            # guides gradient updates toward deceleration rather than pure punishment.
            if applied_throttle < 0.0:
                # Credit proportional to braking effort, up to neutralizing the barrier penalty
                brake_credit = min(acc_penalty * 0.75, abs(applied_throttle) * 2.0 * penetration)
                acc_penalty -= brake_credit

            # Extra penalty for moving forward or throttling inside the standstill buffer
            if lidar_front_distance < d_standstill:
                creep_penalty = 2.0 * max(0.0, velocity) + 1.5 * max(0.0, applied_throttle)
                acc_penalty += creep_penalty

            reward -= acc_penalty
            info["acc_penalty"] = acc_penalty

        return reward, done, has_crashed, info

    # =========================================================================
    # 3. SOTA ACC REWARD = reward_acc + TTC, Lead Anticipation & Comfort
    # =========================================================================
    def reward_acc_sota(
        self,
        center_distance: float,
        velocity: float,
        lidar_front_distance: float = 100.0,
        lead_velocity=None,
        a_ego: float = 0.0,
        jerk_ego: float = 0.0,
        a_lead: float = 0.0,
        acc_enabled: bool = True,
        **kwargs,
    ):
        """
        Extends reward_acc with SOTA comfort and anticipatory safety shaping:
          - Non-linear Time-To-Collision (TTC) danger penalty
          - Anticipatory braking penalty when lead car decelerates sharply
          - Acceleration & jerk comfort regularization
        When acc_enabled=False (Stage 1), reduces identically to reward_followlane.
        """
        reward, done, has_crashed, info = self.reward_acc(
            center_distance=center_distance,
            velocity=velocity,
            lidar_front_distance=lidar_front_distance,
            lead_velocity=lead_velocity if acc_enabled else None,
            **kwargs,
        )

        if not acc_enabled or info["done_reason"] in ("crash", "deviated"):
            return reward, done, has_crashed, info

        lead_v_val = (
            (lead_velocity() if callable(lead_velocity) else float(lead_velocity))
            if lead_velocity is not None
            else None
        )
        has_lead_car = lead_v_val is not None and 0.5 < lidar_front_distance < 40.0
        sota_delta = 0.0

        if has_lead_car and not info["is_stopped"]:
            v_rel = max(0.0, float(velocity)) - max(0.0, lead_v_val)

            # SOTA Addition A: Progressive TTC danger penalty
            if v_rel > 0.2:
                ttc = lidar_front_distance / v_rel
                if ttc < 3.5:
                    danger = min(1.0, (3.5 - ttc) / 3.5)
                    sota_delta -= 4.0 * (danger ** 2)
                    if ttc < 1.5:
                        emergency = min(1.0, (1.5 - ttc) / 1.5)
                        sota_delta -= 4.0 * (emergency ** 2)

            # SOTA Addition B: Lead deceleration anticipation
            if a_lead < -1.0 and a_ego > 0.1:
                sota_delta -= min(abs(a_lead + 1.0), 4.0) * min(a_ego, 2.0)

        # SOTA Addition C: Longitudinal comfort & jerk regularization
        accel_norm = min(2.0, abs(a_ego) / 2.5)
        jerk_norm = min(3.0, abs(jerk_ego) / 3.0)
        sota_delta -= 0.15 * (accel_norm ** 2) + 0.05 * (jerk_norm ** 2)

        reward += sota_delta
        info["sota_delta"] = sota_delta
        return reward, done, has_crashed, info

    # =========================================================================
    # LEGACY REWARD METHODS (Preserved for backward compatibility)
    # =========================================================================
    @staticmethod
    def rewards_followlane_centerline(center, rewards):
        done = False
        if 0.65 >= center > 0.25:
            reward = rewards["from_10"]
        elif (0.9 > center > 0.65) or (0.25 >= center > 0):
            reward = rewards["from_02"]
        elif 0 >= center > -0.9:
            reward = rewards["from_01"]
        else:
            reward = rewards["penal"]
            done = True
        return reward, done

    def rewards_followlane_v_centerline_step(self, vel_cmd, center, step, rewards):
        done = False
        if 0.65 >= center > 0.25:
            reward = (rewards["from_10"] + vel_cmd.linear.x) - math.log(step)
        elif (0.9 > center > 0.65) or (0.25 >= center > 0):
            reward = (rewards["from_02"] + vel_cmd.linear.x) - math.log(step)
        elif 0 >= center > -0.9:
            reward = -math.log(step)
        else:
            reward = rewards["penal"]
            done = True
        return reward, done

    def rewards_followlane_v_w_centerline(
        self, vel_cmd, center, rewards, beta_1, beta_0
    ):
        w_target = beta_0 - (beta_1 * abs(vel_cmd.linear.x))
        w_error = abs(w_target - abs(vel_cmd.angular.z))
        done = False
        if abs(center) > 0.9 or center < 0:
            done = True
            reward = rewards["penal"]
        elif center >= 0:
            reward = (1 / math.exp(w_error)) + (1 / math.exp(center)) + 2
        return reward, done

    def calculate_reward(self, error: float) -> float:
        d = np.true_divide(error, self.center_image)
        return np.round(np.exp(-d), 4)

    def rewards_followlane_center(self, center, rewards):
        done = False
        if center > 0.9:
            done = True
            reward = rewards["penal"]
        elif 0 <= center <= 0.2:
            reward = rewards["from_10"]
        elif 0.2 < center <= 0.4:
            reward = rewards["from_02"]
        else:
            reward = rewards["from_01"]
        return reward, done