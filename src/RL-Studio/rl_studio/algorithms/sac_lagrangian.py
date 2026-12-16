import os
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import ActionNoise
from stable_baselines3.common.policies import ContinuousCritic
from stable_baselines3.common.type_aliases import GymEnv, Schedule
from stable_baselines3.common.utils import polyak_update, should_collect_more_steps
from stable_baselines3.common.vec_env import VecEnv

from rl_studio.envs.carla.utils.logger import logger


class CostReplayBuffer(ReplayBuffer):
    """ReplayBuffer extended to store per-step constraint cost vectors alongside transitions."""

    def __init__(self, buffer_size: int, observation_space: spaces.Space, action_space: spaces.Space, cost_dim: int = 2, **kwargs):
        super().__init__(buffer_size, observation_space, action_space, **kwargs)
        self.cost_dim = cost_dim
        self.costs = np.zeros((self.buffer_size, self.n_envs, self.cost_dim), dtype=np.float32)

    def add(self, obs, next_obs, action, reward, done, infos):
        costs_batch = np.zeros((self.n_envs, self.cost_dim), dtype=np.float32)
        for i, info in enumerate(infos):
            if isinstance(info, dict) and "costs" in info:
                c = np.asarray(info["costs"], dtype=np.float32)
                costs_batch[i, : min(self.cost_dim, len(c))] = c[: self.cost_dim]

        self.costs[self.pos] = costs_batch
        super().add(obs, next_obs, action, reward, done, infos)

    def sample_with_costs(self, batch_size: int, env=None):
        upper_bound = self.buffer_size if self.full else self.pos
        batch_inds = np.random.randint(0, upper_bound, size=batch_size)
        env_indices = np.random.randint(0, high=self.n_envs, size=(len(batch_inds),))
        samples = self._get_samples(batch_inds, env=env)
        batch_costs = self.to_torch(self.costs[batch_inds, env_indices])
        return samples, batch_costs


class SACLagrangian(SAC):
    """
    Soft Actor-Critic with Lagrangian Safety Constraints + Jump-Start RL (JSRL) support.

    Optimizes:
      max_pi  E[ sum gamma^t (r_t - alpha * log pi(a_t|s_t)) ]
      s.t.    E[ sum gamma^t c_{k,t} ] <= epsilon_k / (1 - gamma)  for k in {TTC, Lane}
    """

    def __init__(
        self,
        policy: Union[str, Type],
        env: Union[GymEnv, str],
        cost_limits: Optional[List[float]] = None,
        lambda_init: float = 0.5,
        lambda_lr: float = 1e-3,
        lambda_max: float = 20.0,
        dual_update_interval: int = 10,
        **kwargs,
    ):
        self.cost_limits = list(cost_limits) if cost_limits is not None else [0.05, 0.05]
        self.num_costs = len(self.cost_limits)
        self.lambda_init = float(lambda_init)
        self.lambda_lr = float(lambda_lr)
        self.lambda_max = float(lambda_max)
        self.dual_update_interval = int(dual_update_interval)

        kwargs["replay_buffer_class"] = CostReplayBuffer
        rb_kwargs = kwargs.get("replay_buffer_kwargs") or {}
        rb_kwargs["cost_dim"] = self.num_costs
        kwargs["replay_buffer_kwargs"] = rb_kwargs

        super().__init__(policy, env, **kwargs)
        self._build_lagrangian_components()

    def _build_lagrangian_components(self):
        net_arch = self.policy.net_arch
        qf_arch = net_arch["qf"] if isinstance(net_arch, dict) else net_arch

        self.cost_critics: List[ContinuousCritic] = []
        self.cost_critics_target: List[ContinuousCritic] = []
        self.cost_critic_optimizers: List[th.optim.Optimizer] = []

        for _ in range(self.num_costs):
            features_extractor = self.policy.make_features_extractor()
            c_critic = ContinuousCritic(
                observation_space=self.observation_space,
                action_space=self.action_space,
                net_arch=qf_arch,
                features_extractor=features_extractor,
                features_dim=features_extractor.features_dim,
                activation_fn=self.policy.activation_fn,
                normalize_images=self.policy.normalize_images,
                n_critics=2,
                share_features_extractor=False,
            ).to(self.device)

            target_extractor = self.policy.make_features_extractor()
            c_target = ContinuousCritic(
                observation_space=self.observation_space,
                action_space=self.action_space,
                net_arch=qf_arch,
                features_extractor=target_extractor,
                features_dim=target_extractor.features_dim,
                activation_fn=self.policy.activation_fn,
                normalize_images=self.policy.normalize_images,
                n_critics=2,
                share_features_extractor=False,
            ).to(self.device)
            c_target.load_state_dict(c_critic.state_dict())
            c_target.set_training_mode(False)

            optimizer = th.optim.Adam(c_critic.parameters(), lr=self.lr_schedule(1.0))

            self.cost_critics.append(c_critic)
            self.cost_critics_target.append(c_target)
            self.cost_critic_optimizers.append(optimizer)

        # Learnable dual variables parameterized via inverse softplus
        init_raw = float(np.log(np.expm1(max(self.lambda_init, 1e-3))))
        self.raw_lambdas = nn.Parameter(
            th.full((self.num_costs,), init_raw, dtype=th.float32, device=self.device)
        )
        self.lambda_optimizer = th.optim.Adam([self.raw_lambdas], lr=self.lambda_lr)

    @property
    def lambdas(self) -> th.Tensor:
        return th.clamp(F.softplus(self.raw_lambdas), 0.0, self.lambda_max)

    # =============================================================
    # JSRL ROLLOUT COLLECTION (RECORDS GUIDE ACTIONS IN BUFFER)
    # =============================================================

    def collect_rollouts(
        self,
        env: VecEnv,
        callback: BaseCallback,
        train_freq,
        replay_buffer: ReplayBuffer,
        action_noise: Optional[ActionNoise] = None,
        learning_starts: int = 0,
        log_interval: Optional[int] = None,
    ):
        self.policy.set_training_mode(False)
        num_collected_steps, num_collected_episodes = 0, 0

        assert isinstance(env, VecEnv), "You must pass a VecEnv"
        assert train_freq.frequency > 0, "Should at least collect one step or episode."

        if self.use_sde:
            self.actor.reset_noise(env.num_envs)

        callback.on_rollout_start()
        continue_training = True

        while should_collect_more_steps(train_freq, num_collected_steps, num_collected_episodes):
            if self.use_sde and self.sde_sample_freq > 0 and num_collected_steps % self.sde_sample_freq == 0:
                self.actor.reset_noise(env.num_envs)

            # Sample exploration policy actions
            actions, buffer_actions = self._sample_action(learning_starts, action_noise, env.num_envs)

            new_obs, rewards, dones, infos = env.step(actions)

            # JSRL override: store Traffic Manager's true guide_action when active
            for i, info in enumerate(infos):
                if isinstance(info, dict) and info.get("is_guide_step", False):
                    guide_act = np.asarray(info["guide_action"], dtype=np.float32)
                    buffer_actions[i] = self.policy.unscale_action(guide_act)

            self.num_timesteps += env.num_envs
            num_collected_steps += 1

            callback.update_locals(locals())
            if not callback.on_step():
                return super().collect_rollouts(
                    env, callback, train_freq, replay_buffer, action_noise, learning_starts, log_interval
                )

            self._update_info_buffer(infos, dones)
            self._store_transition(replay_buffer, buffer_actions, new_obs, rewards, dones, infos)
            self._update_current_progress_remaining(self.num_timesteps, self._total_timesteps)
            self._on_step()

            for idx, done in enumerate(dones):
                if done:
                    num_collected_episodes += 1
                    self._episode_num += 1
                    if action_noise is not None:
                        kwargs = dict(indices=[idx]) if env.num_envs > 1 else {}
                        action_noise.reset(**kwargs)

        callback.on_rollout_end()
        from stable_baselines3.common.type_aliases import RolloutReturn
        return RolloutReturn(num_collected_steps * env.num_envs, num_collected_episodes, continue_training)

    # =============================================================
    # LAGRANGIAN GRADIENT UPDATES
    # =============================================================

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer] + self.cost_critic_optimizers
        if self.ent_coef_optimizer is not None:
            optimizers.append(self.ent_coef_optimizer)
        self._update_learning_rate(optimizers)

        ent_coef_losses, ent_coefs = [], []
        actor_losses, critic_losses = [], []
        cost_critic_losses = [[] for _ in range(self.num_costs)]
        mean_q_costs = [[] for _ in range(self.num_costs)]

        for gradient_step in range(gradient_steps):
            replay_data, batch_costs = self.replay_buffer.sample_with_costs(
                batch_size, env=self._vec_normalize_env
            )

            if self.use_sde:
                self.actor.reset_noise()

            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            # 1. Entropy coefficient loss
            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor
            ent_coefs.append(ent_coef.item())

            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            # 2. Reward & Cost Critic TD Backups
            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                next_q_values = th.cat(
                    self.critic_target(replay_data.next_observations, next_actions), dim=1
                )
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                target_q_values = (
                    replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values
                )

                target_cost_values = []
                for k in range(self.num_costs):
                    next_qc = th.cat(
                        self.cost_critics_target[k](replay_data.next_observations, next_actions), dim=1
                    )
                    # Pessimistic max over twin cost critics prevents risk underestimation
                    next_qc_max, _ = th.max(next_qc, dim=1, keepdim=True)
                    c_k = batch_costs[:, k : k + 1]
                    target_cost_values.append(
                        c_k + (1 - replay_data.dones) * self.gamma * next_qc_max
                    )

            # Update reward critic
            current_q_values = self.critic(replay_data.observations, replay_data.actions)
            critic_loss = 0.5 * sum(F.mse_loss(q, target_q_values) for q in current_q_values)
            critic_losses.append(critic_loss.item())

            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            # Update cost critics
            for k in range(self.num_costs):
                curr_qc = self.cost_critics[k](replay_data.observations, replay_data.actions)
                c_loss = 0.5 * sum(F.mse_loss(qc, target_cost_values[k]) for qc in curr_qc)
                cost_critic_losses[k].append(c_loss.item())

                self.cost_critic_optimizers[k].zero_grad()
                c_loss.backward()
                self.cost_critic_optimizers[k].step()

            # 3. Constrained Actor Loss: alpha * log_pi - Q_r + sum_k lambda_k * Q_{C_k}
            q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)

            current_lambdas = self.lambdas.detach()
            safety_penalty = th.zeros_like(min_qf_pi)
            batch_qc_means = []

            for k in range(self.num_costs):
                qc_pi = th.cat(
                    self.cost_critics[k](replay_data.observations, actions_pi), dim=1
                )
                max_qc_pi, _ = th.max(qc_pi, dim=1, keepdim=True)
                safety_penalty = safety_penalty + current_lambdas[k] * max_qc_pi
                batch_qc_means.append(max_qc_pi.mean())
                mean_q_costs[k].append(max_qc_pi.mean().item())

            actor_loss = (ent_coef * log_prob - min_qf_pi + safety_penalty).mean()
            actor_losses.append(actor_loss.item())

            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            # 4. Dual Multiplier Update
            if self._n_updates % self.dual_update_interval == 0:
                active_lambdas = self.lambdas
                dual_loss = th.tensor(0.0, device=self.device)
                discount_scale = 1.0 / max(1.0 - self.gamma, 1e-2)
                for k in range(self.num_costs):
                    discounted_limit = self.cost_limits[k] * discount_scale
                    violation = batch_qc_means[k].detach() - discounted_limit
                    dual_loss = dual_loss - active_lambdas[k] * violation

                self.lambda_optimizer.zero_grad()
                dual_loss.backward()
                self.lambda_optimizer.step()

            # 5. Polyak target network updates
            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)
                for k in range(self.num_costs):
                    polyak_update(
                        self.cost_critics[k].parameters(),
                        self.cost_critics_target[k].parameters(),
                        self.tau,
                    )

            self._n_updates += 1

        # TensorBoard telemetry
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        if len(ent_coef_losses) > 0:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))

        cost_names = ["ttc", "lane"]
        curr_lams = self.lambdas.detach().cpu().numpy()
        for k in range(self.num_costs):
            cname = cost_names[k] if k < len(cost_names) else f"c{k}"
            self.logger.record(f"lagrangian/lambda_{cname}", float(curr_lams[k]))
            self.logger.record(f"lagrangian/cost_critic_loss_{cname}", float(np.mean(cost_critic_losses[k])))
            self.logger.record(f"lagrangian/q_cost_{cname}", float(np.mean(mean_q_costs[k])))

    # =============================================================
    # CHECKPOINT SERIALIZATION HELPERS
    # =============================================================

    def _excluded_save_params(self) -> List[str]:
        return super()._excluded_save_params() + [
            "cost_critics",
            "cost_critics_target",
            "cost_critic_optimizers",
            "raw_lambdas",
            "lambda_optimizer",
        ]

    def save_lagrangian_checkpoint(self, path_prefix: str):
        self.save(f"{path_prefix}.zip")
        th.save(
            {
                "cost_critics": [c.state_dict() for c in self.cost_critics],
                "cost_critics_target": [c.state_dict() for c in self.cost_critics_target],
                "raw_lambdas": self.raw_lambdas.detach().cpu(),
            },
            f"{path_prefix}_lagrangian.pt",
        )

    def load_lagrangian_state(self, lagrangian_pt_path: str):
        if os.path.exists(lagrangian_pt_path):
            state = th.load(lagrangian_pt_path, map_location=self.device)
            for k in range(min(self.num_costs, len(state["cost_critics"]))):
                self.cost_critics[k].load_state_dict(state["cost_critics"][k])
                self.cost_critics_target[k].load_state_dict(state["cost_critics_target"][k])
            with th.no_grad():
                self.raw_lambdas.copy_(state["raw_lambdas"].to(self.device))
            logger.info(f"[SACLagrangian] Loaded dual variables & cost critics from {lagrangian_pt_path}")


class JSRLCurriculumCallback(BaseCallback):
    """
    Anneals the JSRL Traffic Manager guide horizon h -> 0 once the exploration
    policy achieves safety feasibility and sustained task reward.
    """

    def __init__(
        self,
        initial_horizon: int = 250,
        horizon_step: int = 50,
        window_episodes: int = 15,
        ttc_cost_thresh: float = 0.06,
        lane_cost_thresh: float = 0.06,
        max_steps_per_stage: int = 40000,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.current_horizon = int(initial_horizon)
        self.horizon_step = int(horizon_step)
        self.window_episodes = int(window_episodes)
        self.ttc_cost_thresh = float(ttc_cost_thresh)
        self.lane_cost_thresh = float(lane_cost_thresh)
        self.max_steps_per_stage = int(max_steps_per_stage)

        self.steps_in_stage = 0
        self.ep_rewards = deque(maxlen=window_episodes)
        self.ep_ttc_costs = deque(maxlen=window_episodes)
        self.ep_lane_costs = deque(maxlen=window_episodes)
        self.current_ep_reward = 0.0
        self.current_ep_ttc = []
        self.current_ep_lane = []

    def _on_step(self) -> bool:
        self.steps_in_stage += 1
        rewards = self.locals.get("rewards", [0.0])
        dones = self.locals.get("dones", [False])
        infos = self.locals.get("infos", [{}])

        self.current_ep_reward += float(rewards[0])
        info = infos[0] if infos else {}
        self.current_ep_ttc.append(float(info.get("cost_ttc", 0.0)))
        self.current_ep_lane.append(float(info.get("cost_lane", 0.0)))

        if dones[0]:
            self.ep_rewards.append(self.current_ep_reward)
            self.ep_ttc_costs.append(float(np.mean(self.current_ep_ttc)))
            self.ep_lane_costs.append(float(np.mean(self.current_ep_lane)))

            self.current_ep_reward = 0.0
            self.current_ep_ttc = []
            self.current_ep_lane = []

            self._maybe_anneal_horizon()

        self.logger.record("jsrl/horizon", self.current_horizon)
        if self.ep_ttc_costs:
            self.logger.record("lagrangian/ep_mean_cost_ttc", float(np.mean(self.ep_ttc_costs)))
            self.logger.record("lagrangian/ep_mean_cost_lane", float(np.mean(self.ep_lane_costs)))

        return True

    def _maybe_anneal_horizon(self):
        if self.current_horizon <= 0 or len(self.ep_rewards) < self.window_episodes:
            return

        mean_c_ttc = float(np.mean(self.ep_ttc_costs))
        mean_c_lane = float(np.mean(self.ep_lane_costs))
        is_feasible = (mean_c_ttc <= self.ttc_cost_thresh) and (mean_c_lane <= self.lane_cost_thresh)
        timed_out = self.steps_in_stage >= self.max_steps_per_stage

        if is_feasible or timed_out:
            reason = "FEASIBLE_PERFORMANCE" if is_feasible else "MAX_STAGE_STEPS"
            self.current_horizon = max(0, self.current_horizon - self.horizon_step)
            self.steps_in_stage = 0
            self.ep_rewards.clear()
            self.ep_ttc_costs.clear()
            self.ep_lane_costs.clear()

            try:
                self.training_env.env_method("set_jsrl_horizon", self.current_horizon)
            except Exception as e:
                logger.warning(f"[JSRL] Could not update env horizon: {e}")

            logger.info(
                f"===> [JSRL CURRICULUM] Annealed horizon -> {self.current_horizon} "
                f"({reason} | c_ttc={mean_c_ttc:.4f}, c_lane={mean_c_lane:.4f})"
            )


class FeasibleBestAgentCallback(BaseCallback):
    """
    Evaluates pure autonomous SAC (jsrl_eval_mode=True) across the 6 fixed validation
    scenarios and saves best_model prioritizing constraint feasibility first, then reward.
    """

    def __init__(
        self,
        eval_env,
        eval_freq: int = 10000,
        save_path: str = "./checkpoints",
        ttc_cost_limit: float = 0.05,
        lane_cost_limit: float = 0.05,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.save_path = save_path
        self.ttc_cost_limit = ttc_cost_limit
        self.lane_cost_limit = lane_cost_limit

        self.best_feasible_reward = -float("inf")
        self.best_infeasible_score = -float("inf")
        self.has_found_feasible = False

        self.scenarios = [
            ("Town02", 0), ("Town02", 1),
            ("Town06", 0), ("Town06", 1),
            ("Town10", 0), ("Town10", 1),
        ]

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        try:
            self.eval_env.env_method("set_jsrl_eval_mode", True)
        except Exception:
            pass

        rewards, ttc_costs, lane_costs = [], [], []
        for town, pose_idx in self.scenarios:
            try:
                self.eval_env.env_method("set_eval_town_and_pose", town, pose_idx)
            except Exception:
                pass

            obs = self.eval_env.reset()
            ep_rew, ep_ttc, ep_lane = 0.0, [], []
            done = False
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, done_seq, infos = self.eval_env.step(action)
                ep_rew += float(reward[0])
                info = infos[0] if infos else {}
                ep_ttc.append(float(info.get("cost_ttc", 0.0)))
                ep_lane.append(float(info.get("cost_lane", 0.0)))
                done = bool(done_seq[0])

            rewards.append(ep_rew)
            ttc_costs.append(float(np.mean(ep_ttc)))
            lane_costs.append(float(np.mean(ep_lane)))

        try:
            self.eval_env.env_method("set_jsrl_eval_mode", False)
        except Exception:
            pass

        mean_reward = float(np.mean(rewards))
        mean_ttc = float(np.mean(ttc_costs))
        mean_lane = float(np.mean(lane_costs))
        is_feasible = (mean_ttc <= self.ttc_cost_limit) and (mean_lane <= self.lane_cost_limit)

        self.logger.record("eval/mean_reward", mean_reward)
        self.logger.record("eval/mean_cost_ttc", mean_ttc)
        self.logger.record("eval/mean_cost_lane", mean_lane)
        self.logger.record("eval/is_feasible", float(is_feasible))

        os.makedirs(self.save_path, exist_ok=True)
        save_prefix = os.path.join(self.save_path, "best_model")

        if is_feasible and mean_reward > self.best_feasible_reward:
            self.has_found_feasible = True
            self.best_feasible_reward = mean_reward
            if hasattr(self.model, "save_lagrangian_checkpoint"):
                self.model.save_lagrangian_checkpoint(save_prefix)
            else:
                self.model.save(f"{save_prefix}.zip")
            logger.info(
                f"NEW BEST FEASIBLE MODEL | Reward: {mean_reward:.2f} | "
                f"c_ttc: {mean_ttc:.4f} | c_lane: {mean_lane:.4f}"
            )
        elif not self.has_found_feasible:
            # Before any policy is strictly feasible, rank by reward minus constraint violation
            penalized_score = mean_reward - 500.0 * (
                max(0.0, mean_ttc - self.ttc_cost_limit)
                + max(0.0, mean_lane - self.lane_cost_limit)
            )
            if penalized_score > self.best_infeasible_score:
                self.best_infeasible_score = penalized_score
                if hasattr(self.model, "save_lagrangian_checkpoint"):
                    self.model.save_lagrangian_checkpoint(save_prefix)
                else:
                    self.model.save(f"{save_prefix}.zip")
                logger.info(
                    f"NEW BEST PRE-FEASIBLE MODEL | Reward: {mean_reward:.2f} | "
                    f"c_ttc: {mean_ttc:.4f} | c_lane: {mean_lane:.4f}"
                )

        return True