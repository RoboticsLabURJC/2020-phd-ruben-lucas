from collections import deque
from typing import Optional, Union, Type, List
import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.type_aliases import GymEnv

from rl_studio.envs.carla.utils.logger import logger


class JSRLReplayBuffer(ReplayBuffer):
    """
    Standard SB3 ReplayBuffer extended for Jump-Start RL (Uchendu et al., 2022).
    Replaces the exploration policy's action with the actual executed guide action
    whenever a transition comes from a guide step (info['is_guide_step'] is True).
    """

    def add(self, obs, next_obs, action, reward, done, infos):
        corrected_action = np.copy(action)
        for i, info in enumerate(infos):
            if isinstance(info, dict) and info.get("is_guide_step", False) and "guide_action" in info:
                corrected_action[i] = np.asarray(info["guide_action"], dtype=np.float32)

        super().add(obs, next_obs, corrected_action, reward, done, infos)


class JSRLCurriculumCallback(BaseCallback):
    """
    Anneals the JSRL guide horizon H -> 0 as the exploration policy improves.
    Progresses to next horizon stage when mean episode reward is sustained or step budget expires.
    """

    def __init__(
        self,
        initial_horizon: int = 250,
        horizon_step: int = 50,
        window_episodes: int = 15,
        target_reward_thresh: float = 150.0,
        max_steps_per_stage: int = 30000,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.current_horizon = int(initial_horizon)
        self.horizon_step = int(horizon_step)
        self.window_episodes = int(window_episodes)
        self.target_reward_thresh = float(target_reward_thresh)
        self.max_steps_per_stage = int(max_steps_per_stage)

        self.steps_in_stage = 0
        self.ep_rewards = deque(maxlen=window_episodes)
        self.current_ep_reward = 0.0

    def _on_step(self) -> bool:
        self.steps_in_stage += 1
        rewards = self.locals.get("rewards", [0.0])
        dones = self.locals.get("dones", [False])

        self.current_ep_reward += float(rewards[0])

        if dones[0]:
            self.ep_rewards.append(self.current_ep_reward)
            self.current_ep_reward = 0.0
            self._maybe_anneal_horizon()

        self.logger.record("jsrl/horizon", self.current_horizon)
        return True

    def _maybe_anneal_horizon(self):
        if self.current_horizon <= 0 or len(self.ep_rewards) < self.window_episodes:
            return

        mean_reward = float(np.mean(self.ep_rewards))
        competent = mean_reward >= self.target_reward_thresh
        timed_out = self.steps_in_stage >= self.max_steps_per_stage

        if competent or timed_out:
            reason = "PERFORMANCE_REACHED" if competent else "MAX_STAGE_STEPS"
            self.current_horizon = max(0, self.current_horizon - self.horizon_step)
            self.steps_in_stage = 0
            self.ep_rewards.clear()

            try:
                self.training_env.env_method("set_jsrl_horizon", self.current_horizon)
            except Exception as e:
                logger.warning(f"[JSRL] Could not update env horizon: {e}")

            logger.info(
                f"===> [JSRL CURRICULUM] Annealed horizon -> {self.current_horizon} "
                f"({reason} | mean_reward={mean_reward:.2f})"
            )


class SACJSRL(SAC):
    """Pure SAC integrated with JSRL ReplayBuffer."""

    def __init__(self, policy: Union[str, Type], env: Union[GymEnv, str], **kwargs):
        kwargs["replay_buffer_class"] = JSRLReplayBuffer
        super().__init__(policy, env, **kwargs)
