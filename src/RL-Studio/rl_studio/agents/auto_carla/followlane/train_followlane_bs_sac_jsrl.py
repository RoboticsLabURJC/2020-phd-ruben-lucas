import os
import random
import time
from datetime import datetime, timedelta
from typing import Callable

import gymnasium as gym
import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from rl_studio.agents.f1.loaders import (
    LoadAlgorithmParams,
    LoadEnvParams,
    LoadEnvVariablesSACCarla,
    LoadGlobalParams,
)
from rl_studio.agents.utilities.extract_reward_function import extract_reward_function
from rl_studio.algorithms.sac_jsrl import JSRLCurriculumCallback, SACJSRL
from rl_studio.envs.carla import Carla
from rl_studio.envs.carla.utils.logger import logger
from rl_studio.envs.carla.utils.modified_tensorboard import ModifiedTensorBoard


class JSRLPeriodicSaveCallback(BaseCallback):
    """Periodically saves checkpoints of the learning policy."""

    def __init__(self, save_path: str, save_freq: int = 10000, verbose: int = 1):
        super().__init__(verbose)
        self.save_path = save_path
        self.save_freq = max(1, int(save_freq))
        self.step_count = 0

    def _init_callback(self) -> None:
        if self.save_path:
            os.makedirs(self.save_path, exist_ok=True)

    def _on_step(self) -> bool:
        self.step_count += 1
        if self.step_count % self.save_freq == 0:
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            ckpt_path = os.path.join(self.save_path, f"model_{self.step_count}_steps_{timestamp}")
            self.model.save(ckpt_path)
            logger.info(f"[JSRL Checkpoint] Saved model at step {self.step_count}: {ckpt_path}")
        return True


class TrainerFollowLaneSACJSRLCarla:
    """
    Dedicated Standalone Trainer for Jump-Start RL (JSRL) with standard SAC.
    Completely decoupled from legacy trainers and Lagrangian modules.
    Uses JSRLReplayBuffer to prevent Q-value corruption and anneals guide horizon H -> 0.
    """

    def __init__(self, config):
        self.params = {}
        self.config = config
        self.env_params = LoadEnvParams(config)
        self.global_params = LoadGlobalParams(config)
        self.algoritmhs_params = LoadAlgorithmParams(config)
        self.environment = LoadEnvVariablesSACCarla(config)

        self._set_seeds(self.global_params.seed)

        # Checkpoint directory matching baseline train_followlane_bs_sac_f1_carla pattern:
        # {self.global_params.models_dir}/{time.strftime('%Y%m%d-%H%M%S')}
        self.models_dir = f"{self.global_params.models_dir}/{time.strftime('%Y%m%d-%H%M%S')}"
        logs_dir = f"{self.global_params.logs_tensorboard_dir}/{time.strftime('%Y%m%d-%H%M%S')}"
        self.tensorboard = ModifiedTensorBoard(
            log_dir=f"{logs_dir}/sac/overall"
        )

        self.environment.environment["tensorboard"] = self.tensorboard
        self.environment.environment["tensorboard_logs_dir"] = logs_dir
        self.environment.environment["seed"] = self.global_params.seed if self.global_params.seed is not None else 42
        self.environment.environment["algorithm_trained"] = "sac_jsrl"

        os.makedirs(f"{self.global_params.models_dir}", exist_ok=True)
        os.makedirs(f"{self.global_params.logs_dir}", exist_ok=True)
        os.makedirs(f"{self.global_params.metrics_data_dir}", exist_ok=True)
        os.makedirs(f"{self.global_params.metrics_graphics_dir}", exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)

        self.raw_env = Carla(**self.environment.environment)
        self.vec_env = self._wrap_vec_env(self.raw_env)

        device_str = self.environment.environment.get("device", "auto")
        if device_str == "gpu":
            device_str = "cuda"

        net_arch = self.global_params.net_arch or [128, 128, 128, 128, 128]
        policy_kwargs = dict(
            net_arch=dict(pi=net_arch, qf=net_arch),
            activation_fn=th.nn.ReLU,
        )

        mode = self.environment.environment.get("mode", "training")
        retrain_model = self.environment.environment.get("retrain_sac_tf_model_name", "")

        if mode in ["inference", "retraining"] and retrain_model:
            logger.info(f"[SAC_JSRL] Loading model checkpoint from: {retrain_model}")
            self.agent = SACJSRL.load(
                retrain_model,
                env=self.vec_env,
                custom_objects={
                    "observation_space": self.vec_env.observation_space,
                    "action_space": self.vec_env.action_space,
                },
                device=device_str,
            )
        else:
            self.agent = SACJSRL(
                "MlpPolicy",
                self.vec_env,
                policy_kwargs=policy_kwargs,
                learning_rate=float(self.algoritmhs_params.actor_lr),
                buffer_size=int(self.algoritmhs_params.replay_memory_size),
                batch_size=256,
                tau=float(self.algoritmhs_params.tau),
                gamma=float(self.algoritmhs_params.gamma),
                ent_coef="auto_0.05",
                target_entropy="auto",
                train_freq=2,
                verbose=0,
                seed=self.global_params.seed,
                device=device_str,
            )

        agent_logger = configure(f"{logs_dir}/sac/overall", ["stdout", "tensorboard"])
        self.agent.set_logger(agent_logger)

    def _wrap_vec_env(self, base_env):
        vec = DummyVecEnv([lambda: base_env])
        if self.environment.environment.get("stacking", False):
            vec = VecFrameStack(vec, n_stack=3)
        return vec

    @staticmethod
    def _set_seeds(seed):
        if seed is None:
            return
        random.seed(seed)
        np.random.seed(seed)
        th.manual_seed(seed)
        if th.cuda.is_available():
            th.cuda.manual_seed_all(seed)
            th.backends.cudnn.deterministic = True
            th.backends.cudnn.benchmark = False

    def main(self):
        try:
            hyperparams = self.tensorboard.get_hparams(
                self.algoritmhs_params, self.environment, self.global_params
            )
            all_config = self.tensorboard.combine_attributes(
                self.algoritmhs_params, self.environment, self.global_params
            )
            reward_filename = f"{os.getcwd()}/envs/carla/followlane/followlane_carla_sb_3.py"
            reward_method = "rewards_easy"
            reward_function = extract_reward_function(reward_filename, reward_method)
            all_config["reward_function"] = reward_function

            self.tensorboard.update_hpparams(hyperparams)
            self.tensorboard.update_hyperparams(all_config)
        except Exception as e:
            logger.warning(f"[SAC_JSRL] Could not log tensorboard hparams: {e}")

        mode = self.environment.environment.get("mode", "training")
        if mode == "inference":
            self.vec_env.env_method("set_jsrl_eval_mode", True)
            self._evaluate(num_episodes=50, max_steps=2000)
            return

        callbacks = CallbackList([
            JSRLPeriodicSaveCallback(
                save_path=self.models_dir,
                save_freq=self.env_params.save_every_step,
            ),
            JSRLCurriculumCallback(
                initial_horizon=int(self.environment.environment.get("jsrl_initial_horizon", 250)),
                horizon_step=int(self.environment.environment.get("jsrl_horizon_step", 50)),
                window_episodes=15,
                target_reward_thresh=150.0,
                max_steps_per_stage=30000,
            ),
        ])

        logger.info(f"[SAC_JSRL] Starting training for {5000000} total steps...")
        self.agent.learn(
            total_timesteps=5000000,
            callback=callbacks,
            reset_num_timesteps=False,
        )

    def _evaluate(self, num_episodes=50, max_steps=2000):
        logger.info(f"[SAC_JSRL] Starting autonomous evaluation (H=0) for {num_episodes} episodes...")
        obs = self.vec_env.reset()
        for ep in range(num_episodes):
            done = False
            step = 0
            ep_reward = 0.0
            while not done and step < max_steps:
                step += 1
                action, _ = self.agent.predict(obs, deterministic=True)
                obs, reward, done, _ = self.vec_env.step(action)
                ep_reward += float(reward[0])
            logger.info(f"[EVAL] Episode {ep + 1}/{num_episodes} finished. Reward: {ep_reward:.2f}, Steps: {step}")
