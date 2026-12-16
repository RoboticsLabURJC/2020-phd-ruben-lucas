import argparse
import logging
import os
import random
import time

import gymnasium as gym
import numpy as np
import torch as th
import yaml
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

from rl_studio.envs.carla.utils.modified_tensorboard import (
    ModifiedTensorBoard,
)


from rl_studio.algorithms.sac_lagrangian import (
    FeasibleBestAgentCallback,
    JSRLCurriculumCallback,
    SACLagrangian,
)
from rl_studio.envs.carla.carla_env import CarlaEnv  # noqa: F401 (registers CarlaEnv-v0)
from rl_studio.envs.carla.utils.logger import logger


class SACLagrangianDiagnosticCallback(BaseCallback):
    """Logs ACC safety/comfort metrics, Lagrangian dual variables, and JSRL telemetry."""

    def __init__(self, verbose=0):
        super().__init__(verbose)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos") or []
        if infos and isinstance(infos[0], dict):
            info = infos[0]
            self.logger.record("lagrangian/step_cost_ttc", float(info.get("cost_ttc", 0.0)))
            self.logger.record("lagrangian/step_cost_lane", float(info.get("cost_lane", 0.0)))
            self.logger.record("jsrl/is_guide_step", float(info.get("is_guide_step", False)))

        if self.n_calls % 500 == 0 and self.model.replay_buffer.size() > 0:
            try:
                replay_data, _ = self.model.replay_buffer.sample_with_costs(batch_size=256)
                with th.no_grad():
                    q1, q2 = self.model.critic(replay_data.observations, replay_data.actions)
                    self.logger.record("critic/q1_mean", th.mean(q1).item())
                    self.logger.record("critic/q2_mean", th.mean(q2).item())
                    self.logger.record("critic/q_disagreement_mean", th.mean(th.abs(q1 - q2)).item())
            except Exception:
                pass

        try:
            current_env = self.training_env
            while hasattr(current_env, "venv"):
                current_env = current_env.venv
            root_env = current_env.envs[0]

            self.logger.record("episode/front_car_actual_speed_kmh", getattr(root_env, "front_car_speed", 0.0) * 3.6)
            self.logger.record("episode/distance_advanced_meters", getattr(root_env, "last_episode_advanced_meters", 0.0))
            self.logger.record("episode/avg_speed_kmh", getattr(root_env, "last_episode_avg_speed", 0.0) * 3.6)
            self.logger.record("episode/steps", getattr(root_env, "last_episode_steps", 0))

            # ACC benchmark metrics
            self.logger.record("acc/collision_rate_percent", getattr(root_env, "last_episode_collision_rate", 0.0))
            self.logger.record("acc/ttc_violation_rate_percent", getattr(root_env, "last_episode_ttc_violation_rate", 0.0))
            self.logger.record("acc/min_ttc_seconds", getattr(root_env, "last_episode_min_ttc", 10.0))
            self.logger.record("acc/spacing_rmse_meters", getattr(root_env, "last_episode_spacing_rmse", 0.0))
            self.logger.record("acc/jerk_rmse_m_s3", getattr(root_env, "last_episode_jerk_rmse", 0.0))
            self.logger.record("acc/swa_rate_rmse_rad_s", getattr(root_env, "last_episode_swa_rate_rmse", 0.0))
            self.logger.record("acc/energy_loss_kj", getattr(root_env, "last_episode_energy_loss_kj", 0.0))
            self.logger.record("acc/string_stability_ratio", getattr(root_env, "last_episode_string_stability_ratio", 1.0))
        except Exception:
            pass

        return True


class LagrangianPeriodicSaveCallback(BaseCallback):
    """Saves both SB3 weights (.zip) and Lagrangian critics/multipliers (_lagrangian.pt)."""

    def __init__(self, save_path: str, save_freq: int = 10000, verbose: int = 1):
        super().__init__(verbose)
        self.save_path = save_path
        self.save_freq = save_freq

    def _init_callback(self) -> None:
        if self.save_path:
            os.makedirs(self.save_path, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            prefix = os.path.join(
                self.save_path,
                f"model_{self.n_calls}_steps_{time.strftime('%Y%m%d-%H%M%S')}",
            )
            self.model.save_lagrangian_checkpoint(prefix)
            if self.verbose > 0:
                logger.info(f"[Checkpoint] Saved JSRL+SAC-Lagrangian model at step {self.n_calls}")
        return True


class TrainerFollowLaneSACLagrangianCarla:
    """
    Standalone Trainer for Jump-Start RL (JSRL) + SAC-Lagrangian in CARLA.
    Completely decoupled from legacy SAC trainers.
    """

    def __init__(self, config: dict):
        self.algoritmhs_params = LoadAlgorithmParams(config)
        self.env_params = LoadEnvParams(config)
        self.global_params = LoadGlobalParams(config)
        self.environment = LoadEnvVariablesSACCarla(config)

        run_id = time.strftime("%Y%m%d-%H%M%S")
        if self.global_params.enable_logs_episode:
            log_path = f"./logs_episode/{self.global_params.env_name}/sac_lagrangian/{run_id}.log"
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            file_handler = logging.FileHandler(log_path)
            file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
            logger.addHandler(file_handler)

        self.logs_dir = f"{self.global_params.logs_tensorboard_dir}/{run_id}"
        self.models_dir = f"{self.global_params.models_dir}/{run_id}"
        self.tensorboard = ModifiedTensorBoard(log_dir=f"{self.logs_dir}/sac_lagrangian/overall")

        self.environment.environment["tensorboard"] = self.tensorboard
        self.environment.environment["tensorboard_logs_dir"] = self.logs_dir
        self.environment.environment["compensated_inits"] = self.global_params.compensated_inits
        self.environment.environment["random_direction"] = self.global_params.random_direction
        self.environment.environment["random_speeds"] = self.global_params.random_speeds
        self.environment.environment["seed"] = self.global_params.seed
        self.environment.environment["algorithm_trained"] = "sac_lagrangian"

        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.global_params.logs_dir, exist_ok=True)

        self._set_seeds(self.global_params.seed)

        # Build base CARLA Gym env and wrap with DummyVecEnv + optional VecFrameStack
        self.raw_env = gym.make(self.env_params.env_name, **self.environment.environment)
        self.vec_env = self._wrap_vec_env(self.raw_env)

        device_str = self.environment.environment.get("device", "auto")
        if device_str == "gpu":
            device_str = "cuda"

        mode = self.environment.environment.get("mode", "training")
        cost_limits = [
            float(self.environment.environment.get("ttc_cost_limit", 0.05)),
            float(self.environment.environment.get("lane_cost_limit", 0.05)),
        ]
        lambda_init = float(self.environment.environment.get("lambda_init", 0.5))
        lambda_lr = float(self.environment.environment.get("lambda_lr", 1e-3))

        if mode in ["inference", "retraining"]:
            ckpt_path = self.environment.environment["retrain_sac_tf_model_name"]
            custom_objects = {
                "observation_space": self.vec_env.observation_space,
                "action_space": self.vec_env.action_space,
                "buffer_size": int(self.algoritmhs_params.replay_memory_size),
                "learning_rate": float(self.environment.environment.get("critic_lr", 0.0003)),
                "gamma": float(self.algoritmhs_params.gamma),
                "cost_limits": cost_limits,
                "lambda_init": lambda_init,
                "lambda_lr": lambda_lr,
            }
            logger.info(f"[SACLagrangian] Loading checkpoint from {ckpt_path} on {device_str}")
            self.agent = SACLagrangian.load(ckpt_path, custom_objects=custom_objects, device=device_str)
            self.agent.load_lagrangian_state(ckpt_path.replace(".zip", "_lagrangian.pt"))
            self.agent.set_env(self.vec_env)
        else:
            policy_type = "MultiInputPolicy" if isinstance(self.vec_env.observation_space, spaces.Dict) else "MlpPolicy"
            policy_kwargs = dict(
                net_arch=dict(
                    pi=self.global_params.net_arch,
                    qf=self.global_params.net_arch,
                )
            )
            self.agent = SACLagrangian(
                policy_type,
                self.vec_env,
                policy_kwargs=policy_kwargs,
                learning_rate=float(self.environment.environment["critic_lr"]),
                buffer_size=int(self.algoritmhs_params.replay_memory_size),
                batch_size=256,
                tau=float(getattr(self.algoritmhs_params, "tau", 0.002)),
                ent_coef="auto_0.05",
                target_entropy="auto",
                gamma=float(self.algoritmhs_params.gamma),
                train_freq=2,
                cost_limits=cost_limits,
                lambda_init=lambda_init,
                lambda_lr=lambda_lr,
                verbose=0,
                seed=self.global_params.seed,
                device=device_str,
            )

        agent_logger = configure(f"{self.logs_dir}/sac_lagrangian/overall", ["stdout", "tensorboard"])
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
        mode = self.environment.environment.get("mode", "training")

        if mode == "inference":
            # Evaluate pure autonomous SAC without Traffic Manager guide
            self.vec_env.env_method("set_jsrl_eval_mode", True)
            self.evaluate(num_episodes=50, max_steps=2000)
            return

        callbacks = CallbackList([
            LagrangianPeriodicSaveCallback(
                save_path=self.models_dir,
                save_freq=self.env_params.save_every_step,
            ),
            FeasibleBestAgentCallback(
                eval_env=self.vec_env,
                eval_freq=self.env_params.save_every_step,
                save_path=self.models_dir,
                ttc_cost_limit=float(self.environment.environment.get("ttc_cost_limit", 0.05)),
                lane_cost_limit=float(self.environment.environment.get("lane_cost_limit", 0.05)),
            ),
            JSRLCurriculumCallback(
                initial_horizon=int(self.environment.environment.get("jsrl_initial_horizon", 250)),
                horizon_step=int(self.environment.environment.get("jsrl_horizon_step", 50)),
                window_episodes=15,
                ttc_cost_thresh=float(self.environment.environment.get("ttc_cost_limit", 0.05)),
                lane_cost_thresh=float(self.environment.environment.get("lane_cost_limit", 0.05)),
                max_steps_per_stage=40000,
            ),
            SACLagrangianDiagnosticCallback(),
        ])

        total_timesteps = int(self.environment.environment.get("total_timesteps", 1_500_000))
        self.agent.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            reset_num_timesteps=False,
        )

    def evaluate(self, num_episodes: int = 50, max_steps: int = 2000):
        obs = self.vec_env.reset()
        for ep in range(num_episodes):
            done = False
            ep_reward = 0.0
            ep_ttc_costs, ep_lane_costs = [], []
            step = 0
            while not done and step < max_steps:
                step += 1
                action, _ = self.agent.predict(obs, deterministic=True)
                obs, rewards, dones, infos = self.vec_env.step(action)
                ep_reward += float(rewards[0])
                info = infos[0] if infos else {}
                ep_ttc_costs.append(float(info.get("cost_ttc", 0.0)))
                ep_lane_costs.append(float(info.get("cost_lane", 0.0)))
                done = bool(dones[0])

            logger.info(
                f"[Eval Ep {ep + 1}/{num_episodes}] Reward: {ep_reward:.2f} | "
                f"Mean c_ttc: {np.mean(ep_ttc_costs):.4f} | Mean c_lane: {np.mean(ep_lane_costs):.4f}"
            )


def parse_args():
    parser = argparse.ArgumentParser(description="Standalone JSRL + SAC-Lagrangian CARLA Trainer")
    parser.add_argument("-c", "--config", type=str, required=True, help="Path to YAML config file")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    trainer = TrainerFollowLaneSACLagrangianCarla(cfg)
    trainer.main()