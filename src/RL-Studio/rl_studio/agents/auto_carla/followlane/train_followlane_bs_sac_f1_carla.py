import logging
from datetime import datetime, timedelta
import glob
import time
import random

import numpy as np
# import pynvml
from typing import Callable
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecEnvWrapper
import numpy as np
from gymnasium import spaces

class DictSelectiveFrameStack(VecEnvWrapper):
    def __init__(self, venv, n_stack, stack_keys=None):
        self.venv = venv
        self.n_stack = n_stack
        self.stack_keys = stack_keys or ["image"]
        
        wrapped_obs_space = venv.observation_space
        assert isinstance(wrapped_obs_space, spaces.Dict), "DictSelectiveFrameStack only works with Dict observation spaces"
        
        new_spaces = wrapped_obs_space.spaces.copy()
        self.stacked_obs = {}
        self.n_channels = {}
        for key in self.stack_keys:
            space = new_spaces[key]
            # Assumes channels-first (C, H, W)
            self.n_channels[key] = space.shape[0]
            stack_shape = (self.n_channels[key] * n_stack, *space.shape[1:])
            new_spaces[key] = spaces.Box(
                low=np.repeat(space.low, n_stack, axis=0),
                high=np.repeat(space.high, n_stack, axis=0),
                dtype=space.dtype
            )
            # Internal buffer: (num_envs, stacked_channels, H, W)
            self.stacked_obs[key] = np.zeros((venv.num_envs, *stack_shape), dtype=space.dtype)
            
        super().__init__(venv, observation_space=spaces.Dict(new_spaces))

    def step_wait(self):
        observations, rewards, dones, infos = self.venv.step_wait()
        
        # 1. Handle terminal_observation in infos FIRST (using current stack state before update)
        for i, info in enumerate(infos):
            if "terminal_observation" in info:
                info["terminal_observation"] = self._stack_terminal_observation(info["terminal_observation"], i)

        # 2. Update the internal stacked buffer for the next step
        for key in self.stack_keys:
            n_c = self.n_channels[key]
            
            # For environments that are done, reset their history to 0 in the buffer
            # Note: VecFrameStack resets to 0 before the shift
            self.stacked_obs[key][dones] = 0
            
            # Shift historical frames left
            self.stacked_obs[key][:, :-n_c] = self.stacked_obs[key][:, n_c:]
            
            # Push new frame into the last channels
            # If done=True, observations[key] contains the FIRST frame of the NEW episode
            self.stacked_obs[key][:, -n_c:] = observations[key]
            
            # Update the observations dict that will be returned
            observations[key] = self.stacked_obs[key].copy()
            
        return observations, rewards, dones, infos

    def reset(self):
        observations = self.venv.reset()
        for key in self.stack_keys:
            self.stacked_obs[key].fill(0)
            n_c = self.n_channels[key]
            # Initialize the stack with the reset frame
            self.stacked_obs[key][:, -n_c:] = observations[key]
            observations[key] = self.stacked_obs[key].copy()
        return observations

    def _stack_terminal_observation(self, terminal_observation, env_index):
        """
        Stack the terminal observation (last frame of finished episode) with its history.
        """
        if not isinstance(terminal_observation, dict):
            return terminal_observation
        
        stacked_terminal_obs = terminal_observation.copy()
        for key in self.stack_keys:
            if key in terminal_observation:
                n_c = self.n_channels[key]
                # Combine historical frames from current buffer with the terminal frame
                stacked_terminal_obs[key] = np.concatenate(
                    (self.stacked_obs[key][env_index, n_c:], terminal_observation[key]), 
                    axis=0
                )
        return stacked_terminal_obs
from rl_studio.envs.carla.utils.logger import logger

# import mlflow
# import mlflow.sklearn
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import MlpExtractor
from rl_studio.agents.utilities.extract_reward_function import extract_reward_function

import torch as th
import torch.nn as nn

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import gymnasium as gym
import tensorflow as tf
from tqdm import tqdm
from rl_studio.agents.utilities.plot_npy_dataset import plot_rewards
from rl_studio.agents.utilities.push_git_repo import git_add_commit_push
from rl_studio.algorithms.utils import (
    save_actorcritic_baselines_model,
)
from stable_baselines3.common.callbacks import CallbackList

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.callbacks import EvalCallback
import torch

# from wandb.integration.sb3 import WandbCallback
# import wandb


from rl_studio.envs.carla.utils.modified_tensorboard import (
    ModifiedTensorBoard,
)


from rl_studio.agents.f1.loaders import (
    LoadAlgorithmParams,
    LoadEnvParams,
    LoadEnvVariablesSACCarla,
    LoadGlobalParams,
)
from rl_studio.agents.utils import (
    print_messages,
    render_params,
    save_dataframe_episodes,
    LoggingHandler,
)

from rl_studio.envs.gazebo.gazebo_envs import *
from rl_studio.envs.carla.carla_env import CarlaEnv
from rl_studio.agents.auto_carla.followlane.expert_demonstration import run_expert_warmup

from stable_baselines3 import SAC
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.logger import configure


try:
    sys.path.append(
        glob.glob(
            "../carla/dist/carla-*%d.%d-%s.egg"
            % (
                sys.version_info.major,
                sys.version_info.minor,
                "win-amd64" if os.name == "nt" else "linux-x86_64",
            )
        )[0]
    )
except IndexError:
    pass


# Function to update scatter plot with new data
def update_scatter_plot(ax, x, y, z, xlabel, ylabel, zlabel):
    ax.clear()
    ax.scatter(x, y, z)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_zlabel(zlabel)
    plt.draw()
    plt.pause(0.001)


# def collect_usage():
    # cpu_usage = psutil.cpu_percent(interval=None)  # Get CPU usage percentage
    # handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    # gpu_info = pynvml.nvmlDeviceGetUtilizationRates(handle)
    # gpu_usage = gpu_info.gpu
    # return cpu_usage, gpu_usage


class CustomPolicyNetwork(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=128):
        super(CustomPolicyNetwork, self).__init__(observation_space, features_dim)
        self.net = nn.Sequential(
            nn.Linear(observation_space.shape[0], 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, features_dim)
        )

    def forward(self, observations):
        return self.net(observations)

class BestAgentSelectionCallback(BaseCallback):
    """
    Evaluates the model across the active training towns and their configured spawn points.
    The mean cumulative reward is used as the primary metric to save the best model.
    """
    def __init__(self, eval_env, eval_freq=10000, save_path="./checkpoints", verbose=1):
        super(BestAgentSelectionCallback, self).__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.save_path = save_path
        self.best_mean_reward = -float('inf')

    def _get_eval_scenarios(self, unwrapped_env):
        # Extract active training towns
        training_towns = list(unwrapped_env.config.get("town", [])) or list(unwrapped_env.towns)
        spawn_points = unwrapped_env.config.get("spawn_points", {}) or {}
        eval_poses = unwrapped_env.config.get("eval_poses", {}) or {}

        scenarios = []
        for town in training_towns:
            town_key = "Town10HD" if town == "Town10" else town
            # Count available points in spawn_points or eval_poses
            num_points = 0
            if town_key in spawn_points and len(spawn_points[town_key]) > 0:
                num_points = len(spawn_points[town_key])
            elif town_key in eval_poses and len(eval_poses[town_key]) > 0:
                num_points = len(eval_poses[town_key])

            if num_points > 0:
                # Use all available poses up to 3 per training town for fast and robust validation
                for idx in range(min(num_points, 3)):
                    scenarios.append((town, idx))
            else:
                # Fallback to index 0
                scenarios.append((town, 0))

        if not scenarios:
            scenarios = [(training_towns[0] if training_towns else "Town04", 0)]
        return scenarios

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            logger.info("=" * 80)
            logger.info(f"===> STARTING BEST AGENT VALIDATION SELECTION (Step: {self.n_calls})")
            logger.info("=" * 80)

            # Save the original state of the training environment to restore exactly after eval
            try:
                unwrapped_env = self.eval_env.envs[0]
                orig_config_town = list(unwrapped_env.config.get("town", []))
                orig_towns = list(unwrapped_env.towns)
                orig_current_town_index = unwrapped_env.current_town_index
                orig_use_eval_pose = getattr(unwrapped_env, "use_eval_pose", False)
                orig_eval_spawn_point = getattr(unwrapped_env, "eval_spawn_point", None)
                has_saved_state = True
            except Exception as e:
                logger.warning(f"Could not save training environment state: {e}")
                has_saved_state = False

            scenarios = self._get_eval_scenarios(unwrapped_env) if has_saved_state else [("Town04", 0)]

            rewards = []
            for town, pose_idx in scenarios:
                logger.info(f"[EVAL] Target Training Town: {town} | Spawn Pose: {pose_idx} | Starting eval episode...")
                try:
                    self.eval_env.env_method("set_eval_town_and_pose", town, pose_idx)
                except Exception as e:
                    logger.warning(f"Could not configure eval environment: {e}")
                
                obs = self.eval_env.reset()

                # Run deterministic episode
                episode_reward = 0
                done = False
                while not done:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, reward, done_seq, info = self.eval_env.step(action)
                    episode_reward += reward[0] # VecEnv returns rewards as array
                    done = done_seq[0]
                
                logger.info(f"[EVAL] Episode complete. Cumulative Reward: {episode_reward:.2f}")
                rewards.append(episode_reward)
            
            mean_reward = np.mean(rewards)
            logger.info("=" * 80)
            logger.info(f"===> VALIDATION COMPLETE | Mean Reward across {len(scenarios)} training scenarios: {mean_reward:.2f}")
            logger.info("=" * 80)
            
            # Save if it's the new best agent
            if mean_reward > self.best_mean_reward:
                self.best_mean_reward = mean_reward
                os.makedirs(self.save_path, exist_ok=True)
                self.model.save(f"{self.save_path}/best_model.zip")
                logger.info(f"🏆 NEW BEST AGENT RECORDED! Mean Reward: {mean_reward:.2f} | Saved to: {self.save_path}/best_model.zip")
                logger.info("=" * 80)

            # Restore the original state of the training environment so training resumes on the correct maps
            if has_saved_state:
                try:
                    unwrapped_env.config["town"] = orig_config_town
                    unwrapped_env.towns = orig_towns
                    unwrapped_env.current_town_index = orig_current_town_index
                    unwrapped_env.use_eval_pose = orig_use_eval_pose
                    unwrapped_env.eval_spawn_point = orig_eval_spawn_point
                    logger.info("Successfully restored original training environment maps and pose configurations.")
                except Exception as e:
                    logger.warning(f"Could not restore training environment state: {e}")
                
        return True

class SACDiagnosticCallback(BaseCallback):
    """
    Callback for logging detailed reward components and environment metrics to TensorBoard.
    """
    def __init__(self, verbose=0):
        super(SACDiagnosticCallback, self).__init__(verbose)
        self.episode_rewards = []
        self.episode_v_components = []
        self.episode_d_rewards = []
        self.episode_v_eff_rewards = []
        self.episode_zig_zag_punish = []
        self.episode_deviations = []

    def _on_step(self) -> bool:
        # Extract info from the last step (VecEnv returns a list of dicts)
        if "reward" in self.locals:
            # Note: self.locals['reward'] is the reward for the current step
            pass
        
        # stable-baselines3 stores the last info dicts in self.locals['infos']
        infos = self.locals.get("infos")
        if infos:
            for info in infos:
                # These attributes are updated in followlane_carla_sb_3.py's rewards_easy
                # and stored in the 'car' object or directly in the env.
                # However, SB3 doesn't easily expose the env attributes here without unwrapping.
                # A better way is to check if the env passed them in the 'info' dict.
                
                # Check for the reward components we just modularized
                if "v_component" in info: # This would require env to put it in info dict
                    pass

        # Every 500 steps, sample a batch from the replay buffer and calculate Q-values for telemetry
        if self.n_calls % 500 == 0 and hasattr(self.model, "replay_buffer") and self.model.replay_buffer.size() > 0:
            try:
                # Sample a batch from replay buffer
                replay_data = self.model.replay_buffer.sample(batch_size=256)
                with th.no_grad():
                    # Get critic estimates
                    q1, q2 = self.model.critic(replay_data.observations, replay_data.actions)
                    q1_mean = th.mean(q1).item()
                    q2_mean = th.mean(q2).item()
                    q_diff_mean = th.mean(th.abs(q1 - q2)).item()
                    
                    # Log to TensorBoard under a "critic/" tab
                    self.logger.record("critic/q1_mean", q1_mean)
                    self.logger.record("critic/q2_mean", q2_mean)
                    self.logger.record("critic/q_disagreement_mean", q_diff_mean)
            except Exception as e:
                pass

        # Since we're using a DummyVecEnv, we can access the original env
        # Note: self.training_env might be wrapped (VecFrameStack/DictSelectiveFrameStack)
        try:
            # Safe unwrapping of any VecEnv wrappers (e.g. VecFrameStack) to get to the DummyVecEnv
            current_env = self.training_env
            while hasattr(current_env, 'venv'):
                current_env = current_env.venv
            root_env = current_env.envs[0]
            # Access the attributes from root_env directly (pure Python) or root_env.car (fallback)
            v_comp = getattr(root_env, 'v_component', getattr(root_env.car, 'v_component', 0.0) if hasattr(root_env, 'car') else 0.0)
            d_rew = getattr(root_env, 'd_reward', getattr(root_env.car, 'd_reward', 0.0) if hasattr(root_env, 'car') else 0.0)
            v_eff = getattr(root_env, 'v_eff_reward', getattr(root_env.car, 'v_eff_reward', 0.0) if hasattr(root_env, 'car') else 0.0)
            zz_punish = getattr(root_env, 'zig_zag_punish', getattr(root_env.car, 'zig_zag_punish', 0.0) if hasattr(root_env, 'car') else 0.0)
            center_dist = getattr(root_env, 'error', getattr(root_env.car, 'error', 0.0) if hasattr(root_env, 'car') else 0.0)

            self.logger.record("diag/v_component", v_comp)
            self.logger.record("diag/d_reward", d_rew)
            self.logger.record("diag/v_eff_reward", v_eff)
            self.logger.record("diag/zig_zag_punish", zz_punish)
            self.logger.record("diag/center_distance", center_dist)
            
            # Log physical speed of front vehicle dynamically
            front_car_spd = getattr(root_env, 'front_car_speed', 0.0)
            self.logger.record("episode/front_car_actual_speed_kmh", front_car_spd * 3.6)
            
            # Record SOTA ACC metric aggregates in a dedicated "acc/" tab
            self.logger.record("acc/collision_rate_percent", getattr(root_env, 'last_episode_collision_rate', 0.0))
            self.logger.record("acc/ttc_violation_rate_percent", getattr(root_env, 'last_episode_ttc_violation_rate', 0.0))
            self.logger.record("acc/min_ttc_seconds", getattr(root_env, 'last_episode_min_ttc', 10.0))
            self.logger.record("acc/spacing_rmse_meters", getattr(root_env, 'last_episode_spacing_rmse', 0.0))
            self.logger.record("acc/jerk_rmse_m_s3", getattr(root_env, 'last_episode_jerk_rmse', 0.0))
            self.logger.record("acc/swa_rate_rmse_rad_s", getattr(root_env, 'last_episode_swa_rate_rmse', 0.0))
            self.logger.record("acc/energy_loss_kj", getattr(root_env, 'last_episode_energy_loss_kj', 0.0))
            self.logger.record("acc/string_stability_ratio", getattr(root_env, 'last_episode_string_stability_ratio', 1.0))

            # Log geometric observation features for advanced telemetry/troubleshooting if available
            obs = getattr(root_env, 'last_observation', None)
            if obs is not None:
                names = ["velocity_norm", "steer_angle", "offset_5m", "offset_10m", "offset_20m", "offset_30m", "heading_5m", "heading_10m"]
                for idx, val in enumerate(obs):
                    if idx < len(names):
                        self.logger.record(f"observation/{names[idx]}", float(val))
                    else:
                        self.logger.record(f"observation/feature_{idx}", float(val))
        except Exception:
            pass

        return True

class PeriodicSaveCallback(BaseCallback):
    def __init__(self, env, params, save_path, save_freq=10000, verbose=1):
        super(PeriodicSaveCallback, self).__init__(verbose)
        self.save_path = save_path
        self.save_freq = save_freq
        self.step_count = 0
        self.env = env
        self.params = params

    def _init_callback(self) -> None:
        if self.save_path is not None:
            os.makedirs(self.save_path, exist_ok=True)

    def _on_step(self) -> bool:
        self.step_count += 1
        if self.step_count % self.save_freq == 0:
            model_save_path = os.path.join(self.save_path, f"model_{self.step_count}_steps_{time.strftime('%Y%m%d-%H%M%S')}")
            self.model.save(model_save_path)
            # date_time = time.strftime('%Y%m%d-%H%M%S')

            # mlflow.set_experiment("followlane_carla")
            # with mlflow.start_run(nested=True):
            #     mlflow.log_param("model_type", "sac_bs")
            #     mlflow.log_metric("avg_speed", self.env.last_avg_speed)
            #     mlflow.log_metric("max_speed", self.env.last_max_speed)
            #     mlflow.log_metric("deviation", self.env.episode_last_d_deviation)
            #     mlflow.log_metric("cum_reward", self.env.last_cum_reward)
            #     mlflow.set_tag("detection_mode", self.params["detection_mode"])
            #     mlflow.log_param("actions", self.params["actions"])
            #     mlflow.log_param("zig_zag_punish", self.params["zig_zag_punish"])
            #     mlflow.set_tag("running_mode", self.params["running_mode"])
            #     mlflow.log_param("datetime", date_time)
            #     mlflow.log_metric("last_episode_steps", self.env.last_steps)
            #     mlflow.log_metric("steps", self.step_count)
            #     mlflow.log_artifact(model_save_path + ".zip", artifact_path="saved_models")
            # mlflow.log_metric("gamma", self.env.episode_d_deviation)
            # mlflow.log_metric("tau", self.env.episode_d_deviation)
            # mlflow.log_metric("lr", self.env.episode_d_deviation)
            # mlflow.log_metric("d_importance", self.env.episode_d_deviation)
            # mlflow.log_metric("v_importance", self.env.episode_d_deviation)
            # mlflow.log_metric("high_vel_punish", self.env.episode_d_deviation)
            if self.verbose > 0:
                print(f"Saved model at step {self.step_count}")
        return True

class ExplorationRateCallback(BaseCallback):
    def __init__(self, tensorboard, stage=None, initial_exploration_rate=1.0,
                 exploration_min=0.03,
                 decay_rate=0.005,
                 initial_std_v=None,
                 initial_std_w=None,
                 decay_steps=1000, verbose=1):
        super(ExplorationRateCallback, self).__init__(verbose)
        self.min_exploration_rate = exploration_min
        self.decay_rate = decay_rate
        self.decay_steps = decay_steps
        self.current_step = 0
        self.tensorboard = tensorboard
        # Configure noise rates based on stage
        if stage in (None, "w"):
            self.w_initial = 0.4 if initial_std_w is None else initial_std_w
            self.v_initial = 0 if initial_std_v is None else initial_std_v
        elif stage == "v":
            self.w_initial = 0.1 if initial_std_w is None else initial_std_w
            self.v_initial = 0.3 if initial_std_v is None else initial_std_v
        else:
            self.w_initial = 0.3 if initial_std_w is None else initial_std_w
            self.v_initial = 0.6 if initial_std_v is None else initial_std_v

        self.w_exploration_rate = self.w_initial
        self.v_exploration_rate = self.v_initial
        self.n_actions = None  # Will be initialized at training start

    def _on_training_start(self):
        # Initialize number of actions and set initial action noise dynamically
        self.n_actions = self.model.action_space.shape[0]
        print(f"[RLSTUDIO-DEBUG] Callback training started: self.model.action_space: {self.model.action_space} | self.n_actions: {self.n_actions}")

        if self.n_actions == 1:
            sigma_array = np.array([self.v_exploration_rate])
        else:
            sigma_array = np.array([self.v_exploration_rate] + [self.w_exploration_rate])

        self.model.action_noise = NormalActionNoise(
            mean=np.zeros(self.n_actions),
            sigma=sigma_array
        )
        self.tensorboard.update_stats(std_dev_v=self.v_exploration_rate)
        self.tensorboard.update_stats(std_dev_w=self.w_exploration_rate)

        if self.verbose > 0:
            print(f"Training started: Initial exploration rates set to v={self.v_exploration_rate}, w={self.w_exploration_rate}")

    def _on_step(self) -> bool:
        self.current_step += 1

        if self.current_step % self.decay_steps == 0:
            # Decay exploration rates for first and subsequent actions
            self.v_exploration_rate = max(self.min_exploration_rate,
                                          self.v_exploration_rate - self.decay_rate)
            self.w_exploration_rate = max(self.min_exploration_rate,
                                          self.w_exploration_rate - self.decay_rate)

            # Update the action noise dynamically based on the number of actions
            if self.n_actions == 1:
                sigma_array = np.array([self.v_exploration_rate])
            else:
                sigma_array = np.array([self.v_exploration_rate] + [self.w_exploration_rate])

            self.model.action_noise = NormalActionNoise(
                mean=np.zeros(self.n_actions),
                sigma=sigma_array
            )

            self.tensorboard.update_stats(std_dev_v=self.v_exploration_rate)
            self.tensorboard.update_stats(std_dev_w=self.w_exploration_rate)

            # --- PERSIST THE NEWLY DECAYED VALUES ---
            import json
            try:
                with open("/tmp/rl_studio_current_std.json", "w") as f:
                    json.dump({"v_std": self.v_exploration_rate, "w_std": self.w_exploration_rate}, f)
            except Exception as e:
                print(f"Error saving decayed std dev values: {e}")

            if self.verbose > 0:
                print(f"Step {self.current_step}: Updated exploration rates to v={self.v_exploration_rate}, w={self.w_exploration_rate}")

        cycle = 1000
        active_phase = 800

        if (self.current_step % cycle) < active_phase and np.random.rand() < 0.5:
            if self.n_actions == 1:
                sigma_array = np.array([0.0])
            else:
                sigma_array = np.array([0.0, 0.0])
            self.model.action_noise = NormalActionNoise(
                mean=np.zeros(self.n_actions),
                sigma=sigma_array
            )
        else:
            if self.n_actions == 1:
                sigma_array = np.array([self.v_exploration_rate])
            else:
                sigma_array = np.array([self.v_exploration_rate] + [self.w_exploration_rate])
            self.model.action_noise = NormalActionNoise(
                mean=np.zeros(self.n_actions),
                sigma=sigma_array
            )

        return True



import torch
import torch.nn as nn
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import FlattenExtractor


class CustomActorCriticPolicy(ActorCriticPolicy): # No se esta usando ahora mismo!!!!
    def __init__(self, *args, **kwargs):
        super(CustomActorCriticPolicy, self).__init__(*args, **kwargs)

        # Define a custom flatten extractor
        #self.features_extractor = FlattenExtractor(self.observation_space)

        # Ensure the feature dimension is correctly calculated
        # self.feature_dim = int(torch.prod(torch.tensor(self.observation_space.shape)))

        # Optional: If feature_dim is not matching, add a linear layer to match
        # self.feature_transform = nn.Sequential(
        #    nn.Linear(self.feature_dim, 256),  # Transform to the correct size
        #    nn.ReLU()
        # )

        # Policy network
        self.action_net = nn.Sequential(
            #nn.Linear(256, 256),  # Hidden layer
            #nn.ReLU(),  # Intermediate activation
            #nn.Linear(256, 256),  # Hidden layer
            #nn.ReLU(),  # Intermediate activation
            #nn.Linear(256, 256),  # Hidden layer
            #nn.ReLU(),  # Intermediate activation
            #nn.Linear(256, self.action_space.shape[0]),  # Output layer
            self.action_net,
            nn.Tanh()  # Tanh activation for output layer
        )

        # Value network
        # self.value_net = nn.Sequential(
        #     nn.Linear(256, 256),  # Hidden layer for value function
        #     nn.ReLU(),  # Intermediate activation
        #     nn.Linear(256, 256),  # Hidden layer
        #     nn.ReLU(),  # Intermediate activation
        #     nn.Linear(256, 256),  # Hidden layer
        #     nn.ReLU(),  # Intermediate activation
        #     nn.Linear(256, 1)  # Output for value function
        # )

    # def calculate_log_probs(self, action_logits):
    #     # Assuming you have a mean and stddev for your actions
    #     # Use a normal distribution to compute log probabilities
    #     mean = action_logits  # or some transformation based on your model
    #     stddev = torch.exp(self.log_std)  # log_std should be a learnable parameter
    #
    #     # Create a normal distribution
    #     dist = torch.distributions.Normal(mean, stddev)
    #
    #     # Calculate log probabilities
    #     log_probs = dist.log_prob(action_logits)
    #     return log_probs.sum(dim=-1)

    # def forward(self, obs):
    #     features = self.features_extractor(obs)  # Extract features
    #     features_transformed = self.feature_transform(features)  # Transform features to expected size
    #     action_logits = self.action_net(features_transformed)  # Use the modified action_net
    #     value = self.value_net(features_transformed)  # Get the value using the transformed features
    #     log_probs = self.calculate_log_probs(action_logits)  # Implement this method based on your action space
    #     return action_logits, value, log_probs


def linear_schedule(initial_value: float) -> Callable[[float], float]:
    """
    Linear learning rate schedule.

    :param initial_value: Initial learning rate.
    :return: schedule that computes
      current learning rate depending on remaining progress
    """
    def func(progress_remaining: float) -> float:
        """
        Progress will decrease from 1 (beginning) to 0.

        :param progress_remaining:
        :return: current learning rate
        """
        return progress_remaining * initial_value

    return func

class TrainerFollowLaneSACCarla:
    """
    Mode: training
    Task: Follow Line
    Algorithm: sac
    Agent: F1
    Simulator: Gazebo
    Framework: TensorFlow
    """

    def __init__(self, config):

        # pynvml.nvmlInit()
        self.actor_loss = 0
        self.critic_loss = 0
        self.algoritmhs_params = LoadAlgorithmParams(config)
        self.env_params = LoadEnvParams(config)
        self.global_params = LoadGlobalParams(config)

        if self.global_params.enable_logs_episode:
            log_path = f"./logs_episode/{self.global_params.env_name}/sac/{time.strftime('%Y%m%d-%H%M%S')}.log"
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            file_handler = logging.FileHandler(log_path)
            file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
            logger.addHandler(file_handler)

        self.environment = LoadEnvVariablesSACCarla(config)
        logs_dir = f"{self.global_params.logs_tensorboard_dir}/{time.strftime('%Y%m%d-%H%M%S')}"
        self.tensorboard = ModifiedTensorBoard(
            log_dir=f"{logs_dir}/sac/overall"
        )

        self.environment.environment["tensorboard"] = self.tensorboard
        self.environment.environment["tensorboard_logs_dir"] = logs_dir
        self.environment.environment["compensated_inits"] = self.global_params.compensated_inits
        self.environment.environment["random_direction"] = self.global_params.random_direction
        self.environment.environment["random_speeds"] = self.global_params.random_speeds
        self.environment.environment["seed"] = self.global_params.seed
        self.environment.environment["algorithm_trained"] = "sac"

        self.loss = 0

        os.makedirs(f"{self.global_params.models_dir}", exist_ok=True)
        os.makedirs(f"{self.global_params.logs_dir}", exist_ok=True)
        os.makedirs(f"{self.global_params.metrics_data_dir}", exist_ok=True)
        os.makedirs(f"{self.global_params.metrics_graphics_dir}", exist_ok=True)

        self.env = gym.make(self.env_params.env_name, **self.environment.environment)

        self.exploration = self.algoritmhs_params.std_dev if self.global_params.mode != "inference" else 0
        self.n_actions = self.env.action_space.shape[-1]
        self.all_steps = 0
        self.current_max_reward = 0
        self.best_epoch = 0
        self.episodes_speed = []
        self.episodes_d_reward = []
        self.episodes_steer = []
        self.episodes_reward = []
        self.step_fps = []
        self.bad_perceptions = 0
        self.crash = 0

        self.all_steps_reward = []
        self.all_steps_velocity = []
        self.all_steps_steer = []
        self.all_steps_state0 = []
        self.all_steps_state11 = []

        self.cpu_usages = 0
        self.gpu_usages = 0

        # Dynamic State Size Calculation: [appended_states * 2 (x,y)] + [7 features]
        type(self.env.action_space)

        self.params = {
            "policy": "MlpPolicy",
            "learning_rate": self.environment.environment["critic_lr"],
            "gamma": self.algoritmhs_params.gamma,
            "total_timesteps": 5000000,
        }

        env = DummyVecEnv([lambda: self.env])

        # --- Init Agents ---
        if self.environment.environment["mode"] in ["inference", "retraining"]:
            actor_retrained_model = self.environment.environment['retrain_sac_tf_model_name']

            # --- WRAPPER SETUP: Check explicit "stacking" configuration parameter first ---
            is_stacking_enabled = self.environment.environment.get("stacking", None)

            if is_stacking_enabled is True:
                if isinstance(self.env.observation_space, spaces.Dict):
                    logger.info(
                        "Auto-Stack: Explicit 'stacking=True' with Dict space. Applying DictSelectiveFrameStack.")
                    env = DictSelectiveFrameStack(env, n_stack=3, stack_keys=["image"])
                else:
                    logger.info("Auto-Stack: Explicit 'stacking=True' with vector space. Applying VecFrameStack.")
                    env = VecFrameStack(env, n_stack=3)
            elif is_stacking_enabled is False:
                logger.info("Auto-Stack: Explicit 'stacking=False'. Skipping frame stacking wrappers.")
            else:
                # --- AUTO-DETECT COMPATIBLE WRAPPER FROM LOADED MODEL ---
                try:
                    temp_model = SAC.load(actor_retrained_model)
                    loaded_obs_space = temp_model.observation_space

                    if isinstance(loaded_obs_space, spaces.Dict):
                        image_shape = loaded_obs_space.spaces["image"].shape
                        vector_shape = loaded_obs_space.spaces["vector"].shape
                        env_vector_shape = self.env.observation_space.spaces["vector"].shape

                        if image_shape[0] == 9:
                            if vector_shape[0] == env_vector_shape[0] * 3:
                                logger.info("Auto-Stack: Detected old VecFrameStack. Applying VecFrameStack.")
                                env = VecFrameStack(env, n_stack=3)
                            else:
                                logger.info(
                                    "Auto-Stack: Detected new DictSelectiveFrameStack. Applying DictSelectiveFrameStack.")
                                env = DictSelectiveFrameStack(env, n_stack=3, stack_keys=["image"])
                    elif isinstance(loaded_obs_space, spaces.Box):
                        env_obs_shape = self.env.observation_space.shape
                        if env_obs_shape is not None and len(loaded_obs_space.shape) > 0 and len(env_obs_shape) > 0:
                            if loaded_obs_space.shape[0] == env_obs_shape[0] * 3:
                                logger.info("Auto-Stack: Detected Box VecFrameStack (3x). Applying VecFrameStack.")
                                env = VecFrameStack(env, n_stack=3)
                    del temp_model
                except Exception as e:
                    logger.warning(f"Auto-Stack: Could not pre-detect model space ({e}). Using default configuration.")
                    if self.environment.environment.get("env") in ["follow_lane_raw_yolop_cnn"]:
                        env = DictSelectiveFrameStack(env, n_stack=3, stack_keys=["image"])
                    elif self.environment.environment.get("env") == "follow_lane_carla_geometric":
                        env = VecFrameStack(env, n_stack=3)

            # CRITICAL: Force types in custom_objects to prevent 'str instead of int' errors 
            # if the saved model metadata was somehow corrupted or inconsistent.
            is_retraining = (self.environment.environment["mode"] == "retraining")
            retrain_learning_starts = int(self.environment.environment.get("learning_starts", 3000)) if is_retraining else 0

            custom_objects = {
                "observation_space": env.observation_space,
                "action_space": env.action_space,
                "buffer_size": int(500000),
                "learning_rate": float(self.environment.environment.get("critic_lr", 0.0003)),
                "learning_starts": retrain_learning_starts,
                "gamma": float(self.algoritmhs_params.gamma)
            }
            device_str = self.environment.environment.get("device") or "auto"
            if device_str == "gpu":
                device_str = "cuda"

            logger.info(f"Loading SAC model from {actor_retrained_model} on device {device_str}")
            self.sac_agent = SAC.load(
                actor_retrained_model,
                custom_objects=custom_objects,
                device=device_str
            )
            self.sac_agent.set_env(env)
            if is_retraining:
                self.sac_agent.learning_starts = retrain_learning_starts
                logger.info(f"[RETRAINING] Replay buffer warmup enabled: learning_starts set to {retrain_learning_starts} steps.")

                # Ensure configured learning rate takes effect on policy and critic optimizers
                new_lr = float(self.environment.environment.get("critic_lr", 0.0003))
                self.sac_agent.learning_rate = new_lr
                self.sac_agent.lr_schedule = lambda _: new_lr
                for optimizer_name in ["actor_optimizer", "critic_optimizer"]:
                    opt = getattr(self.sac_agent.policy, optimizer_name, None)
                    if opt is not None:
                        for param_group in opt.param_groups:
                            param_group["lr"] = new_lr
                if hasattr(self.sac_agent, "ent_coef_optimizer") and self.sac_agent.ent_coef_optimizer is not None:
                    for param_group in self.sac_agent.ent_coef_optimizer.param_groups:
                        param_group["lr"] = new_lr
                logger.info(f"[RETRAINING] Overrode optimizer learning rates to configured critic_lr: {new_lr}")
        else:
            # --- FRESH TRAINING: Setup wrapping based on "stacking" parameter ---
            if self.environment.environment.get("stacking", False):
                if isinstance(self.env.observation_space, spaces.Dict):
                    logger.info(
                        "Fresh Training: Stacking is enabled with Dict space. Applying DictSelectiveFrameStack.")
                    env = DictSelectiveFrameStack(env, n_stack=3, stack_keys=["image"])
                else:
                    logger.info("Fresh Training: Stacking is enabled with vector space. Applying VecFrameStack.")
                    env = VecFrameStack(env, n_stack=3)
            else:
                # Legacy hardcoded fallback for fresh training if "stacking" parameter is not set
                if self.environment.environment.get("env") == "follow_lane_raw_yolop_cnn":
                    env = DictSelectiveFrameStack(env, n_stack=3, stack_keys=["image"])
                elif self.environment.environment.get("env") == "follow_lane_carla_geometric":
                    env = VecFrameStack(env, n_stack=3)

            # Assuming `self.params` and `self.global_params` are defined properly
            if type(env.observation_space).__name__ == 'Dict':
                policy_type = 'MultiInputPolicy'
            elif hasattr(env.observation_space, 'shape') and env.observation_space.shape is not None and len(
                    env.observation_space.shape) == 3:
                policy_type = 'CnnPolicy'
            else:
                policy_type = 'MlpPolicy'

            # CnnPolicy uses a NatureCNN feature extractor by default, which outputs 512 features
            # The net_arch applies to the MLP layers after the feature extractor
            policy_kwargs = dict(
                net_arch=dict(
                    pi=self.global_params.net_arch,
                    qf=self.global_params.net_arch
                )
            )

            self.sac_agent = SAC(
                policy_type,
                env,
                policy_kwargs=policy_kwargs,
                learning_rate=self.params["learning_rate"],
                buffer_size=int(self.algoritmhs_params.replay_memory_size),
                batch_size=256,
                tau=0.002,
                ent_coef='auto_0.05',
                target_entropy='auto',
                gamma=self.params["gamma"],
                train_freq=2,
                verbose=0,
                seed=self.global_params.seed,
                device="cuda" if self.environment.environment.get("device",
                                                                  "auto") == "gpu" else self.environment.environment.get(
                    "device", "auto")
            )

        logger.info(self.sac_agent.policy)
        logger.info(
            f"[RLSTUDIO-DEBUG] self.env.action_space: {self.env.action_space} | env.action_space: {env.action_space} | agent.action_space: {self.sac_agent.action_space}")
        agent_logger = configure(f"{logs_dir}/sac/sb3", ["stdout", "tensorboard"])
        # agent_logger = configure(agent_log_file, ["tensorboard"])

        self.sac_agent.set_logger(agent_logger)
        random.seed(self.global_params.seed)
        np.random.seed(self.global_params.seed)
        tf.compat.v1.random.set_random_seed(self.global_params.seed)
        th.manual_seed(self.global_params.seed)
        if th.cuda.is_available():
            th.cuda.manual_seed_all(self.global_params.seed)
            th.backends.cudnn.deterministic = True
            th.backends.cudnn.benchmark = False

    def main(self):
        hyperparams = self.tensorboard.get_hparams(self.algoritmhs_params,
                                                   self.environment,
                                                   self.global_params)
        all_config = self.tensorboard.combine_attributes(self.algoritmhs_params,
                                                         self.environment,
                                                         self.global_params)
        reward_filename = f"{os.getcwd()}/envs/carla/followlane/followlane_carla_sb_3.py"
        reward_method = 'rewards_easy'
        reward_function = extract_reward_function(reward_filename, reward_method)
        all_config['reward_function'] = reward_function

        self.tensorboard.update_hpparams(hyperparams)
        self.tensorboard.update_hyperparams(all_config)
        # run = wandb.init(
        #     project="rl-follow-lane",
        #     config=self.params,
        #     sync_tensorboard=True,
        # )

        exploration_rate_callback = ExplorationRateCallback(self.tensorboard,
                                                            stage=self.environment.environment.get("stage"),
                                                            initial_exploration_rate=self.exploration,
                                                            initial_std_v=self.global_params.initial_std_v,
                                                            initial_std_w=self.global_params.initial_std_w,
                                                            decay_rate= self.global_params.decrease_substraction,
                                                            decay_steps=self.global_params.steps_to_decrease,
                                                            exploration_min=self.global_params.decrease_min,
                                                            verbose=1)
        # Construct the evaluation environment wrapper identical to training
        eval_env = DummyVecEnv([lambda: self.env])
        if self.environment.environment.get("stacking", False):
            if isinstance(self.env.observation_space, spaces.Dict):
                logger.info("Fresh Training/Evaluation: Stacking is enabled with Dict space. Applying DictSelectiveFrameStack to eval_env.")
                eval_env = DictSelectiveFrameStack(eval_env, n_stack=3, stack_keys=["image"])
            else:
                logger.info("Fresh Training/Evaluation: Stacking is enabled with vector space. Applying VecFrameStack to eval_env.")
                eval_env = VecFrameStack(eval_env, n_stack=3)
        else:
            # Legacy hardcoded fallback for fresh training if "stacking" parameter is not set
            if self.environment.environment.get("env") == "follow_lane_raw_yolop_cnn":
                eval_env = DictSelectiveFrameStack(eval_env, n_stack=3, stack_keys=["image"])
            elif self.environment.environment.get("env") == "follow_lane_carla_geometric":
                eval_env = VecFrameStack(eval_env, n_stack=3)

        # Custom BestAgentSelectionCallback: evaluates on 6 scenarios and saves the highest-rewarding weights
        # Frequency is controlled dynamically by 'save_every_step' from the YAML config.
        eval_callback = BestAgentSelectionCallback(
            eval_env,
            eval_freq=10000,
            save_path=f"{self.global_params.models_dir}/{time.strftime('%Y%m%d-%H%M%S')}"
        )

        params = {
            "detection_mode": self.environment.environment["detection_mode"],
            "actions": self.global_params.actions_set,
            "zig_zag_punish": self.environment.environment["punish_zig_zag_value"],
            "running_mode": self.environment.environment["mode"],
        }
        periodic_save_callback = PeriodicSaveCallback(
            env = self.env,
            params = params,
            save_path=f"{self.global_params.models_dir}/{time.strftime('%Y%m%d-%H%M%S')}",
            save_freq=self.env_params.save_every_step,
            verbose=1
        )

        if self.environment.environment["mode"] in ["inference"]:
            # Construct the evaluation environment wrapper identical to training
            eval_env = DummyVecEnv([lambda: self.env])
            
            # AUTO-STACK DETECTION: Check if the loaded model expects stacked frames/observations
            # This prevents shape mismatches during inference of models trained with different settings.
            try:
                if type(self.sac_agent.observation_space).__name__ == "Dict":
                    image_shape = self.sac_agent.observation_space["image"].shape
                    if len(image_shape) > 0 and image_shape[0] == 9:
                        eval_env = DictSelectiveFrameStack(eval_env, n_stack=3, stack_keys=["image"])
                        logger.info("Auto-Stack: Model expects 9 image channels. Frame stacking ENABLED (DictSelectiveFrameStack) for inference.")
                    else:
                        logger.info("Auto-Stack: Frame stacking DISABLED (Dict space) for inference.")
                else:
                    obs_shape = self.sac_agent.observation_space.shape
                    env_obs_shape = self.env.observation_space.shape
                    if obs_shape is not None and env_obs_shape is not None and len(obs_shape) > 0 and len(env_obs_shape) > 0:
                        if obs_shape[0] == env_obs_shape[0] * 3:
                            eval_env = VecFrameStack(eval_env, n_stack=3)
                            logger.info("Auto-Stack: Model expects 3x stacked vector observations. Frame stacking ENABLED (VecFrameStack) for inference.")
                        else:
                            logger.info(f"Auto-Stack: Model expects {obs_shape[0]} features (raw env has {env_obs_shape[0]}). Frame stacking DISABLED for inference.")
            except Exception as e:
                logger.warning(f"Auto-Stack: Could not determine expected channels ({e}). Defaulting to non-stacked.")
                
            self.evaluate_ddpg_agent(eval_env, self.sac_agent, 10000, 2000)
            return  # Stop execution after inference

        callbacks_to_add = [
            periodic_save_callback,
            eval_callback,
            SACDiagnosticCallback()
        ]

        if self.global_params.steps_to_decrease < 100000:
            print("Added exploration callback!")
            callbacks_to_add.append(exploration_rate_callback)

        callback_list = CallbackList(
            callbacks_to_add
        )

        total_steps = self.params["total_timesteps"]
        expert_demo = self.environment.environment.get("expert_demonstration", False)
        mode = self.environment.environment.get("mode", "")
        if expert_demo or mode == "expert_demonstration":
            expert_warmup_steps = int(self.environment.environment.get("expert_warmup_steps", 30000))
            expert_pretrain_steps = int(self.environment.environment.get("expert_pretrain_steps", 10000))
            expert_speed_diff = float(self.environment.environment.get("expert_speed_diff", -10))

            warmup_env = self.sac_agent.get_env() if hasattr(self.sac_agent, "get_env") and self.sac_agent.get_env() is not None else self.env
            run_expert_warmup(
                env=warmup_env,
                agent=self.sac_agent,
                num_warmup_steps=expert_warmup_steps,
                pretrain_steps=expert_pretrain_steps,
                target_speed_diff=expert_speed_diff,
            )
            total_steps += expert_warmup_steps

        self.sac_agent.learn(
            total_timesteps=total_steps,
            callback=callback_list,
            reset_num_timesteps=False,
        )

        # self.env.close()

    def evaluate_ddpg_agent(self, env, agent, num_episodes, num_steps):
        # Reset ONCE before starting all evaluation episodes
        obs = env.reset()

        for episode in range(num_episodes):
            done = False
            episode_reward = 0
            step = 0

            while not done and step < num_steps:
                step += 1
                # Use the agent to predict the action without learning (no training)
                action, _states = agent.predict(obs, deterministic=True)

                if step == 10:
                    stacked_obs = obs[0]
                    # Print the newest 26-element frame (last 26 elements of 78)
                    newest_frame = stacked_obs[-26:]
                    print(
                        f"\n[RLSTUDIO-DEBUG] Step: 10 | Action: {action[0].tolist()} | Newest Frame (26 elements): {newest_frame.tolist()}\n")

                # Take the action in the environment (VecEnv returns 4 items)
                obs, rewards, dones, infos = env.step(action)

                episode_reward += rewards[0]
                done = dones[0]

            print(f"Episode {episode + 1}: Total Reward = {episode_reward}")
            # NOTE: Do NOT call env.reset() here!
            # When dones[0] was True, VecEnv automatically reset the environment
            # and `obs` is already holding the fresh reset observation for the next episode.
