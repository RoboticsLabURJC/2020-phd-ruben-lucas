# This file contains all clasess to parser parameters from config.yaml into training RL


# Terminology Homogenization Mapping (New Cohesive Names -> Legacy Internal Names)
BACKBONE_MAPPING = {
    'yolop_v1': 'yolop',
    'yolop_v2': 'yolop_v2',
    'segformer_hybrid': 'segformer',
    'segformer_lines': 'segformer_lines'
}

STRATEGY_MAPPING = {
    'hybrid_tracking': 'yolop_v1',
    'clean_optimized_tracking': 'yolop_v1_clean_optimized',
    'drivable_only_tracking': 'yolop_v1_drivable',
    'raw_line_tracking': 'yolop_v1_raw'
}

def load_common_env_params(environment, config):
    ###### Hot Reload
    environment["debug_waypoints"] = config["hot_reload_settings"].get("debug_waypoints", False)
    environment["show_monitoring"] = config["hot_reload_settings"].get("show_monitoring")
    environment["visualize"] = config["hot_reload_settings"].get("visualize", True)
    environment["enable_gui"] = config["hot_reload_settings"].get("enable_gui", config["hot_reload_settings"].get("visualize", True))
    
    # Load and map network_backbone with backward compatibility
    backbone = config["settings"].get("network_backbone", config["settings"].get("perception_model", "yolop"))
    environment["perception_model"] = BACKBONE_MAPPING.get(backbone, backbone)

    # Speed Planner selection (supporting settings override or environment config)
    v_env_set = config["settings"].get("environment_set", "carla_environments")
    v_env = config["settings"].get("env", "follow_lane")
    
    environment["v_goal_planner"] = config["settings"].get(
        "v_goal_planner",
        config.get(v_env_set, {}).get(v_env, {}).get("v_goal_planner", "default")
    )
    environment["reward_mode"] = config["settings"].get(
        "reward_mode",
        config.get(v_env_set, {}).get(v_env, {}).get("reward_mode", "default")
    )

    # Telemetry logging switch
    environment["show_telemetry"] = config["settings"].get("show_telemetry", False)
    
    # Custom perception bypass parameters
    environment["filter_noise"] = config["settings"].get("filter_noise", False)
    environment["smooth_output"] = config["settings"].get("smooth_output", False)
    environment["delay_compensation"] = config["settings"].get("delay_compensation", False)
    environment["randomize_action_delay"] = config["settings"].get("randomize_action_delay", False)
    environment["min_action_delay"] = config["settings"].get("min_action_delay", 0.0)
    environment["max_action_delay"] = config["settings"].get("max_action_delay", 0.0)
    environment["town_switch_interval"] = config["settings"].get("town_switch_interval", 5)
    environment["center_is_current"] = config["settings"].get("center_is_current", False)
    environment["postprocessing_strategy"] = config["settings"].get(
        "postprocessing_strategy",
        config.get(v_env_set, {}).get(v_env, {}).get("postprocessing_strategy", "yolop")
    )
    environment["camera_fov"] = config["settings"].get("camera_fov", 90)
    environment["camera_width"] = config["settings"].get("camera_width", 640)
    environment["camera_height"] = config["settings"].get("camera_height", 512)
    environment["camera_x"] = config["settings"].get("camera_x", -2.0)
    environment["camera_y"] = config["settings"].get("camera_y", 0.0)
    environment["camera_z"] = config["settings"].get("camera_z", 3.0)
    environment["camera_pitch"] = config["settings"].get("camera_pitch", -3.0)
    environment["camera_yaw"] = config["settings"].get("camera_yaw", 0.0)
    environment["camera_roll"] = config["settings"].get("camera_roll", 0.0)

    # JSRL Guide Policy parameters
    environment["master_used_drivable_fallback"] = config["settings"].get(
        "master_used_drivable_fallback",
        config.get(v_env_set, {}).get(v_env, {}).get("master_used_drivable_fallback", False)
    )
    environment["use_bev_metric_obs"] = config["settings"].get(
        "use_bev_metric_obs",
        config.get(v_env_set, {}).get(v_env, {}).get("use_bev_metric_obs", True)
    )
    environment["use_legacy_perfect_obs"] = config["settings"].get(
        "use_legacy_perfect_obs",
        config.get(v_env_set, {}).get(v_env, {}).get("use_legacy_perfect_obs", False)
    )
    environment["use_v_lead_obs"] = config["settings"].get(
        "use_v_lead_obs",
        config.get(v_env_set, {}).get(v_env, {}).get("use_v_lead_obs", False)
    )
    environment["lidar_max_distance"] = config["settings"].get(
        "lidar_max_distance",
        config.get(v_env_set, {}).get(v_env, {}).get("lidar_max_distance", 50.0)
    )
    environment["jsrl_guide_mode"] = config["settings"].get(
        "jsrl_guide_mode",
        config.get(v_env_set, {}).get(v_env, {}).get("jsrl_guide_mode", "tm")
    )
    environment["jsrl_guide_model_path"] = config["settings"].get(
        "jsrl_guide_model_path",
        config.get(v_env_set, {}).get(v_env, {}).get("jsrl_guide_model_path", "")
    )
    environment["jsrl_initial_horizon"] = config["settings"].get(
        "jsrl_initial_horizon",
        config.get(v_env_set, {}).get(v_env, {}).get("jsrl_initial_horizon", 250)
    )
    environment["jsrl_horizon_step"] = config["settings"].get(
        "jsrl_horizon_step",
        config.get(v_env_set, {}).get(v_env, {}).get("jsrl_horizon_step", 50)
    )
    environment["jsrl_tm_speed_diff"] = config["settings"].get(
        "jsrl_tm_speed_diff",
        config.get(v_env_set, {}).get(v_env, {}).get("jsrl_tm_speed_diff", -10.0)
    )
    environment["ttc_constraint_thresh"] = config["settings"].get(
        "ttc_constraint_thresh",
        config.get(v_env_set, {}).get(v_env, {}).get("ttc_constraint_thresh", 3.0)
    )
    environment["d_standstill_min"] = config["settings"].get(
        "d_standstill_min",
        config.get(v_env_set, {}).get(v_env, {}).get("d_standstill_min", 4.0)
    )
    environment["t_headway_des"] = config["settings"].get(
        "t_headway_des",
        config.get(v_env_set, {}).get(v_env, {}).get("t_headway_des", 1.5)
    )
    environment["lane_tolerance_m"] = config["settings"].get(
        "lane_tolerance_m",
        config.get(v_env_set, {}).get(v_env, {}).get("lane_tolerance_m", 0.35)
    )
    environment["ttc_cost_limit"] = config["settings"].get(
        "ttc_cost_limit",
        config.get(v_env_set, {}).get(v_env, {}).get("ttc_cost_limit", 0.05)
    )
    environment["lane_cost_limit"] = config["settings"].get(
        "lane_cost_limit",
        config.get(v_env_set, {}).get(v_env, {}).get("lane_cost_limit", 0.05)
    )
    environment["lambda_init"] = config["settings"].get(
        "lambda_init",
        config.get(v_env_set, {}).get(v_env, {}).get("lambda_init", 0.5)
    )
    environment["lambda_lr"] = config["settings"].get(
        "lambda_lr",
        config.get(v_env_set, {}).get(v_env, {}).get("lambda_lr", 0.001)
    )

    # Safety Shield parameters (Wang & Althoff, 2024 / Alshiekh et al., 2018)
    environment["shield_d_margin"] = config["settings"].get("shield_d_margin", 4.0)
    environment["shield_tau"] = config["settings"].get("shield_tau", 1.2)
    environment["shield_a_brake_max"] = config["settings"].get("shield_a_brake_max", 5.0)
    environment["shield_a_max"] = config["settings"].get("shield_a_max", 3.0)
    environment["shield_intervention_penalty"] = config["settings"].get("shield_intervention_penalty", 0.5)

    # Expert Demonstration (Replay Buffer Seeding) parameters
    expert_cfg = config["settings"].get("expert_demonstration", {})
    if isinstance(expert_cfg, dict):
        environment["expert_demonstration"] = (config["settings"].get("mode") == "expert_demonstration") or expert_cfg.get("enabled", False)
        environment["expert_warmup_steps"] = expert_cfg.get("num_warmup_steps", config["settings"].get("expert_warmup_steps", 30000))
        environment["expert_pretrain_steps"] = expert_cfg.get("pretrain_epochs", config["settings"].get("expert_pretrain_steps", 10000))
        environment["expert_speed_diff"] = expert_cfg.get("target_speed_diff", config["settings"].get("expert_speed_diff", -10))
    else:
        environment["expert_demonstration"] = (config["settings"].get("mode") == "expert_demonstration") or bool(expert_cfg)
        environment["expert_warmup_steps"] = config["settings"].get("expert_warmup_steps", 30000)
        environment["expert_pretrain_steps"] = config["settings"].get("expert_pretrain_steps", 10000)
        environment["expert_speed_diff"] = config["settings"].get("expert_speed_diff", -10)


class LoadAlgorithmParams:
    """
    Retrieves Algorithm params
    """

    def __init__(self, config):
        algorithm = config["settings"]["algorithm"]
        if algorithm in ("sac", "sac_2", "sac_jsrl"):
            algo_key = "sac" if (algorithm == "sac_jsrl" and "sac_jsrl" not in config.get("algorithm", {})) else algorithm
            algo_dict = config.get("algorithm", {}).get(algo_key, {})
            self.gamma = algo_dict.get("gamma", 0.99)
            self.std_dev = algo_dict.get("std_dev", config.get("settings", {}).get("initial_std_w", 0.15))
            self.model_name = algo_dict.get("model_name", "sac_model")
            self.episodes_update = algo_dict.get("episodes_update", 0)
            self.actor_lr = algo_dict.get("actor_lr", 0.0001)
            self.critic_lr = algo_dict.get("critic_lr", 0.0002)
            self.tau = algo_dict.get("tau", 0.002)
            self.replay_memory_size = algo_dict.get("replay_memory_size", 50000)

        if algorithm in ("ddpg", "ddpg_2", "td3"):
            algo_dict = config.get("algorithm", {}).get(algorithm, {})
            self.gamma = algo_dict.get("gamma", 0.99)
            self.tau = algo_dict.get("tau", 0.002)
            self.std_dev = algo_dict.get("std_dev", config.get("settings", {}).get("initial_std_w", 0.15))
            self.model_name = algo_dict.get("model_name", f"{algorithm}_model")
            self.buffer_capacity = algo_dict.get("buffer_capacity", 50000)
            self.batch_size = algo_dict.get("batch_size", 256)
            self.critic_lr = algo_dict.get("critic_lr", 0.0002)
            self.policy_delay = algo_dict.get("policy_delay", 1)
            self.policy_noise = algo_dict.get("policy_noise", 0.0)

        if algorithm == "ppo_continuous":
            algo_dict = config.get("algorithm", {}).get("ppo", {})
            self.gamma = algo_dict.get("gamma", 0.99)
            self.std_dev = algo_dict.get("std_dev", config.get("settings", {}).get("initial_std_w", 0.15))
            self.model_name = algo_dict.get("model_name", "ppo_model")
            self.episodes_update = algo_dict.get("episodes_update", 0)
            self.batch_size = algo_dict.get("batch_size", 256)
            self.actor_lr = algo_dict.get("actor_lr", 0.0001)
            self.critic_lr = algo_dict.get("critic_lr", 0.0002)
            self.epsilon = algo_dict.get("epsilon", 0.2)
            self.ent_coef = algo_dict.get("ent_coef", 0.02)

        if algorithm == "a2c":
            self.gamma = config["algorithm"]["a2c"]["gamma"]
            self.std_dev = config["algorithm"]["a2c"]["std_dev"]
            self.model_name = config["algorithm"]["a2c"]["model_name"]
            self.episodes_update = config["algorithm"]["a2c"]["episodes_update"]
            self.actor_lr = config["algorithm"]["a2c"]["actor_lr"]
            self.critic_lr = config["algorithm"]["a2c"]["critic_lr"]
            self.epsilon = config["algorithm"]["a2c"]["epsilon"]

        elif algorithm == "manual":
            self.model_name = config["algorithm"]["manual"]["model_name"]
            self.episodes_update = config["algorithm"]["manual"]["episodes_update"]

        elif algorithm == "dqn":
            self.alpha = config["algorithm"]["dqn"]["alpha"]
            self.gamma = config["algorithm"]["dqn"]["gamma"]
            self.epsilon = config["algorithm"]["dqn"]["epsilon"]
            self.epsilon_discount = config["algorithm"]["dqn"]["epsilon_discount"]
            self.epsilon_min = config["algorithm"]["dqn"]["epsilon_min"]
            self.model_name = config["algorithm"]["dqn"]["model_name"]
            self.replay_memory_size = config["algorithm"]["dqn"]["replay_memory_size"]
            self.min_replay_memory_size = config["algorithm"]["dqn"][
                "min_replay_memory_size"
            ]
            self.minibatch_size = config["algorithm"]["dqn"]["minibatch_size"]
            self.update_target_every = config["algorithm"]["dqn"]["update_target_every"]
            self.memory_fraction = config["algorithm"]["dqn"]["memory_fraction"]
            self.buffer_capacity = config["algorithm"]["dqn"]["buffer_capacity"]
            self.batch_size = config["algorithm"]["dqn"]["batch_size"]

        elif algorithm == "qlearn":
            self.alpha = config["algorithm"]["qlearn"]["alpha"]
            self.gamma = config["algorithm"]["qlearn"]["gamma"]
            self.epsilon = config["algorithm"]["qlearn"]["epsilon"]
            self.epsilon_min = config["algorithm"]["qlearn"]["epsilon_min"]


class LoadEnvParams:
    """
    Retrieves environment parameters: Gazebo, Carla, OpenAI...
    """

    def __init__(self, config):
        if config["settings"]["simulator"] == "gazebo":
            self.env = config["settings"]["env"]
            self.env_name = config["gazebo_environments"][self.env]["env_name"]
            self.model_state_name = config["gazebo_environments"][self.env][
                "model_state_name"
            ]
            self.total_episodes = config["settings"]["total_episodes"]
            self.training_time = config["settings"]["training_time"]
            self.save_episodes = config["gazebo_environments"][self.env][
                "save_episodes"
            ]
            self.save_every_step = config["gazebo_environments"][self.env][
                "save_every_step"
            ]
            self.estimated_steps = config["gazebo_environments"][self.env][
                "estimated_steps"
            ]

        elif config["settings"]["simulator"] == "carla":
            self.env = config["settings"]["env"]
            self.env_name = config["carla_environments"][self.env]["env_name"]
            self.total_episodes = config["settings"]["total_episodes"]
            self.training_time = config["settings"]["training_time"]
            self.save_episodes = config["carla_environments"][self.env]["save_episodes"]
            self.save_every_step = config["carla_environments"][self.env][
                "save_every_step"
            ]
            self.estimated_steps = config["carla_environments"][self.env][
                "estimated_steps"
            ]



class LoadGlobalParams:
    """
    Retrieves Global params from config.yaml
    """

    def __init__(self, config):
        self.stats = {}  # epoch: steps
        self.states_counter = {}
        self.states_reward = {}
        self.ep_rewards = []
        self.actions_rewards = {
            "episode": [],
            "step": [],
            "v": [],
            "w": [],
            "reward": [],
            "center": [],
        }
        self.aggr_ep_rewards = {
            "episode": [],
            "avg": [],
            "max": [],
            "min": [],
            "epoch_training_time": [],
        }
        self.best_current_epoch = {
            "best_epoch": [],
            "highest_reward": [],
            "best_step": [],
            "best_epoch_training_time": [],
            "current_total_training_time": [],
        }
        self.settings = config["settings"]
        self.mode = config["settings"]["mode"]
        self.task = config["settings"]["task"]
        self.algorithm = config["settings"]["algorithm"]
        self.agent = config["settings"]["agent"]
        self.framework = config["settings"]["framework"]
        self.env_name = config["settings"]["env"]
        models_algo = "sac" if self.algorithm == "sac_jsrl" else self.algorithm

        self.environment_set = config["settings"]["environment_set"]
        strategy = config[self.environment_set][self.env_name].get("postprocessing_strategy", config[self.environment_set][self.env_name].get("detection_mode", "yolop_v1"))

        self.models_dir = f"{config['settings']['models_dir']}/{models_algo}/{self.env_name}_{models_algo}_{config['settings']['agent']}_{config['settings']['framework']}/{strategy}"
        self.logs_tensorboard_dir = f"{config['settings']['logs_dir']}/{config['settings']['mode']}/{models_algo}/{self.env_name}_{models_algo}_{config['settings']['agent']}_{config['settings']['framework']}/TensorBoard"
        self.logs_dir = f"{config['settings']['logs_dir']}/{config['settings']['mode']}/{models_algo}/{self.env_name}_{models_algo}_{config['settings']['agent']}_{config['settings']['framework']}/logs"
        self.metrics_data_dir = f"{config['settings']['metrics_dir']}/{config['settings']['mode']}/{models_algo}/{self.env_name}_{models_algo}_{config['settings']['agent']}_{config['settings']['framework']}/data"
        self.metrics_graphics_dir = f"{config['settings']['metrics_dir']}/{config['settings']['mode']}/{models_algo}/{self.env_name}_{models_algo}_{config['settings']['agent']}_{config['settings']['framework']}/graphics"
        self.recorders_carla_dir = f"{config['settings']['recorder_carla_dir']}/{config['settings']['mode']}/{models_algo}/{self.env_name}_{models_algo}_{config['settings']['agent']}_{config['settings']['framework']}"
        self.training_time = config["settings"]["training_time"]
        self.enable_logs_episode = config["settings"].get("enable_logs_episode", True)
        ####### States
        self.states = config["settings"]["states"]
        self.states_set = config["states"][self.states]
        ####### Actions
        self.actions = config["settings"]["actions"]
        self.actions_set = config["actions"][self.actions]
        ####### Rewards
        self.rewards = config["settings"]["rewards"]
        ###### Exploration
        self.steps_to_decrease = config["settings"]["steps_to_decrease"]
        self.initial_std_v = config["settings"].get("initial_std_v")
        self.initial_std_w = config["settings"].get("initial_std_w")
        self.net_arch = config["settings"].get("net_arch", [128, 128, 128, 128, 128])
        self.compensated_inits = config["settings"].get("compensated_inits", True)
        self.random_speeds = config["settings"].get("random_speeds", True)
        self.random_direction = config["settings"].get("random_direction", True)
        self.decrease_substraction = config["settings"]["decrease_substraction"]
        self.decrease_min = config["settings"]["decrease_min"]
        self.normalize = config["settings"].get("normalize", True)
        self.seed = config["settings"].get("seed", 1)


class LoadEnvVariablesDQNGazebo:
    """
    ONLY FOR DQN algorithm
    Creates a new variable 'environment', which contains values to Gazebo env, Carla env ...
    """

    def __init__(self, config) -> None:
        """environment variable for reset(), step() methods"""
        self.environment_set = config["settings"]["environment_set"]
        self.env = config["settings"]["env"]
        self.agent = config["settings"]["agent"]
        self.states = config["settings"]["states"]
        self.actions = config["settings"]["actions"]
        self.actions_set = config["actions"][self.actions]
        self.rewards = config["settings"]["rewards"]
        ##### environment variable
        self.environment = {}
        self.environment["agent"] = config["settings"]["agent"]
        self.environment["algorithm"] = config["settings"]["algorithm"]
        self.environment["task"] = config["settings"]["task"]
        self.environment["framework"] = config["settings"]["framework"]
        self.environment["model_state_name"] = config[self.environment_set][self.env][
            "model_state_name"
        ]
        # Training/inference
        self.environment["mode"] = config["settings"]["mode"]
        self.environment["learning_starts"] = config["settings"].get("learning_starts", 3000)
        self.environment["expert_demonstration"] = (config["settings"]["mode"] == "expert_demonstration") or config["settings"].get("expert_demonstration", False)
        self.environment["retrain_dqn_tf_model_name"] = config["retraining"]["dqn"][
            "retrain_dqn_tf_model_name"
        ]
        self.environment["inference_dqn_tf_model_name"] = config["inference"]["dqn"][
            "inference_dqn_tf_model_name"
        ]

        # Env
        self.environment["env"] = config["settings"]["env"]
        self.environment["circuit_name"] = config[self.environment_set][self.env][
            "circuit_name"
        ]
        self.environment["launchfile"] = config[self.environment_set][self.env][
            "launchfile"
        ]
        self.environment["environment_folder"] = config[self.environment_set][self.env][
            "environment_folder"
        ]
        self.environment["robot_name"] = config[self.environment_set][self.env][
            "robot_name"
        ]
        self.environment["estimated_steps"] = config[self.environment_set][self.env][
            "estimated_steps"
        ]
        self.environment["alternate_pose"] = config[self.environment_set][self.env][
            "alternate_pose"
        ]
        self.environment["sensor"] = config[self.environment_set][self.env]["sensor"]
        self.environment["gazebo_start_pose"] = [
            config[self.environment_set][self.env]["circuit_positions_set"][0]
        ]
        self.environment["gazebo_random_start_pose"] = config[self.environment_set][
            self.env
        ]["circuit_positions_set"]
        self.environment["telemetry_mask"] = config[self.environment_set][self.env][
            "telemetry_mask"
        ]
        self.environment["telemetry"] = config[self.environment_set][self.env][
            "telemetry"
        ]

        # Image
        self.environment["height_image"] = config["agents"][self.agent][
            "camera_params"
        ]["height"]
        self.environment["width_image"] = config["agents"][self.agent]["camera_params"][
            "width"
        ]
        self.environment["center_image"] = config["agents"][self.agent][
            "camera_params"
        ]["center_image"]
        self.environment["image_resizing"] = config["agents"][self.agent][
            "camera_params"
        ]["image_resizing"]
        self.environment["new_image_size"] = config["agents"][self.agent][
            "camera_params"
        ]["new_image_size"]
        self.environment["raw_image"] = config["agents"][self.agent]["camera_params"][
            "raw_image"
        ]
        self.environment["num_regions"] = config["agents"][self.agent]["camera_params"][
            "num_regions"
        ]
        self.environment["lower_limit"] = config["agents"][self.agent]["camera_params"][
            "lower_limit"
        ]
        # States
        self.environment["states"] = config["settings"]["states"]
        self.environment["x_row"] = config["states"][self.states][0]

        # Actions
        self.environment["action_space"] = config["settings"]["actions"]
        self.environment["actions"] = config["actions"][self.actions]

        # Rewards
        self.environment["reward_function"] = config["settings"]["rewards"]
        self.environment["rewards"] = config["rewards"][self.rewards]
        self.environment["min_reward"] = config["rewards"][self.rewards]["min_reward"]
        self.environment["punish_ineffective_vel"] = config["settings"]["reward_params"]["punish_ineffective_vel"]
        self.environment["punish_zig_zag_value"] = config["settings"]["reward_params"]["punish_zig_zag_value"]
        self.environment["punish_deviation"] = config["settings"]["reward_params"]["punish_deviation"]
        self.environment["deviation_importance"] = config["settings"]["reward_params"]["deviation_importance"]
        self.environment["reward_function_tuning"] = config["settings"]["reward_params"]["function"]
        self.environment["beta_1"] = config["settings"]["reward_params"]["beta_1"]
        self.environment["use_ground_truth_for_v"] = config["settings"].get("use_ground_truth_for_v", False)
        self.environment["sleep"] = config[self.environment_set][self.env][
            "sleep"
        ]

        # Algorithm
        self.environment["model_name"] = config["algorithm"]["dqn"]["model_name"]
        #
        self.environment["ROS_MASTER_URI"] = config["ros"]["ros_master_uri"]
        self.environment["GAZEBO_MASTER_URI"] = config["ros"]["gazebo_master_uri"]


class LoadEnvVariablesDDPGGazebo:
    """
    ONLY FOR DDPG algorithm
    Creates a new variable 'environment', which contains values to Gazebo env, Carla env ...
    """

    def __init__(self, config) -> None:
        """environment variable for reset(), step() methods"""
        self.environment_set = config["settings"]["environment_set"]
        self.env = config["settings"]["env"]
        self.agent = config["settings"]["agent"]
        self.states = config["settings"]["states"]
        self.actions = config["settings"]["actions"]
        self.actions_set = config["actions"][self.actions]
        self.rewards = config["settings"]["rewards"]
        ##### environment variable
        self.environment = {}
        self.environment["agent"] = config["settings"]["agent"]
        self.environment["algorithm"] = config["settings"]["algorithm"]
        self.environment["task"] = config["settings"]["task"]
        self.environment["framework"] = config["settings"]["framework"]
        self.environment["model_state_name"] = config[self.environment_set][self.env][
            "model_state_name"
        ]
        self.environment["sleep"] = config[self.environment_set][self.env][
            "sleep"
        ]
        self.environment["punish_ineffective_vel"] = config["settings"]["reward_params"]["punish_ineffective_vel"]
        self.environment["punish_zig_zag_value"] = config["settings"]["reward_params"]["punish_zig_zag_value"]
        self.environment["punish_deviation"] = config["settings"]["reward_params"]["punish_deviation"]
        self.environment["deviation_importance"] = config["settings"]["reward_params"]["deviation_importance"]
        self.environment["reward_function_tuning"] = config["settings"]["reward_params"]["function"]
        self.environment["beta_1"] = config["settings"]["reward_params"]["beta_1"]
        self.environment["use_ground_truth_for_v"] = config["settings"].get("use_ground_truth_for_v", False)


        # Training/inference
        self.environment["mode"] = config["settings"]["mode"]
        self.environment["learning_starts"] = config["settings"].get("learning_starts", 3000)
        self.environment["expert_demonstration"] = (config["settings"]["mode"] == "expert_demonstration") or config["settings"].get("expert_demonstration", False)
        self.environment["retrain_ddpg_tf_actor_model_name"] = f"{config['retraining']['ddpg']['retrain_model_name']}/ACTOR"
        self.environment["retrain_ddpg_tf_critic_model_name"] = f"{config['retraining']['ddpg']['retrain_model_name']}/CRITIC"
        self.environment["inference_ddpg_tf_actor_model_name"] = config["inference"][
            "ddpg"
        ]["inference_ddpg_tf_actor_model_name"]
        self.environment["inference_ddpg_tf_critic_model_name"] = config["inference"][
            "ddpg"
        ]["inference_ddpg_tf_critic_model_name"]

        # Env
        self.environment["env"] = config["settings"]["env"]
        self.environment["circuit_name"] = config[self.environment_set][self.env][
            "circuit_name"
        ]
        self.environment["launchfile"] = config[self.environment_set][self.env][
            "launchfile"
        ]
        self.environment["environment_folder"] = config[self.environment_set][self.env][
            "environment_folder"
        ]
        self.environment["robot_name"] = config[self.environment_set][self.env][
            "robot_name"
        ]
        self.environment["estimated_steps"] = config[self.environment_set][self.env][
            "estimated_steps"
        ]
        self.environment["alternate_pose"] = config[self.environment_set][self.env][
            "alternate_pose"
        ]
        self.environment["sensor"] = config[self.environment_set][self.env]["sensor"]
        self.environment["gazebo_start_pose"] = [
            config[self.environment_set][self.env]["circuit_positions_set"][0]
        ]
        self.environment["gazebo_random_start_pose"] = config[self.environment_set][
            self.env
        ]["circuit_positions_set"]
        self.environment["telemetry_mask"] = config[self.environment_set][self.env][
            "telemetry_mask"
        ]
        self.environment["telemetry"] = config[self.environment_set][self.env][
            "telemetry"
        ]

        # Image
        self.environment["height_image"] = config["agents"][self.agent][
            "camera_params"
        ]["height"]
        self.environment["width_image"] = config["agents"][self.agent]["camera_params"][
            "width"
        ]
        self.environment["center_image"] = config["agents"][self.agent][
            "camera_params"
        ]["center_image"]
        self.environment["image_resizing"] = config["agents"][self.agent][
            "camera_params"
        ]["image_resizing"]
        self.environment["new_image_size"] = config["agents"][self.agent][
            "camera_params"
        ]["new_image_size"]
        self.environment["raw_image"] = config["agents"][self.agent]["camera_params"][
            "raw_image"
        ]
        self.environment["num_regions"] = config["agents"][self.agent]["camera_params"][
            "num_regions"
        ]
        self.environment["lower_limit"] = config["agents"][self.agent]["camera_params"][
            "lower_limit"
        ]
        # States
        self.environment["states"] = config["settings"]["states"]
        self.environment["x_row"] = config["states"][self.states][0]

        # Actions
        self.environment["action_space"] = config["settings"]["actions"]
        self.environment["actions"] = config["actions"][self.actions]

        # Rewards
        self.environment["reward_function"] = config["settings"]["rewards"]
        self.environment["rewards"] = config["rewards"][self.rewards]
        self.environment["min_reward"] = config["rewards"][self.rewards]["min_reward"]

        # Algorithm
        self.environment["critic_lr"] = config["algorithm"]["ddpg"]["critic_lr"]
        self.environment["actor_lr"] = config["algorithm"]["ddpg"]["actor_lr"]
        self.environment["model_name"] = config["algorithm"]["ddpg"]["model_name"]
        #
        self.environment["ROS_MASTER_URI"] = config["ros"]["ros_master_uri"]
        self.environment["GAZEBO_MASTER_URI"] = config["ros"]["gazebo_master_uri"]


class LoadEnvVariablesManualCarla:
    """
    ONLY FOR manual algorithm
    Creates a new variable 'environment', which contains values to Gazebo env, Carla env ...
    """

    def __init__(self, config) -> None:
        """environment variable for reset(), step() methods"""
        self.environment_set = config["settings"]["environment_set"]
        self.env = config["settings"]["env"]
        self.agent = config["settings"]["agent"]
        self.states = config["settings"]["states"]
        self.actions = config["settings"]["actions"]
        self.actions_set = config["actions"][self.actions]
        self.rewards = config["settings"]["rewards"]
        ##### environment variable
        self.environment = {}
        self.environment["agent"] = config["settings"]["agent"]
        self.environment["algorithm"] = config["settings"]["algorithm"]
        self.environment["task"] = config["settings"]["task"]
        self.environment["stage"] = config["settings"].get("stage")
        self.environment["capture_broken_imgs"] = config["settings"].get("capture_broken_imgs", False)
        self.environment["save_every_n_steps"] = config["settings"].get("save_every_n_steps", 0)
        self.environment["projected_x_row"] = config["states"][self.states].get("projected")
        self.environment["framework"] = config["settings"]["framework"]
        self.environment["punish_ineffective_vel"] = config["settings"]["reward_params"]["punish_ineffective_vel"]
        self.environment["deviation_importance"] = config["settings"]["reward_params"].get("deviation_importance")
        self.environment["punish_zig_zag_value"] = config["settings"]["reward_params"]["punish_zig_zag_value"]
        self.environment["punish_deviation"] = config["settings"]["reward_params"]["punish_deviation"]
        self.environment["reward_function_tuning"] = config["settings"]["reward_params"]["function"]
        self.environment["beta_1"] = config["settings"]["reward_params"]["beta_1"]
        self.environment["use_ground_truth_for_v"] = config["settings"].get("use_ground_truth_for_v", False)


        # Training/inference
        self.environment["mode"] = config["settings"]["mode"]
        self.environment["learning_starts"] = config["settings"].get("learning_starts", 3000)
        self.environment["expert_demonstration"] = (config["settings"]["mode"] == "expert_demonstration") or config["settings"].get("expert_demonstration", False)
        self.environment["retrain_manual_tf_model_name"] = f"{config['retraining']['manual']['retrain_manual_tf_model_name']}"
        self.environment["inference_manual_tf_actor_model_name"] = config["inference"][
            "manual"
        ]["inference_manual_tf_actor_model_name"]
        self.environment["inference_manual_tf_critic_model_name"] = config["inference"][
            "manual"
        ]["inference_manual_tf_critic_model_name"]

        # Env
        self.environment["env"] = config["settings"]["env"]
        self.environment["town"] = config[self.environment_set][self.env]["town"]
        self.environment["car"] = config[self.environment_set][self.env]["car"]
        self.environment["weather"] = config[self.environment_set][self.env]["weather"]
        self.environment["weather"] = config[self.environment_set][self.env]["weather"]
        self.environment["traffic_pedestrians"] = config[self.environment_set][
            self.env
        ]["traffic_pedestrians"]
        self.environment["city_lights"] = config[self.environment_set][self.env][
            "city_lights"
        ]
        self.environment["car_lights"] = config[self.environment_set][self.env][
            "car_lights"
        ]
        self.environment["alternate_pose"] = config[self.environment_set][self.env][
            "alternate_pose"
        ]
        self.environment["save_episodes"] = config[self.environment_set][self.env][
            "save_episodes"
        ]
        self.environment["save_every_step"] = config[self.environment_set][self.env][
            "save_every_step"
        ]
        self.environment["town_switch_interval"] = config[self.environment_set][self.env].get(
            "town_switch_interval", 5
        )
        self.environment["init_pose"] = config[self.environment_set][self.env][
            "init_pose"
        ]
        self.environment["goal_pose"] = config[self.environment_set][self.env][
            "goal_pose"
        ]
        self.environment["filter"] = config[self.environment_set][self.env]["filter"]
        self.environment["generation"] = config[self.environment_set][self.env][
            "generation"
        ]
        self.environment["rolename"] = config[self.environment_set][self.env][
            "rolename"
        ]
        self.environment["gamma"] = config[self.environment_set][self.env]["gamma"]
        self.environment["sync"] = config[self.environment_set][self.env]["sync"]
        self.environment["reset_threshold"] = config[self.environment_set][self.env].get("reset_threshold")
        self.environment["spawn_points"] = config[self.environment_set][self.env].get("spawn_points")
        self.environment["eval_poses"] = config[self.environment_set][self.env].get("eval_poses")
        strategy = config[self.environment_set][self.env].get("postprocessing_strategy", config[self.environment_set][self.env].get("detection_mode", "yolop_v1"))
        self.environment["detection_mode"] = STRATEGY_MAPPING.get(strategy, strategy)
        self.environment["waypoints_meters"] = config[self.environment_set][self.env][
            "waypoints_meters"
        ]
        self.environment["waypoints_init"] = config[self.environment_set][self.env][
            "waypoints_init"
        ]
        self.environment["waypoints_target"] = config[self.environment_set][self.env][
            "waypoints_target"
        ]
        self.environment["waypoints_lane_id"] = config[self.environment_set][self.env][
            "waypoints_lane_id"
        ]
        self.environment["waypoints_road_id"] = config[self.environment_set][self.env][
            "waypoints_road_id"
        ]

        # --------- Image
        self.environment["height_image"] = config["agents"][self.agent][
            "camera_params"
        ]["height"]
        self.environment["width_image"] = config["agents"][self.agent]["camera_params"][
            "width"
        ]
        self.environment["center_image"] = config["agents"][self.agent][
            "camera_params"
        ]["center_image"]
        self.environment["image_resizing"] = config["agents"][self.agent][
            "camera_params"
        ]["image_resizing"]
        self.environment["new_image_size"] = config["agents"][self.agent][
            "camera_params"
        ]["new_image_size"]
        self.environment["raw_image"] = config["agents"][self.agent]["camera_params"][
            "raw_image"
        ]
        self.environment["num_regions"] = config["agents"][self.agent]["camera_params"][
            "num_regions"
        ]
        self.environment["lower_limit"] = config["agents"][self.agent]["camera_params"][
            "lower_limit"
        ]
        # States
        self.environment["states"] = config["settings"]["states"]
        self.environment["x_row"] = config["states"][self.states][0]

        # Actions
        self.environment["action_space"] = config["settings"]["actions"]
        self.environment["actions"] = config["actions"][self.actions]

        # Rewards
        self.environment["reward_function"] = config["settings"]["rewards"]
        self.environment["rewards"] = config["rewards"][self.rewards]
        self.environment["min_reward"] = config["rewards"][self.rewards]["min_reward"]

        # CARLA
        carla_cfg = config.get("carla", {})
        self.environment["carla_server"] = carla_cfg.get("carla_server", "localhost")
        self.environment["carla_client"] = carla_cfg.get("carla_client", 2000)
        self.environment["manager_port"] = carla_cfg.get("manager_port", 8029)
        self.environment["force_drivable_fallback"] = config["settings"].get("force_drivable_fallback", False)

        # Algorithm
        self.environment["critic_lr"] = config["algorithm"]["manual"]["critic_lr"]
        self.environment["actor_lr"] = config["algorithm"]["manual"]["actor_lr"]
        self.environment["model_name"] = config["algorithm"]["manual"]["model_name"]

class LoadEnvVariablesDDPGCarla:
    """
    ONLY FOR DDPG algorithm
    Creates a new variable 'environment', which contains values to Gazebo env, Carla env ...
    """

    def __init__(self, config) -> None:
        """environment variable for reset(), step() methods"""
        self.environment_set = config["settings"]["environment_set"]
        self.env = config["settings"]["env"]
        self.agent = config["settings"]["agent"]
        self.states = config["settings"]["states"]
        self.actions = config["settings"]["actions"]
        self.actions_set = config["actions"][self.actions]
        self.rewards = config["settings"]["rewards"]
        ##### environment variable
        self.environment = {}
        self.environment["agent"] = config["settings"]["agent"]
        self.environment["algorithm"] = config["settings"]["algorithm"]
        self.environment["task"] = config["settings"]["task"]
        self.environment["stage"] = config["settings"].get("stage")
        self.environment["capture_broken_imgs"] = config["settings"].get("capture_broken_imgs", False)
        self.environment["save_every_n_steps"] = config["settings"].get("save_every_n_steps", 0)
        self.environment["framework"] = config["settings"]["framework"]
        self.environment["appended_states"] = config["settings"].get("appended_states", 5)
        self.environment["stacking"] = config["settings"].get("stacking", False)
        self.environment["punish_ineffective_vel"] = config["settings"]["reward_params"]["punish_ineffective_vel"]
        self.environment["punish_zig_zag_value"] = config["settings"]["reward_params"]["punish_zig_zag_value"]
        self.environment["punish_deviation"] = config["settings"]["reward_params"].get("punish_deviation", 10)
        self.environment["deviation_importance"] = config["settings"]["reward_params"].get("deviation_importance", 2)
        self.environment["reward_function_tuning"] = config["settings"]["reward_params"]["function"]
        self.environment["beta_1"] = config["settings"]["reward_params"]["beta_1"]
        self.environment["use_ground_truth_for_v"] = config["settings"].get("use_ground_truth_for_v", False)
        self.environment["normalize"] = config["settings"].get("normalize")
        self.environment["random_v_goal_multiplier"] = config["settings"].get("random_v_goal_multiplier", False)

        # CARLA
        carla_cfg = config.get("carla", {})
        self.environment["carla_server"] = carla_cfg.get("carla_server", "localhost")
        self.environment["carla_client"] = carla_cfg.get("carla_client", 2000)
        self.environment["manager_port"] = carla_cfg.get("manager_port", 8029)
        self.environment["force_drivable_fallback"] = config["settings"].get("force_drivable_fallback", False)

        # Training/inference
        self.environment["mode"] = config["settings"]["mode"]
        self.environment["learning_starts"] = config["settings"].get("learning_starts", 3000)
        self.environment["expert_demonstration"] = (config["settings"]["mode"] == "expert_demonstration") or config["settings"].get("expert_demonstration", False)
        retraining = config.get("retraining", {})
        self.environment["retrain_model_name"] = retraining.get('retrain_model_name')
        self.environment["retrain_model_name_w"] = retraining.get('retrain_model_name_w')
        self.environment["retrain_model_name_v"] = retraining.get('retrain_model_name_v')
        # self.environment["retrain_ddpg_tf_actor_model_name"] = f"{config['retraining']['ddpg']['retrain_model_name']}/ACTOR"
        # self.environment["retrain_ddpg_tf_critic_model_name"] = f"{config['retraining']['ddpg']['retrain_model_name']}/CRITIC"
        # self.environment["inference_ddpg_tf_actor_model_name"] = f"{config['inference']['ddpg']['retrain_model_name']}/ACTOR"
        # self.environment["inference_ddpg_tf_critic_model_name"] = f"{config['inference']['ddpg']['retrain_model_name']}/CRITIC"

        # Env
        self.environment["env"] = config["settings"]["env"]
        self.environment["town"] = config[self.environment_set][self.env]["town"]
        self.environment["car"] = config[self.environment_set][self.env]["car"]

        self.environment["weather"] = config[self.environment_set][self.env]["weather"]
        self.environment["traffic_pedestrians"] = config[self.environment_set][
            self.env
        ]["traffic_pedestrians"]
        self.environment["estimated_steps"] = config[self.environment_set][self.env][
            "estimated_steps"
        ]
        self.environment["city_lights"] = config[self.environment_set][self.env][
            "city_lights"
        ]
        self.environment["car_lights"] = config[self.environment_set][self.env][
            "car_lights"
        ]
        self.environment["alternate_pose"] = config[self.environment_set][self.env][
            "alternate_pose"
        ]
        self.environment["save_episodes"] = config[self.environment_set][self.env][
            "save_episodes"
        ]
        self.environment["save_every_step"] = config[self.environment_set][self.env][
            "save_every_step"
        ]
        self.environment["town_switch_interval"] = config[self.environment_set][self.env].get(
            "town_switch_interval", 5
        )
        self.environment["init_pose"] = config[self.environment_set][self.env].get(
            "init_pose"
        )
        self.environment["goal_pose"] = config[self.environment_set][self.env].get(
            "goal_pose"
        )
        self.environment["filter"] = config[self.environment_set][self.env].get("filter", "vehicle.*")
        self.environment["generation"] = config[self.environment_set][self.env].get(
            "generation", "2"
        )
        self.environment["rolename"] = config[self.environment_set][self.env].get(
            "rolename", "hero"
        )
        self.environment["gamma"] = config[self.environment_set][self.env].get("gamma", 2.2)
        self.environment["sync"] = config[self.environment_set][self.env].get("sync", True)
        self.environment["front_car"] = config[self.environment_set][self.env].get("front_car")
        self.environment["front_car_spawn_points"] = config[self.environment_set][self.env].get(
            "front_car_spawn_points")
        self.environment["reset_threshold"] = config[self.environment_set][self.env].get("reset_threshold")
        self.environment["spawn_points"] = config[self.environment_set][self.env].get("spawn_points")
        self.environment["eval_poses"] = config[self.environment_set][self.env].get("eval_poses")
        strategy = config[self.environment_set][self.env].get("postprocessing_strategy", config[self.environment_set][self.env].get("detection_mode", "yolop_v1"))
        self.environment["detection_mode"] = STRATEGY_MAPPING.get(strategy, strategy)
        self.environment["device"] = config["settings"].get("device") or config[self.environment_set][self.env].get("device") or "auto"
        self.environment["fixed_delta_seconds"] = config[self.environment_set][self.env].get("fixed_delta_seconds", 0.1)
        self.environment["async_forced_delta_seconds"] = config[self.environment_set][self.env].get("async_forced_delta_seconds", 0)
        self.environment["waypoints_meters"] = config[self.environment_set][self.env].get(
            "waypoints_meters"
        )
        self.environment["waypoints_init"] = config[self.environment_set][self.env].get(
            "waypoints_init"
        )
        self.environment["waypoints_target"] = config[self.environment_set][self.env].get(
            "waypoints_target"
        )
        self.environment["waypoints_lane_id"] = config[self.environment_set][self.env].get(
            "waypoints_lane_id"
        )
        self.environment["waypoints_road_id"] = config[self.environment_set][self.env].get(
            "waypoints_road_id"
        )

        # Image
        self.environment["height_image"] = config["agents"][self.agent][
            "camera_params"
        ]["height"]
        self.environment["width_image"] = config["agents"][self.agent]["camera_params"][
            "width"
        ]
        self.environment["center_image"] = config["agents"][self.agent][
            "camera_params"
        ]["center_image"]
        self.environment["image_resizing"] = config["agents"][self.agent][
            "camera_params"
        ]["image_resizing"]
        self.environment["new_image_size"] = config["agents"][self.agent][
            "camera_params"
        ]["new_image_size"]
        self.environment["raw_image"] = config["agents"][self.agent]["camera_params"][
            "raw_image"
        ]
        self.environment["num_regions"] = config["agents"][self.agent]["camera_params"][
            "num_regions"
        ]
        self.environment["lower_limit"] = config["agents"][self.agent]["camera_params"][
            "lower_limit"
        ]
        # States
        self.environment["states"] = config["settings"]["states"]
        self.environment["x_row"] = config["states"][self.states][0]
        self.environment["projected_x_row"] = config["states"][self.states].get("projected")

        # Actions
        self.environment["action_space"] = config["settings"]["actions"]
        self.environment["actions"] = config["actions"][self.actions]

        # Rewards
        self.environment["reward_function"] = config["settings"]["rewards"]
        self.environment["rewards"] = config["rewards"][self.rewards]

        # Algorithm
        algorithm = config["settings"]["algorithm"]
        self.environment["critic_lr"] = config["settings"].get("learning_rate", config.get("algorithm", {}).get(algorithm, {}).get("critic_lr", 0.001))
        self.environment["actor_lr"] = config["settings"].get("learning_rate", config.get("algorithm", {}).get(algorithm, {}).get("actor_lr", 0.001))
        self.environment["model_name"] = config.get("algorithm", {}).get(algorithm, {}).get("model_name", "")

        ros_cfg = config.get("ros", {})
        self.environment["ROS_MASTER_URI"] = ros_cfg.get("ros_master_uri", "")
        self.environment["GAZEBO_MASTER_URI"] = ros_cfg.get("gazebo_master_uri", "")

        ## common to all environments
        load_common_env_params(self.environment, config)

class LoadEnvVariablesSACCarla:
    """
    ONLY FOR sac algorithm
    Creates a new variable 'environment', which contains values to Gazebo env, Carla env ...
    """

    def __init__(self, config) -> None:
        """environment variable for reset(), step() methods"""
        self.environment_set = config["settings"]["environment_set"]
        self.env = config["settings"]["env"]
        self.agent = config["settings"]["agent"]
        self.states = config["settings"]["states"]
        self.appended_states = config["settings"].get("appended_states")
        self.actions = config["settings"]["actions"]
        self.actions_set = config["actions"][self.actions]
        self.rewards = config["settings"]["rewards"]
        ##### environment variable
        self.environment = {}
        self.environment["agent"] = config["settings"]["agent"]
        self.environment["stage"] = config["settings"].get("stage")
        self.environment["capture_broken_imgs"] = config["settings"].get("capture_broken_imgs", False)
        self.environment["save_every_n_steps"] = config["settings"].get("save_every_n_steps", 0)
        self.environment["algorithm"] = config["settings"]["algorithm"]
        self.environment["task"] = config["settings"]["task"]
        self.environment["appended_states"] = config["settings"]["appended_states"]
        self.environment["stacking"] = config["settings"].get("stacking", False)
        self.environment["framework"] = config["settings"]["framework"]
        self.environment["punish_ineffective_vel"] = config["settings"]["reward_params"]["punish_ineffective_vel"]
        self.environment["deviation_importance"] = config["settings"]["reward_params"].get("deviation_importance")
        self.environment["punish_zig_zag_value"] = config["settings"]["reward_params"]["punish_zig_zag_value"]
        self.environment["punish_lateral_velocity"] = config["settings"]["reward_params"].get("punish_lateral_velocity", 5.0)
        self.environment["punish_deviation"] = config["settings"]["reward_params"]["punish_deviation"]
        self.environment["reward_function_tuning"] = config["settings"]["reward_params"]["function"]
        self.environment["beta_1"] = config["settings"]["reward_params"]["beta_1"]
        self.environment["use_ground_truth_for_v"] = config["settings"].get("use_ground_truth_for_v", False)
        self.environment["normalize"] = config["settings"].get("normalize")
        self.environment["random_v_goal_multiplier"] = config["settings"].get("random_v_goal_multiplier", False)

        # Training/inference
        self.environment["mode"] = config["settings"]["mode"]
        self.environment["learning_starts"] = config["settings"].get("learning_starts", 3000)
        self.environment["expert_demonstration"] = (config["settings"]["mode"] == "expert_demonstration") or config["settings"].get("expert_demonstration", False)
        self.environment["camera_bev"] = config.get("camera_bev")
        retraining_sac = config.get("retraining", {}).get("sac", {})
        self.environment["retrain_sac_tf_model_name"] = f"{retraining_sac.get('retrain_sac_tf_model_name', '')}"
        self.environment["retrain_sac_tf_model_name_w"] = retraining_sac.get('retrain_sac_tf_model_name_w')
        self.environment["retrain_sac_tf_model_name_v"] = retraining_sac.get('retrain_sac_tf_model_name_v')
        inference_sac = config.get("inference", {}).get("sac", {})
        self.environment["inference_sac_tf_actor_model_name"] = inference_sac.get(
            "inference_sac_tf_actor_model_name"
        )
        self.environment["inference_sac_tf_critic_model_name"] = inference_sac.get(
            "inference_sac_tf_critic_model_name"
        )

        # Env
        self.environment["env"] = config["settings"]["env"]
        self.environment["town"] = config[self.environment_set][self.env]["town"]
        self.environment["car"] = config[self.environment_set][self.env]["car"]
        self.environment["weather"] = config[self.environment_set][self.env]["weather"]
        self.environment["weather"] = config[self.environment_set][self.env]["weather"]
        self.environment["traffic_pedestrians"] = config[self.environment_set][
            self.env
        ]["traffic_pedestrians"]
        self.environment["estimated_steps"] = config[self.environment_set][self.env][
            "estimated_steps"
        ]
        self.environment["city_lights"] = config[self.environment_set][self.env][
            "city_lights"
        ]
        self.environment["car_lights"] = config[self.environment_set][self.env][
            "car_lights"
        ]
        self.environment["alternate_pose"] = config[self.environment_set][self.env][
            "alternate_pose"
        ]
        self.environment["save_episodes"] = config[self.environment_set][self.env][
            "save_episodes"
        ]
        self.environment["save_every_step"] = config[self.environment_set][self.env][
            "save_every_step"
        ]
        self.environment["town_switch_interval"] = config[self.environment_set][self.env].get(
            "town_switch_interval", 5
        )
        self.environment["init_pose"] = config[self.environment_set][self.env].get(
            "init_pose"
        )
        self.environment["goal_pose"] = config[self.environment_set][self.env].get(
            "goal_pose"
        )
        self.environment["filter"] = config[self.environment_set][self.env].get("filter", "vehicle.*")
        self.environment["generation"] = config[self.environment_set][self.env].get(
            "generation", "2"
        )
        self.environment["rolename"] = config[self.environment_set][self.env].get(
            "rolename", "hero"
        )
        self.environment["gamma"] = config[self.environment_set][self.env].get("gamma", 2.2)
        self.environment["sync"] = config[self.environment_set][self.env].get("sync", True)
        self.environment["front_car"] = config[self.environment_set][self.env].get("front_car")
        self.environment["front_car_spawn_points"] = config[self.environment_set][self.env].get("front_car_spawn_points")
        self.environment["reset_threshold"] = config[self.environment_set][self.env].get("reset_threshold")
        self.environment["spawn_points"] = config[self.environment_set][self.env].get("spawn_points")
        self.environment["eval_poses"] = config[self.environment_set][self.env].get("eval_poses")
        strategy = config[self.environment_set][self.env].get("postprocessing_strategy", config[self.environment_set][self.env].get("detection_mode", "yolop_v1"))
        self.environment["detection_mode"] = STRATEGY_MAPPING.get(strategy, strategy)
        self.environment["device"] = config["settings"].get("device") or config[self.environment_set][self.env].get("device") or "auto"
        self.environment["fixed_delta_seconds"] = config[self.environment_set][self.env].get("fixed_delta_seconds", 0.1)
        self.environment["async_forced_delta_seconds"] = config[self.environment_set][self.env].get("async_forced_delta_seconds", 0)
        self.environment["waypoints_meters"] = config[self.environment_set][self.env].get(
            "waypoints_meters"
        )
        self.environment["waypoints_init"] = config[self.environment_set][self.env].get(
            "waypoints_init"
        )
        self.environment["waypoints_target"] = config[self.environment_set][self.env].get(
            "waypoints_target"
        )
        self.environment["waypoints_lane_id"] = config[self.environment_set][self.env].get(
            "waypoints_lane_id"
        )
        self.environment["waypoints_road_id"] = config[self.environment_set][self.env].get(
            "waypoints_road_id"
        )

        # --------- Image
        self.environment["height_image"] = config["agents"][self.agent][
            "camera_params"
        ]["height"]
        self.environment["width_image"] = config["agents"][self.agent]["camera_params"][
            "width"
        ]
        self.environment["center_image"] = config["agents"][self.agent][
            "camera_params"
        ]["center_image"]
        self.environment["image_resizing"] = config["agents"][self.agent][
            "camera_params"
        ]["image_resizing"]
        self.environment["new_image_size"] = config["agents"][self.agent][
            "camera_params"
        ]["new_image_size"]
        self.environment["raw_image"] = config["agents"][self.agent]["camera_params"][
            "raw_image"
        ]
        self.environment["num_regions"] = config["agents"][self.agent]["camera_params"][
            "num_regions"
        ]
        self.environment["lower_limit"] = config["agents"][self.agent]["camera_params"][
            "lower_limit"
        ]
        # States
        self.environment["states"] = config["settings"]["states"]
        self.environment["x_row"] = config["states"][self.states][0]
        self.environment["projected_x_row"] = config["states"][self.states].get("projected")

        # Actions
        self.environment["action_space"] = config["settings"]["actions"]
        self.environment["actions"] = config["actions"][self.actions]

        # Rewards
        self.environment["reward_function"] = config["settings"]["rewards"]
        self.environment["rewards"] = config["rewards"][self.rewards]
        self.environment["min_reward"] = config["rewards"][self.rewards]["min_reward"]

        # CARLA
        carla_cfg = config.get("carla", {})
        self.environment["carla_server"] = carla_cfg.get("carla_server", "localhost")
        self.environment["carla_client"] = carla_cfg.get("carla_client", 2000)
        self.environment["manager_port"] = carla_cfg.get("manager_port", 8029)
        self.environment["force_drivable_fallback"] = config["settings"].get("force_drivable_fallback", False)

        # Algorithm
        algorithm = config["settings"]["algorithm"]
        self.environment["critic_lr"] = config["settings"].get("learning_rate", config["algorithm"][algorithm]["critic_lr"])
        self.environment["actor_lr"] = config["settings"].get("learning_rate", config["algorithm"][algorithm]["actor_lr"])
        self.environment["model_name"] = config["algorithm"][algorithm]["model_name"]

        ## common to all environments
        load_common_env_params(self.environment, config)


class LoadEnvVariablesPPOCarla:
    """
    ONLY FOR PPO algorithm
    Creates a new variable 'environment', which contains values to Gazebo env, Carla env ...
    """

    def __init__(self, config) -> None:
        """environment variable for reset(), step() methods"""
        self.environment_set = config["settings"]["environment_set"]
        self.env = config["settings"]["env"]
        self.agent = config["settings"]["agent"]
        self.states = config["settings"]["states"]
        self.appended_states = config["settings"].get("appended_states")
        self.actions = config["settings"]["actions"]
        self.actions_set = config["actions"][self.actions]
        self.rewards = config["settings"]["rewards"]
        ##### environment variable
        self.environment = {}
        self.environment["decrease_min"] = config["settings"].get("decrease_min")
        self.environment["stage"] = config["settings"].get("stage")
        self.environment["capture_broken_imgs"] = config["settings"].get("capture_broken_imgs", False)
        self.environment["save_every_n_steps"] = config["settings"].get("save_every_n_steps", 0)
        self.environment["agent"] = config["settings"]["agent"]
        self.environment["algorithm"] = config["settings"]["algorithm"]
        self.environment["task"] = config["settings"]["task"]
        self.environment["appended_states"] = config["settings"]["appended_states"]
        self.environment["stacking"] = config["settings"].get("stacking", False)
        self.environment["framework"] = config["settings"]["framework"]
        self.environment["punish_ineffective_vel"] = config["settings"]["reward_params"]["punish_ineffective_vel"]
        self.environment["deviation_importance"] = config["settings"]["reward_params"].get("deviation_importance")
        self.environment["punish_zig_zag_value"] = config["settings"]["reward_params"]["punish_zig_zag_value"]
        self.environment["punish_deviation"] = config["settings"]["reward_params"]["punish_deviation"]
        self.environment["reward_function_tuning"] = config["settings"]["reward_params"]["function"]
        self.environment["beta_1"] = config["settings"]["reward_params"]["beta_1"]
        self.environment["use_ground_truth_for_v"] = config["settings"].get("use_ground_truth_for_v", False)
        self.environment["normalize"] = config["settings"].get("normalize")
        self.environment["random_v_goal_multiplier"] = config["settings"].get("random_v_goal_multiplier", False)


        # Training/inference
        self.environment["mode"] = config["settings"]["mode"]
        self.environment["learning_starts"] = config["settings"].get("learning_starts", 3000)
        self.environment["expert_demonstration"] = (config["settings"]["mode"] == "expert_demonstration") or config["settings"].get("expert_demonstration", False)
        retraining_ppo = config.get("retraining", {}).get("ppo", {})
        self.environment["retrain_ppo_tf_model_name"] = f"{retraining_ppo.get('retrain_ppo_tf_model_name', '')}"
        inference_ppo = config.get("inference", {}).get("ppo", {})
        self.environment["inference_ppo_tf_actor_model_name"] = inference_ppo.get(
            "inference_ppo_tf_actor_model_name"
        )
        self.environment["inference_ppo_tf_critic_model_name"] = inference_ppo.get(
            "inference_ppo_tf_critic_model_name"
        )

        # Env
        self.environment["env"] = config["settings"]["env"]
        self.environment["town"] = config[self.environment_set][self.env]["town"]
        self.environment["car"] = config[self.environment_set][self.env]["car"]
        self.environment["weather"] = config[self.environment_set][self.env]["weather"]
        self.environment["weather"] = config[self.environment_set][self.env]["weather"]
        self.environment["traffic_pedestrians"] = config[self.environment_set][
            self.env
        ]["traffic_pedestrians"]
        self.environment["estimated_steps"] = config[self.environment_set][self.env][
            "estimated_steps"
        ]
        self.environment["city_lights"] = config[self.environment_set][self.env][
            "city_lights"
        ]
        self.environment["car_lights"] = config[self.environment_set][self.env][
            "car_lights"
        ]
        self.environment["alternate_pose"] = config[self.environment_set][self.env][
            "alternate_pose"
        ]
        self.environment["save_episodes"] = config[self.environment_set][self.env][
            "save_episodes"
        ]
        self.environment["save_every_step"] = config[self.environment_set][self.env][
            "save_every_step"
        ]
        self.environment["town_switch_interval"] = config[self.environment_set][self.env].get(
            "town_switch_interval", 5
        )
        self.environment["init_pose"] = config[self.environment_set][self.env].get(
            "init_pose"
        )
        self.environment["goal_pose"] = config[self.environment_set][self.env].get(
            "goal_pose"
        )
        self.environment["filter"] = config[self.environment_set][self.env].get("filter", "vehicle.*")
        self.environment["generation"] = config[self.environment_set][self.env].get(
            "generation", "2"
        )
        self.environment["rolename"] = config[self.environment_set][self.env].get(
            "rolename", "hero"
        )
        self.environment["gamma"] = config[self.environment_set][self.env].get("gamma", 2.2)
        self.environment["sync"] = config[self.environment_set][self.env].get("sync", True)
        self.environment["front_car"] = config[self.environment_set][self.env].get("front_car")
        self.environment["front_car_spawn_points"] = config[self.environment_set][self.env].get("front_car_spawn_points")
        self.environment["reset_threshold"] = config[self.environment_set][self.env].get("reset_threshold")
        self.environment["spawn_points"] = config[self.environment_set][self.env].get("spawn_points")
        self.environment["eval_poses"] = config[self.environment_set][self.env].get("eval_poses")
        strategy = config[self.environment_set][self.env].get("postprocessing_strategy", config[self.environment_set][self.env].get("detection_mode", "yolop_v1"))
        self.environment["detection_mode"] = STRATEGY_MAPPING.get(strategy, strategy)
        self.environment["device"] = config["settings"].get("device") or config[self.environment_set][self.env].get("device") or "auto"
        self.environment["fixed_delta_seconds"] = config[self.environment_set][self.env].get("fixed_delta_seconds", 0.1)
        self.environment["async_forced_delta_seconds"] = config[self.environment_set][self.env].get("async_forced_delta_seconds", 0)
        self.environment["waypoints_meters"] = config[self.environment_set][self.env].get(
            "waypoints_meters"
        )
        self.environment["waypoints_init"] = config[self.environment_set][self.env].get(
            "waypoints_init"
        )
        self.environment["waypoints_target"] = config[self.environment_set][self.env].get(
            "waypoints_target"
        )
        self.environment["waypoints_lane_id"] = config[self.environment_set][self.env].get(
            "waypoints_lane_id"
        )
        self.environment["waypoints_road_id"] = config[self.environment_set][self.env].get(
            "waypoints_road_id"
        )

        # --------- Image
        self.environment["height_image"] = config["agents"][self.agent][
            "camera_params"
        ]["height"]
        self.environment["width_image"] = config["agents"][self.agent]["camera_params"][
            "width"
        ]
        self.environment["center_image"] = config["agents"][self.agent][
            "camera_params"
        ]["center_image"]
        self.environment["image_resizing"] = config["agents"][self.agent][
            "camera_params"
        ]["image_resizing"]
        self.environment["new_image_size"] = config["agents"][self.agent][
            "camera_params"
        ]["new_image_size"]
        self.environment["raw_image"] = config["agents"][self.agent]["camera_params"][
            "raw_image"
        ]
        self.environment["num_regions"] = config["agents"][self.agent]["camera_params"][
            "num_regions"
        ]
        self.environment["lower_limit"] = config["agents"][self.agent]["camera_params"][
            "lower_limit"
        ]
        # States
        self.environment["states"] = config["settings"]["states"]
        self.environment["x_row"] = config["states"][self.states][0]
        self.environment["projected_x_row"] = config["states"][self.states].get("projected")

        # Actions
        self.environment["action_space"] = config["settings"]["actions"]
        self.environment["actions"] = config["actions"][self.actions]

        # Rewards
        self.environment["reward_function"] = config["settings"]["rewards"]
        self.environment["rewards"] = config["rewards"][self.rewards]
        self.environment["min_reward"] = config["rewards"][self.rewards]["min_reward"]

        # CARLA
        carla_cfg = config.get("carla", {})
        self.environment["carla_server"] = carla_cfg.get("carla_server", "localhost")
        self.environment["carla_client"] = carla_cfg.get("carla_client", 2000)
        self.environment["manager_port"] = carla_cfg.get("manager_port", 8029)
        self.environment["force_drivable_fallback"] = config["settings"].get("force_drivable_fallback", False)

        # Algorithm
        self.environment["critic_lr"] = config["algorithm"]["ppo"]["critic_lr"]
        self.environment["actor_lr"] = config["algorithm"]["ppo"]["actor_lr"]
        self.environment["model_name"] = config["algorithm"]["ppo"]["model_name"]

        ## common to all environments
        load_common_env_params(self.environment, config)


class LoadEnvVariablesA2CCarla:
    """
    ONLY FOR a2c algorithm
    Creates a new variable 'environment', which contains values to Gazebo env, Carla env ...
    """

    def __init__(self, config) -> None:
        """environment variable for reset(), step() methods"""
        self.environment_set = config["settings"]["environment_set"]
        self.env = config["settings"]["env"]
        self.agent = config["settings"]["agent"]
        self.states = config["settings"]["states"]
        self.appended_states = config["settings"].get("appended_states")
        self.actions = config["settings"]["actions"]
        self.actions_set = config["actions"][self.actions]
        self.rewards = config["settings"]["rewards"]
        ##### environment variable
        self.environment = {}
        self.environment["decrease_min"] = config["settings"].get("decrease_min")
        self.environment["stage"] = config["settings"].get("stage")
        self.environment["capture_broken_imgs"] = config["settings"].get("capture_broken_imgs", False)
        self.environment["save_every_n_steps"] = config["settings"].get("save_every_n_steps", 0)
        self.environment["agent"] = config["settings"]["agent"]
        self.environment["algorithm"] = config["settings"]["algorithm"]
        self.environment["task"] = config["settings"]["task"]
        self.environment["appended_states"] = config["settings"]["appended_states"]
        self.environment["stacking"] = config["settings"].get("stacking", False)
        self.environment["framework"] = config["settings"]["framework"]
        self.environment["punish_ineffective_vel"] = config["settings"]["reward_params"]["punish_ineffective_vel"]
        self.environment["deviation_importance"] = config["settings"]["reward_params"].get("deviation_importance")
        self.environment["punish_zig_zag_value"] = config["settings"]["reward_params"]["punish_zig_zag_value"]
        self.environment["punish_deviation"] = config["settings"]["reward_params"]["punish_deviation"]
        self.environment["reward_function_tuning"] = config["settings"]["reward_params"]["function"]
        self.environment["beta_1"] = config["settings"]["reward_params"]["beta_1"]
        self.environment["use_ground_truth_for_v"] = config["settings"].get("use_ground_truth_for_v", False)
        self.environment["normalize"] = config["settings"].get("normalize")
        self.environment["random_v_goal_multiplier"] = config["settings"].get("random_v_goal_multiplier", False)


        # Training/inference
        self.environment["mode"] = config["settings"]["mode"]
        self.environment["learning_starts"] = config["settings"].get("learning_starts", 3000)
        self.environment["expert_demonstration"] = (config["settings"]["mode"] == "expert_demonstration") or config["settings"].get("expert_demonstration", False)
        self.environment["retrain_a2c_tf_model_name"] = f"{config['retraining']['a2c']['retrain_a2c_tf_model_name']}"
        self.environment["inference_a2c_tf_actor_model_name"] = config["inference"][
            "a2c"
        ]["inference_a2c_tf_actor_model_name"]
        self.environment["inference_a2c_tf_critic_model_name"] = config["inference"][
            "a2c"
        ]["inference_a2c_tf_critic_model_name"]

        # Env
        self.environment["env"] = config["settings"]["env"]
        self.environment["town"] = config[self.environment_set][self.env]["town"]
        self.environment["car"] = config[self.environment_set][self.env]["car"]
        self.environment["weather"] = config[self.environment_set][self.env]["weather"]
        self.environment["weather"] = config[self.environment_set][self.env]["weather"]
        self.environment["traffic_pedestrians"] = config[self.environment_set][
            self.env
        ]["traffic_pedestrians"]
        self.environment["estimated_steps"] = config[self.environment_set][self.env][
            "estimated_steps"
        ]
        self.environment["city_lights"] = config[self.environment_set][self.env][
            "city_lights"
        ]
        self.environment["car_lights"] = config[self.environment_set][self.env][
            "car_lights"
        ]
        self.environment["alternate_pose"] = config[self.environment_set][self.env][
            "alternate_pose"
        ]
        self.environment["save_episodes"] = config[self.environment_set][self.env][
            "save_episodes"
        ]
        self.environment["save_every_step"] = config[self.environment_set][self.env][
            "save_every_step"
        ]
        self.environment["town_switch_interval"] = config[self.environment_set][self.env].get(
            "town_switch_interval", 5
        )
        self.environment["init_pose"] = config[self.environment_set][self.env].get(
            "init_pose"
        )
        self.environment["goal_pose"] = config[self.environment_set][self.env].get(
            "goal_pose"
        )
        self.environment["filter"] = config[self.environment_set][self.env].get("filter", "vehicle.*")
        self.environment["generation"] = config[self.environment_set][self.env].get(
            "generation", "2"
        )
        self.environment["rolename"] = config[self.environment_set][self.env].get(
            "rolename", "hero"
        )
        self.environment["gamma"] = config[self.environment_set][self.env].get("gamma", 2.2)
        self.environment["sync"] = config[self.environment_set][self.env].get("sync", True)
        self.environment["front_car"] = config[self.environment_set][self.env].get("front_car")
        self.environment["front_car_spawn_points"] = config[self.environment_set][self.env].get("front_car_spawn_points")
        self.environment["reset_threshold"] = config[self.environment_set][self.env].get("reset_threshold")
        self.environment["spawn_points"] = config[self.environment_set][self.env].get("spawn_points")
        self.environment["eval_poses"] = config[self.environment_set][self.env].get("eval_poses")
        strategy = config[self.environment_set][self.env].get("postprocessing_strategy", config[self.environment_set][self.env].get("detection_mode", "yolop_v1"))
        self.environment["detection_mode"] = STRATEGY_MAPPING.get(strategy, strategy)
        self.environment["device"] = config["settings"].get("device") or config[self.environment_set][self.env].get("device") or "auto"
        self.environment["fixed_delta_seconds"] = config[self.environment_set][self.env].get("fixed_delta_seconds", 0.1)
        self.environment["async_forced_delta_seconds"] = config[self.environment_set][self.env].get("async_forced_delta_seconds", 0)
        self.environment["waypoints_meters"] = config[self.environment_set][self.env].get(
            "waypoints_meters"
        )
        self.environment["waypoints_init"] = config[self.environment_set][self.env].get(
            "waypoints_init"
        )
        self.environment["waypoints_target"] = config[self.environment_set][self.env].get(
            "waypoints_target"
        )
        self.environment["waypoints_lane_id"] = config[self.environment_set][self.env].get(
            "waypoints_lane_id"
        )
        self.environment["waypoints_road_id"] = config[self.environment_set][self.env].get(
            "waypoints_road_id"
        )

        # --------- Image
        self.environment["height_image"] = config["agents"][self.agent][
            "camera_params"
        ]["height"]
        self.environment["width_image"] = config["agents"][self.agent]["camera_params"][
            "width"
        ]
        self.environment["center_image"] = config["agents"][self.agent][
            "camera_params"
        ]["center_image"]
        self.environment["image_resizing"] = config["agents"][self.agent][
            "camera_params"
        ]["image_resizing"]
        self.environment["new_image_size"] = config["agents"][self.agent][
            "camera_params"
        ]["new_image_size"]
        self.environment["raw_image"] = config["agents"][self.agent]["camera_params"][
            "raw_image"
        ]
        self.environment["num_regions"] = config["agents"][self.agent]["camera_params"][
            "num_regions"
        ]
        self.environment["lower_limit"] = config["agents"][self.agent]["camera_params"][
            "lower_limit"
        ]
        # States
        self.environment["states"] = config["settings"]["states"]
        self.environment["x_row"] = config["states"][self.states][0]
        self.environment["projected_x_row"] = config["states"][self.states].get("projected")

        # Actions
        self.environment["action_space"] = config["settings"]["actions"]
        self.environment["actions"] = config["actions"][self.actions]

        # Rewards
        self.environment["reward_function"] = config["settings"]["rewards"]
        self.environment["rewards"] = config["rewards"][self.rewards]
        self.environment["min_reward"] = config["rewards"][self.rewards]["min_reward"]

        # CARLA
        carla_cfg = config.get("carla", {})
        self.environment["carla_server"] = carla_cfg.get("carla_server", "localhost")
        self.environment["carla_client"] = carla_cfg.get("carla_client", 2000)
        self.environment["manager_port"] = carla_cfg.get("manager_port", 8029)
        self.environment["force_drivable_fallback"] = config["settings"].get("force_drivable_fallback", False)

        # Algorithm
        self.environment["critic_lr"] = config["algorithm"]["a2c"]["critic_lr"]
        self.environment["actor_lr"] = config["algorithm"]["a2c"]["actor_lr"]
        self.environment["model_name"] = config["algorithm"]["a2c"]["model_name"]

        ## common to all environments
        load_common_env_params(self.environment, config)

class LoadEnvVariablesPPOGazebo:
    """
    ONLY FOR DDPG algorithm
    Creates a new variable 'environment', which contains values to Gazebo env, Carla env ...
    """

    def __init__(self, config) -> None:
        """environment variable for reset(), step() methods"""
        self.environment_set = config["settings"]["environment_set"]
        self.env = config["settings"]["env"]
        self.agent = config["settings"]["agent"]
        self.states = config["settings"]["states"]
        self.actions = config["settings"]["actions"]
        self.actions_set = config["actions"][self.actions]
        self.rewards = config["settings"]["rewards"]
        ##### environment variable
        self.environment = {}
        self.environment["agent"] = config["settings"]["agent"]
        self.environment["algorithm"] = config["settings"]["algorithm"]
        self.environment["task"] = config["settings"]["task"]
        self.environment["framework"] = config["settings"]["framework"]
        self.environment["model_state_name"] = config[self.environment_set][self.env][
            "model_state_name"
        ]
        self.environment["sleep"] = config[self.environment_set][self.env][
            "sleep"
        ]
        self.environment["punish_ineffective_vel"] = config["settings"]["reward_params"]["punish_ineffective_vel"]
        self.environment["punish_zig_zag_value"] = config["settings"]["reward_params"]["punish_zig_zag_value"]
        self.environment["punish_deviation"] = config["settings"]["reward_params"]["punish_deviation"]
        self.environment["deviation_importance"] = config["settings"]["reward_params"]["deviation_importance"]
        self.environment["reward_function_tuning"] = config["settings"]["reward_params"]["function"]
        self.environment["beta_1"] = config["settings"]["reward_params"]["beta_1"]
        self.environment["use_ground_truth_for_v"] = config["settings"].get("use_ground_truth_for_v", False)


        # Training/inference
        self.environment["mode"] = config["settings"]["mode"]
        self.environment["learning_starts"] = config["settings"].get("learning_starts", 3000)
        self.environment["expert_demonstration"] = (config["settings"]["mode"] == "expert_demonstration") or config["settings"].get("expert_demonstration", False)
        retraining_ppo = config.get("retraining", {}).get("ppo", {})
        self.environment["retrain_ppo_tf_model_name"] = f"{retraining_ppo.get('retrain_ppo_tf_model_name', '')}"
        inference_ppo = config.get("inference", {}).get("ppo", {})
        self.environment["inference_ppo_tf_actor_model_name"] = inference_ppo.get(
            "inference_ppo_tf_actor_model_name"
        )
        self.environment["inference_ppo_tf_critic_model_name"] = inference_ppo.get(
            "inference_ppo_tf_critic_model_name"
        )

        # Env
        self.environment["env"] = config["settings"]["env"]
        self.environment["circuit_name"] = config[self.environment_set][self.env][
            "circuit_name"
        ]
        self.environment["launchfile"] = config[self.environment_set][self.env][
            "launchfile"
        ]
        self.environment["environment_folder"] = config[self.environment_set][self.env][
            "environment_folder"
        ]
        self.environment["robot_name"] = config[self.environment_set][self.env][
            "robot_name"
        ]
        self.environment["estimated_steps"] = config[self.environment_set][self.env][
            "estimated_steps"
        ]
        self.environment["alternate_pose"] = config[self.environment_set][self.env][
            "alternate_pose"
        ]
        self.environment["sensor"] = config[self.environment_set][self.env]["sensor"]
        self.environment["gazebo_start_pose"] = [
            config[self.environment_set][self.env]["circuit_positions_set"][0]
        ]
        self.environment["gazebo_random_start_pose"] = config[self.environment_set][
            self.env
        ]["circuit_positions_set"]
        self.environment["telemetry_mask"] = config[self.environment_set][self.env][
            "telemetry_mask"
        ]
        self.environment["telemetry"] = config[self.environment_set][self.env][
            "telemetry"
        ]

        # Image
        self.environment["height_image"] = config["agents"][self.agent][
            "camera_params"
        ]["height"]
        self.environment["width_image"] = config["agents"][self.agent]["camera_params"][
            "width"
        ]
        self.environment["center_image"] = config["agents"][self.agent][
            "camera_params"
        ]["center_image"]
        self.environment["image_resizing"] = config["agents"][self.agent][
            "camera_params"
        ]["image_resizing"]
        self.environment["new_image_size"] = config["agents"][self.agent][
            "camera_params"
        ]["new_image_size"]
        self.environment["raw_image"] = config["agents"][self.agent]["camera_params"][
            "raw_image"
        ]
        self.environment["num_regions"] = config["agents"][self.agent]["camera_params"][
            "num_regions"
        ]
        self.environment["lower_limit"] = config["agents"][self.agent]["camera_params"][
            "lower_limit"
        ]
        # States
        self.environment["states"] = config["settings"]["states"]
        self.environment["x_row"] = config["states"][self.states][0]

        # Actions
        self.environment["action_space"] = config["settings"]["actions"]
        self.environment["actions"] = config["actions"][self.actions]

        # Rewards
        self.environment["reward_function"] = config["settings"]["rewards"]
        self.environment["rewards"] = config["rewards"][self.rewards]
        self.environment["min_reward"] = config["rewards"][self.rewards]["min_reward"]

        # Algorithm
        self.environment["critic_lr"] = config["algorithm"]["ppo"]["critic_lr"]
        self.environment["actor_lr"] = config["algorithm"]["ppo"]["actor_lr"]
        self.environment["model_name"] = config["algorithm"]["ppo"]["model_name"]
        #
        self.environment["ROS_MASTER_URI"] = config["ros"]["ros_master_uri"]
        self.environment["GAZEBO_MASTER_URI"] = config["ros"]["gazebo_master_uri"]


class LoadEnvVariablesSACGazebo:
    """
    ONLY FOR DDPG algorithm
    Creates a new variable 'environment', which contains values to Gazebo env, Carla env ...
    """

    def __init__(self, config) -> None:
        """environment variable for reset(), step() methods"""
        self.environment_set = config["settings"]["environment_set"]
        self.env = config["settings"]["env"]
        self.agent = config["settings"]["agent"]
        self.states = config["settings"]["states"]
        self.actions = config["settings"]["actions"]
        self.actions_set = config["actions"][self.actions]
        self.rewards = config["settings"]["rewards"]
        ##### environment variable
        self.environment = {}
        self.environment["agent"] = config["settings"]["agent"]
        self.environment["algorithm"] = config["settings"]["algorithm"]
        self.environment["task"] = config["settings"]["task"]
        self.environment["framework"] = config["settings"]["framework"]
        self.environment["model_state_name"] = config[self.environment_set][self.env][
            "model_state_name"
        ]
        self.environment["sleep"] = config[self.environment_set][self.env][
            "sleep"
        ]
        self.environment["punish_ineffective_vel"] = config["settings"]["reward_params"]["punish_ineffective_vel"]
        self.environment["punish_zig_zag_value"] = config["settings"]["reward_params"]["punish_zig_zag_value"]
        self.environment["punish_deviation"] = config["settings"]["reward_params"]["punish_deviation"]
        self.environment["deviation_importance"] = config["settings"]["reward_params"]["deviation_importance"]
        self.environment["reward_function_tuning"] = config["settings"]["reward_params"]["function"]
        self.environment["beta_1"] = config["settings"]["reward_params"]["beta_1"]
        self.environment["use_ground_truth_for_v"] = config["settings"].get("use_ground_truth_for_v", False)


        # Training/inference
        self.environment["mode"] = config["settings"]["mode"]
        self.environment["learning_starts"] = config["settings"].get("learning_starts", 3000)
        self.environment["expert_demonstration"] = (config["settings"]["mode"] == "expert_demonstration") or config["settings"].get("expert_demonstration", False)
        self.environment["retrain_sac_tf_model_name"] = f"{config['retraining']['sac']['retrain_sac_tf_model_name']}"
        self.environment["inference_sac_tf_actor_model_name"] = config["inference"][
            "sac"
        ]["inference_sac_tf_actor_model_name"]
        self.environment["inference_sac_tf_critic_model_name"] = config["inference"][
            "sac"
        ]["inference_sac_tf_critic_model_name"]

        # Env
        self.environment["env"] = config["settings"]["env"]
        self.environment["circuit_name"] = config[self.environment_set][self.env][
            "circuit_name"
        ]
        self.environment["launchfile"] = config[self.environment_set][self.env][
            "launchfile"
        ]
        self.environment["environment_folder"] = config[self.environment_set][self.env][
            "environment_folder"
        ]
        self.environment["robot_name"] = config[self.environment_set][self.env][
            "robot_name"
        ]
        self.environment["estimated_steps"] = config[self.environment_set][self.env][
            "estimated_steps"
        ]
        self.environment["alternate_pose"] = config[self.environment_set][self.env][
            "alternate_pose"
        ]
        self.environment["sensor"] = config[self.environment_set][self.env]["sensor"]
        self.environment["gazebo_start_pose"] = [
            config[self.environment_set][self.env]["circuit_positions_set"][0]
        ]
        self.environment["gazebo_random_start_pose"] = config[self.environment_set][
            self.env
        ]["circuit_positions_set"]
        self.environment["telemetry_mask"] = config[self.environment_set][self.env][
            "telemetry_mask"
        ]
        self.environment["telemetry"] = config[self.environment_set][self.env][
            "telemetry"
        ]

        # Image
        self.environment["height_image"] = config["agents"][self.agent][
            "camera_params"
        ]["height"]
        self.environment["width_image"] = config["agents"][self.agent]["camera_params"][
            "width"
        ]
        self.environment["center_image"] = config["agents"][self.agent][
            "camera_params"
        ]["center_image"]
        self.environment["image_resizing"] = config["agents"][self.agent][
            "camera_params"
        ]["image_resizing"]
        self.environment["new_image_size"] = config["agents"][self.agent][
            "camera_params"
        ]["new_image_size"]
        self.environment["raw_image"] = config["agents"][self.agent]["camera_params"][
            "raw_image"
        ]
        self.environment["num_regions"] = config["agents"][self.agent]["camera_params"][
            "num_regions"
        ]
        self.environment["lower_limit"] = config["agents"][self.agent]["camera_params"][
            "lower_limit"
        ]
        # States
        self.environment["states"] = config["settings"]["states"]
        self.environment["x_row"] = config["states"][self.states][0]

        # Actions
        self.environment["action_space"] = config["settings"]["actions"]
        self.environment["actions"] = config["actions"][self.actions]

        # Rewards
        self.environment["reward_function"] = config["settings"]["rewards"]
        self.environment["rewards"] = config["rewards"][self.rewards]
        self.environment["min_reward"] = config["rewards"][self.rewards]["min_reward"]

        # Algorithm
        self.environment["critic_lr"] = config["algorithm"]["sac"]["critic_lr"]
        self.environment["actor_lr"] = config["algorithm"]["sac"]["actor_lr"]
        self.environment["model_name"] = config["algorithm"]["sac"]["model_name"]
        #
        self.environment["ROS_MASTER_URI"] = config["ros"]["ros_master_uri"]
        self.environment["GAZEBO_MASTER_URI"] = config["ros"]["gazebo_master_uri"]

class LoadEnvVariablesQlearnGazebo:
    """
    ONLY FOR Qlearn algorithm
    Creates a new variable 'environment', which contains Gazebo env values
    """

    def __init__(self, config) -> None:
        """environment variable for reset(), step() methods"""
        # self.agent = config["settings"]["agent"]
        # self.algorithm = config["settings"]["algorithm"]
        # self.task = config["settings"]["task"]
        # self.framework = config["settings"]["framework"]
        self.environment_set = config["settings"]["environment_set"]
        self.env = config["settings"]["env"]
        self.agent = config["settings"]["agent"]
        self.states = config["settings"]["states"]
        self.actions = config["settings"]["actions"]
        self.actions_set = config["actions"][self.actions]
        self.rewards = config["settings"]["rewards"]
        ##### environment variable
        self.environment = {}
        self.environment["agent"] = config["settings"]["agent"]
        self.environment["algorithm"] = config["settings"]["algorithm"]
        self.environment["task"] = config["settings"]["task"]
        self.environment["framework"] = config["settings"]["framework"]
        self.environment["model_state_name"] = config[self.environment_set][self.env][
            "model_state_name"
        ]
        # Training/inference
        self.environment["mode"] = config["settings"]["mode"]
        self.environment["learning_starts"] = config["settings"].get("learning_starts", 3000)
        self.environment["expert_demonstration"] = (config["settings"]["mode"] == "expert_demonstration") or config["settings"].get("expert_demonstration", False)
        self.environment["retrain_qlearn_model_name"] = config["retraining"]["qlearn"][
            "retrain_qlearn_model_name"
        ]
        self.environment["inference_qlearn_model_name"] = config["inference"]["qlearn"][
            "inference_qlearn_model_name"
        ]

        # Env
        self.environment["env"] = config["settings"]["env"]
        self.environment["circuit_name"] = config[self.environment_set][self.env][
            "circuit_name"
        ]
        # self.environment["training_type"] = config[self.environment_set][self.env][
        #    "training_type"
        # ]
        self.environment["launchfile"] = config[self.environment_set][self.env][
            "launchfile"
        ]
        self.environment["environment_folder"] = config[self.environment_set][self.env][
            "environment_folder"
        ]
        self.environment["robot_name"] = config[self.environment_set][self.env][
            "robot_name"
        ]
        self.environment["estimated_steps"] = config[self.environment_set][self.env][
            "estimated_steps"
        ]
        self.environment["alternate_pose"] = config[self.environment_set][self.env][
            "alternate_pose"
        ]
        self.environment["reset_threshold"] = config[self.environment_set][self.env].get("reset_threshold")
        strategy = config[self.environment_set][self.env].get("postprocessing_strategy", config[self.environment_set][self.env].get("detection_mode", "yolop_v1"))
        self.environment["detection_mode"] = STRATEGY_MAPPING.get(strategy, strategy)
        self.environment["fixed_delta_seconds"] = config[self.environment_set][self.env]["fixed_delta_seconds"]
        self.environment["async_forced_delta_seconds"] = config[self.environment_set][self.env]["async_forced_delta_seconds"]
        self.environment["sensor"] = config[self.environment_set][self.env]["sensor"]
        self.environment["gazebo_start_pose"] = [
            config[self.environment_set][self.env]["circuit_positions_set"][0]
        ]
        self.environment["gazebo_random_start_pose"] = config[self.environment_set][
            self.env
        ]["circuit_positions_set"]
        self.environment["telemetry_mask"] = config[self.environment_set][self.env][
            "telemetry_mask"
        ]
        self.environment["telemetry"] = config[self.environment_set][self.env][
            "telemetry"
        ]

        # Image
        self.environment["height_image"] = config["agents"][self.agent][
            "camera_params"
        ]["height"]
        self.environment["width_image"] = config["agents"][self.agent]["camera_params"][
            "width"
        ]
        self.environment["center_image"] = config["agents"][self.agent][
            "camera_params"
        ]["center_image"]
        self.environment["image_resizing"] = config["agents"][self.agent][
            "camera_params"
        ]["image_resizing"]
        self.environment["new_image_size"] = config["agents"][self.agent][
            "camera_params"
        ]["new_image_size"]
        self.environment["raw_image"] = config["agents"][self.agent]["camera_params"][
            "raw_image"
        ]
        self.environment["num_regions"] = config["agents"][self.agent]["camera_params"][
            "num_regions"
        ]
        self.environment["lower_limit"] = config["agents"][self.agent]["camera_params"][
            "lower_limit"
        ]
        # States
        self.environment["states"] = config["settings"]["states"]
        self.environment["x_row"] = config["states"][self.states][0]

        # Actions
        self.environment["action_space"] = config["settings"]["actions"]
        self.environment["actions"] = config["actions"][self.actions]

        # Rewards
        self.environment["reward_function"] = config["settings"]["rewards"]
        self.environment["rewards"] = config["rewards"][self.rewards]
        self.environment["min_reward"] = config["rewards"][self.rewards]["min_reward"]

        # Algorithm
        self.environment["alpha"] = config["algorithm"]["qlearn"]["alpha"]
        self.environment["epsilon"] = config["algorithm"]["qlearn"]["epsilon"]
        self.environment["epsilon_min"] = config["algorithm"]["qlearn"]["epsilon_min"]
        self.environment["gamma"] = config["algorithm"]["qlearn"]["gamma"]
        #
        self.environment["ROS_MASTER_URI"] = config["ros"]["ros_master_uri"]
        self.environment["GAZEBO_MASTER_URI"] = config["ros"]["gazebo_master_uri"]


class LoadEnvVariablesQlearnCarla:
    """
    ONLY FOR Qlearn algorithm
    Creates a new variable 'environment', which contains Carla env values
    """

    def __init__(self, config) -> None:
        """environment variable for reset(), step() methods"""
        # self.agent = config["settings"]["agent"]
        # self.algorithm = config["settings"]["algorithm"]
        # self.task = config["settings"]["task"]
        # self.framework = config["settings"]["framework"]
        self.environment_set = config["settings"]["environment_set"]
        self.env = config["settings"]["env"]
        self.agent = config["settings"]["agent"]
        self.states = config["settings"]["states"]
        self.actions = config["settings"]["actions"]
        self.actions_set = config["actions"][self.actions]
        self.rewards = config["settings"]["rewards"]
        ##### environment variable
        self.environment = {}
        self.environment["agent"] = config["settings"]["agent"]
        self.environment["algorithm"] = config["settings"]["algorithm"]
        self.environment["task"] = config["settings"]["task"]
        self.environment["framework"] = config["settings"]["framework"]

        # Training/inference
        self.environment["mode"] = config["settings"]["mode"]
        self.environment["learning_starts"] = config["settings"].get("learning_starts", 3000)
        self.environment["expert_demonstration"] = (config["settings"]["mode"] == "expert_demonstration") or config["settings"].get("expert_demonstration", False)
        self.environment["retrain_qlearn_model_name"] = config["retraining"]["qlearn"][
            "retrain_qlearn_model_name"
        ]
        self.environment["inference_qlearn_model_name"] = config["inference"]["qlearn"][
            "inference_qlearn_model_name"
        ]

        # Env
        self.environment["env"] = config["settings"]["env"]
        self.environment["town"] = config[self.environment_set][self.env]["town"]
        self.environment["car"] = config[self.environment_set][self.env]["car"]
        self.environment["weather"] = config[self.environment_set][self.env]["weather"]
        self.environment["weather"] = config[self.environment_set][self.env]["weather"]
        self.environment["traffic_pedestrians"] = config[self.environment_set][
            self.env
        ]["traffic_pedestrians"]
        self.environment["city_lights"] = config[self.environment_set][self.env][
            "city_lights"
        ]
        self.environment["car_lights"] = config[self.environment_set][self.env][
            "car_lights"
        ]
        self.environment["alternate_pose"] = config[self.environment_set][self.env][
            "alternate_pose"
        ]
        self.environment["save_episodes"] = config[self.environment_set][self.env][
            "save_episodes"
        ]
        self.environment["save_every_step"] = config[self.environment_set][self.env][
            "save_every_step"
        ]
        self.environment["town_switch_interval"] = config[self.environment_set][self.env].get(
            "town_switch_interval", 5
        )
        self.environment["init_pose"] = config[self.environment_set][self.env][
            "init_pose"
        ]
        self.environment["goal_pose"] = config[self.environment_set][self.env][
            "goal_pose"
        ]
        self.environment["filter"] = config[self.environment_set][self.env]["filter"]
        self.environment["generation"] = config[self.environment_set][self.env][
            "generation"
        ]
        self.environment["rolename"] = config[self.environment_set][self.env][
            "rolename"
        ]
        self.environment["gamma"] = config[self.environment_set][self.env]["gamma"]
        self.environment["sync"] = config[self.environment_set][self.env]["sync"]
        self.environment["reset_threshold"] = config[self.environment_set][self.env].get("reset_threshold")
        self.environment["spawn_points"] = config[self.environment_set][self.env].get("spawn_points")
        self.environment["eval_poses"] = config[self.environment_set][self.env].get("eval_poses")
        self.environment["device"] = config["settings"].get("device") or config[self.environment_set][self.env].get("device") or "auto"
        self.environment["waypoints_meters"] = config[self.environment_set][self.env][
            "waypoints_meters"
        ]
        self.environment["waypoints_init"] = config[self.environment_set][self.env][
            "waypoints_init"
        ]
        self.environment["waypoints_target"] = config[self.environment_set][self.env][
            "waypoints_target"
        ]
        self.environment["waypoints_lane_id"] = config[self.environment_set][self.env][
            "waypoints_lane_id"
        ]
        self.environment["waypoints_road_id"] = config[self.environment_set][self.env][
            "waypoints_road_id"
        ]

        # --------- Image
        self.environment["height_image"] = config["agents"][self.agent][
            "camera_params"
        ]["height"]
        self.environment["width_image"] = config["agents"][self.agent]["camera_params"][
            "width"
        ]
        self.environment["center_image"] = config["agents"][self.agent][
            "camera_params"
        ]["center_image"]
        self.environment["image_resizing"] = config["agents"][self.agent][
            "camera_params"
        ]["image_resizing"]
        self.environment["new_image_size"] = config["agents"][self.agent][
            "camera_params"
        ]["new_image_size"]
        self.environment["raw_image"] = config["agents"][self.agent]["camera_params"][
            "raw_image"
        ]
        self.environment["num_regions"] = config["agents"][self.agent]["camera_params"][
            "num_regions"
        ]
        self.environment["lower_limit"] = config["agents"][self.agent]["camera_params"][
            "lower_limit"
        ]
        # States
        self.environment["states"] = config["settings"]["states"]
        self.environment["x_row"] = config["states"][self.states][0]

        # Actions
        self.environment["action_space"] = config["settings"]["actions"]
        self.environment["actions"] = config["actions"][self.actions]

        # Rewards
        self.environment["reward_function"] = config["settings"]["rewards"]
        self.environment["rewards"] = config["rewards"][self.rewards]
        self.environment["min_reward"] = config["rewards"][self.rewards]["min_reward"]

        # Algorithm
        self.environment["alpha"] = config["algorithm"]["qlearn"]["alpha"]
        self.environment["epsilon"] = config["algorithm"]["qlearn"]["epsilon"]
        self.environment["epsilon_min"] = config["algorithm"]["qlearn"]["epsilon_min"]
        self.environment["gamma"] = config["algorithm"]["qlearn"]["gamma"]

        # CARLA
        self.environment["carla_server"] = config["carla"]["carla_server"]
        self.environment["carla_client"] = config["carla"]["carla_client"]
