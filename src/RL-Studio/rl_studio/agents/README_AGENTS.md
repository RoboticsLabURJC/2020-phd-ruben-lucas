# RL-Studio Agents Directory Organization

This directory organizes agent trainer implementations in RL-Studio, categorizing them between the **CAV Manuscript Paper Replication** and **Ongoing / Experimental Research**.

---

## 1. CAV Paper Replication Agents (`agents/cav_paper/`)

These agents implement the continuous Deep Reinforcement Learning control policies evaluated in the CAV manuscript (*"Autonomous Vehicle Lane-Following via Off-Policy Deep Reinforcement Learning and Multi-Task Vision Perception"*):

| Algorithm | Paper Section | Canonical Agent File | Paper Link |
| :--- | :--- | :--- | :--- |
| **SAC** | Section 4.1, 4.2, 4.3 | `train_followlane_bs_sac_f1_carla.py` | `agents/cav_paper/train_sac.py` |
| **PPO** | Section 4.1 | `train_followlane_bs_ppo_f1_carla_tf.py` | `agents/cav_paper/train_ppo.py` |
| **DDPG** | Section 4.1 | `train_followlane_bs_ddpg_f1_carla_tf.py` | `agents/cav_paper/train_ddpg.py` |
| **TD3** | Section 4.1 | `train_followlane_bs_td3_f1_carla_tf.py` | `agents/cav_paper/train_td3.py` |

---

## 2. Ongoing & Experimental Agents (`agents/ongoing_tests/`)

These agents are actively under development or represent separate research thrusts:

- **Adaptive Cruise Control (ACC):** `agents/auto_carla/acc/`
- **Jump-Start Reinforcement Learning (JSRL):** `train_followlane_bs_sac_jsrl.py`
- **Constrained / Safe RL (Lagrangian SAC):** `train_followlane_sac_lagrangian_carla.py`
- **Advantage Actor-Critic (A2C):** `train_followlane_bs_a2c_f1_carla_tf.py`
- **Hyperparameter Tuning:** `agents/auto_carla/hyperparameter_tuning/`

---

## 3. Legacy & Other Simulators

- `agents/f1/`: Gazebo F1 racing agents.
- `agents/cartpole/`, `agents/mountain_car/`, `agents/pendulum/`, `agents/turtlebot/`: Classic RL environments.
