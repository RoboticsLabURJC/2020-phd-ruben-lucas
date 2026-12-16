# RL-Studio Algorithms Directory Organization

This directory organizes reinforcement learning algorithm implementations and backends.

---

## 1. CAV Paper Replication Algorithms

For the CAV manuscript benchmarks (Sections 4.1, 4.2, 4.3), state-of-the-art continuous control algorithms are driven via **Stable-Baselines3 (PyTorch)**:

- **Soft Actor-Critic (SAC)**: Standard continuous off-policy actor-critic with entropy maximization.
- **Twin Delayed DDPG (TD3)**: Clipped double Q-learning with delayed policy updates.
- **Deep Deterministic Policy Gradient (DDPG)**: Continuous deterministic off-policy RL.
- **Proximal Policy Optimization (PPO)**: On-policy clipped surrogate objective policy gradient.

These algorithms are invoked from `agents/auto_carla/followlane/` using the SB3 backend.

---

## 2. Ongoing & Experimental Algorithms (`algorithms/ongoing_tests/`)

- **SAC with Jump-Start Reinforcement Learning (JSRL)**: `algorithms/ongoing_tests/sac_jsrl.py`
- **Constrained / Lagrangian SAC**: `algorithms/ongoing_tests/sac_lagrangian.py`

---

## 3. Legacy Custom Implementations

- `ddpg.py`, `ddpg_torch.py`: Custom DDPG implementations.
- `dqn_keras.py`, `dqn_torch.py`: Discrete DQN implementations for classic control.
- `ppo.py`, `ppo_continuous.py`: Custom PPO implementations.
- `qlearn.py`, `qlearn_multiple_states.py`: Tabular Q-learning implementations.
