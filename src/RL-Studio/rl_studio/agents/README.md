# Agents

In order to config, launch and work with RL-Stdio, it is necesary to understand the config.yaml file. Next we show you diferent options to get the most of our tool.

## Agent: F1 - Task: Follow Line - Algorithm: Q-learn - Mode: training or retraining

We provide a file with the necesary configuration, which you can use it directly through the CLI:
```bash
python rl-studio.py -f config/config_training_followline_qlearn_f1_gazebo.yaml

```


### Main configuration options


```yaml
settings:
  algorithm: qlearn
  task: follow_line
  environment: simple # circuit
  mode: training # retraining
  agent: f1
  simulator: gazebo # carla
  framework: _ # not necesary for Q-learn
```
In retraining mode, you have to configure Q table name to load in training

```yaml
retraining:
  qlearn:
    retrain_qlearn_model_name: "20230104-211624_Circuit-simple_States-sp1_Actions-simple_Rewards-followline_center_epsilon-0.95_epoch-1_step-184_reward-1310-qtable.npy"

```





## Agent: F1 - Task: Follow Line - Algorithm: Q-learn - Mode: inference






## How to use DDPG in F1 - Follow line - camera sensor with DDPG algorithm

For Formula1 F1 agent follows line with camera sensor, the main features are:

- **state/observation**: Currently there are two ways to generate the input state that feeds the RL algorithm through a camera: **simplified perception of n points** or the **raw image**.
  With simplified perception, the image is divided into regions and the points of the road central line generate the state that feeds the neural network.
  In case the input space is raw image, the state is the image obtained by the camera sensor. This image must be resized so that it can be processed by the neural networks.

- **actions**: _discrete_ or _continuous_. In the case of discrete actions, sets of pairs [linear velocity, angular velocity] specific to each circuit are generated. The continuous actions are established with the minimum and maximum ranges of linear and angular velocity.

- **reward**: _discrete_ or _linear_. The discrete reward function generates values ​​obtained by trial and error where the reward is bigger or lower according to the distance to the road line center. The linear reward function is determined by the relationship between the linear and angular velocity of the car and its position with respect to the center line of the road.

## Setting Params in DDPG F1 - follow line camera sensor

The parameters must be configured through the config.yaml file in the /config directory. The most relevant parameters are:

Agent:

- image_resizing: 10. Generally the size of the image captured by the camera sensor is determined in the agent configuration and the standard is 480x640 pixels. This size is too large for neural network processing so it should be reduced. This variable determines the percentage of image size reduction, i.e. 10 means that it is reduced to 10% of its original size, so in the default size the image is reduced to 48x64 pixels.

- new_image_size: 32. It gives us another way of reducing the image for processing in neural networks. In this case, the parameter determined here generates an image of size number x number, i.e., 32x32, 64x64... which is more efficient for processing in neural networks.

- raw_image: False. It is a Boolean variable that, if True, takes as input state of the neural network, the raw image obtained by the camera sensor. If this variable is False, the image obtained will be preprocessed and converted to black and white to obtain the necessary information and then it will be reduced in size to feed the neural network.

- State_space: image or sp1, sp3... gives us the distance in pixels down from line that marks the horizon of the road.

---

## Deep Q Networks (DQN)

Based on [Human-level control through deep reinforcement learning whitepaper](https://www.nature.com/articles/nature14236?wm=book_wap_0005), it allows working with multidimensional states through Deep Neural Nets and discrete actions.

## How to use DQN in F1 - Follow line - camera sensor with DQN algorithm

Like DDPG Formula1 F1 agent following the line with camera sensor, the main features are:

- **state/observation**: Currently there are two ways to generate the input state that feeds the RL algorithm through a camera: **simplified perception of n points** or the **raw image**.
  With simplified perception, the image is divided into regions and the points of the road central line generate the state that feeds the neural network.
  In case the input space is raw image, the state is the image obtained by the camera sensor. This image must be resized so that it can be processed by the neural networks.

- **actions**: only _discrete_ working like DDPG F1 agent.

- **reward**: _discrete_ or _linear_. The discrete reward function generates values ​​obtained by trial and error where the reward is bigger or lower according to the distance to the road line center. The linear reward function is determined by the relationship between the linear and angular velocity of the car and its position with respect to the center line of the road.

## Setting Params in DQN F1 - follow line camera sensor

The parameters must be configured through the config.yaml file in the /config directory. The most relevant parameters are:

Agent:

- image_resizing: 10. Generally the size of the image captured by the camera sensor is determined in the agent configuration and the standard is 480x640 pixels. This size is too large for neural network processing so it should be reduced. This variable determines the percentage of image size reduction, i.e. 10 means that it is reduced to 10% of its original size, so in the default size the image is reduced to 48x64 pixels.

- new_image_size: 32. It gives us another way of reducing the image for processing in neural networks. In this case, the parameter determined here generates an image of size number x number, i.e., 32x32, 64x64... which is more efficient for processing in neural networks.

- raw_image: False. It is a Boolean variable that, if True, takes as input state of the neural network, the raw image obtained by the camera sensor. If this variable is False, the image obtained will be preprocessed and converted to black and white to obtain the necessary information and then it will be reduced in size to feed the neural network.

- State_space: image or sp1, sp3... gives us the distance in pixels down from line that marks the horizon of the road.

---

## Perception System Upgrades & Performance Tests

To optimize centerline stability and prevent unrealistic pathing on curved and straight roads, the following upgrades were recently introduced in `/home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/envs/carla/utils/perceptions_benchmark_automatic.py`:

1. **Dynamic Overlap-Based Centerline Estimation:** Upgraded the single-line fallback centering logic to dynamically learn the lane width and perspective convergence rate using direct, real-time measurements in frames where both lines are present.
2. **Parallel Slope Preservation:** Added a parallel shift mode for short overlaps ($< 40\text{px}$) to perfectly preserve the exact slope and curvature of the visible line without generating artificial bends or joints.
3. **80px Boundary Margin:** Extended the boundary-touching margin from $2\text{px}$ to $80\text{px}$ to filter out noisy drivable area boundaries that expand horizontally near image borders.
4. **Conditional Upward Extrapolation:** To test and optimize centerline slope stability, upward mathematical 2nd-degree extrapolation is now disabled when 2 lane lines are elected, but remains dynamically re-enabled when exactly 1 lane line is elected to guarantee smooth path generation all the way up to the horizon.

## Real-Time Perception-Control Logging Telemetry (TensorBoard)

During active training (e.g., running your stable-baselines3 SAC pipelines), this workspace is configured with a high-fidelity diagnostic callback that logs detailed, step-by-step performance metrics directly to TensorBoard:

* **Location:** `agents/auto_carla/followlane/train_followlane_bs_sac_f1_carla.py` (via **`SACDiagnosticCallback`**)
* **Steering Oscillation/Spike Metric:** **`diag/zig_zag_punish`** (records the immediate angular velocity and steering wheel spikes/oscillation penalties).
* **Observation Noise/Deviation Metric:** **`diag/center_distance`** (records the raw center-distance tracking error of the agent at every step).
* **How to Analyze:** Open TensorBoard, load your run under `/TensorBoard`, and plot `diag/zig_zag_punish` side-by-side with `diag/center_distance` to visually analyze and correlate how observation/perception drops trigger steering spikes in real-time during training!
