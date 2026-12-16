[![Publish Docker image](https://github.com/JdeRobot/BehaviorMetrics/actions/workflows/main.yml/badge.svg)](https://github.com/JdeRobot/BehaviorMetrics/actions/workflows/main.yml)
[![Publish 10.1-cudnn7 Docker image](https://github.com/JdeRobot/BehaviorMetrics/actions/workflows/generate_docker_10_1_cudnn7.yml/badge.svg)](https://github.com/JdeRobot/BehaviorMetrics/actions/workflows/generate_docker_10_1_cudnn7.yml)
[![Publish cuda 11 Docker image](https://github.com/JdeRobot/BehaviorMetrics/actions/workflows/generate_docker_cuda_11.yml/badge.svg)](https://github.com/JdeRobot/BehaviorMetrics/actions/workflows/generate_docker_cuda_11.yml)
# Behavior Metrics

This software tool provides evaluation capabilities for autonomous driving solutions using simulation. 
We provide a series of quantitative metrics for the evaluation of autonomous driving solutions with support for two simulators, [CARLA](https://carla.org/) (main supported simulator) and [gazebo](https://gazebosim.org/home) (partial support).
Currently supported tasks include:

* Follow-lane
* Driving in traffic
* Navigation

Each task comes with its custom evaluation metrics that can help compare autonomous driving solutions.
The main component of the ego vehicle is the controller (brain), which receives sensor data, manipulates it and generates robot control commands based on it. 
The inner part of the brain can be controlled by an end-to-end deep learning model, written in Tensorflow or PyTorch, a reinforcement learning policy, or even an explicitly programmed policy.

The software provides two main pipelines, a graphical user interface (GUI) and a headless mode (scripted). 
The first one is intended for testing one brain+model (controller) at a time and debugging it visually while the headless mode is intended for running lots of experiments at the same time for comparison of a batch of brain+models (controllers) in different scenarios.


![alt text](./assets/behavior_metrics_paper_behavior_metrics_full_architecture.png)


### Installation

For more information about the project and how to install it, you can consult the [website of Behavior Metrics](https://jderobot.github.io/BehaviorMetrics/). 

### Examples

We provide examples for the follow-lane task using CARLA:

* For an example of a robot brain using a Tensorflow model for control with GUI pipeline, run:

```
python3 driver_carla.py -c configs/CARLA/default_carla_tensorflow.yml -g
```

* For an example of a robot brain using a PyTorch model for control with GUI pipeline, run:

```
python3 driver_carla.py -c configs/CARLA/default_carla_torch.yml -g
```

* For an example of an explicitly programmed robot brain with GUI pipeline, run:

```
python3 driver_carla.py -c configs/CARLA/default_carla.yml -g
```

* For an example of the headless pipeline, run:

```
python3 driver_carla.py -c configs/CARLA/default_carla_multiple.yml -s
```
### Citation

Check out the paper [website](https://roboticslaburjc.github.io/publications/2024/behavior_metrics_an_open_source_assessment_tool_for_autonomous_driving_tasks).

If you find our repo useful, please cite us as:
```bibtex
@article{PANIEGO2024101702,
title = {Behavior metrics: An open-source assessment tool for autonomous driving tasks},
journal = {SoftwareX},
volume = {26},
pages = {101702},
year = {2024},
issn = {2352-7110},
doi = {https://doi.org/10.1016/j.softx.2024.101702},
url = {https://www.sciencedirect.com/science/article/pii/S2352711024000736},
author = {Sergio Paniego and Roberto Calvo-Palomino and JoséMaría Cañas},
keywords = {Evaluation tool, Autonomous driving, Imitation learning},
abstract = {The development and validation of autonomous driving solutions require testing broadly in simulation. Addressing this requirement, we present Behavior Metrics (BM) for the quantitative and qualitative assessment and comparison of solutions for the main autonomous driving tasks. This software provides two evaluation pipelines, one with a graphical user interface used for qualitative assessment and the other headless for massive and unattended tests and benchmarks. It generates a series of quantitative metrics complementary to the simulator’s, including fine-grained metrics for each particular driving task (lane following, driving in traffic, route navigation, etc.). It provides a deeper and broader understanding of the solutions’ performance and allows their comparison and improvement. It uses and supports state-of-the-art open software such as the reference CARLA simulator, the ROS robotics middleware, PyTorch, and TensorFlow deep learning frameworks. BehaviorMetrics is available open-source for the community.}
}
```


### Contributing to the project

If you want to contribute, please first check out [CONTRIBUTING.md](CONTRIBUTING.md) section.

<img src="https://jderobot.github.io/assets/images/projects/neural_behavior/autonomous.jpeg" alt="config" style="zoom:20%;" />


### Evaluation modes

Behavior Metrics provides two different evaluation modes, GUI evaluation and headless.

#### GUI

In this mode, activated with flag `-g`, the simulator and software application are displayed.

* Video:

[![GUI video](https://img.youtube.com/vi/ze_LDkmCymk/0.jpg)](https://www.youtube.com/watch?v=ze_LDkmCymk)

* Scheme:

![GUI scheme](./assets/behavior_metrics_paper_behavior_metrics_gui.png)

#### Headless

In this mode, activated with flag `-s`, the evaluation is conducted without graphical interface.

* Video:

[![Headless video](https://img.youtube.com/vi/rcrOF5t3MC4/0.jpg)](https://www.youtube.com/watch?v=rcrOF5t3MC4)

* Scheme:

![Headless scheme](./assets/behavior_metrics_paper_headless.png)

### Robot controller

The robot controller (brain folder) is the main controller of the ego vehicle.

![alt text](./assets/behavior_metrics_paper_robot_controller.png)

Behavior Metrics uses a publish/subscribe design to communicate with the simulator

![alt text](./assets/behavior_metrics_publish_subscribe.png)

## Using RL-Studio Trained Models in BehaviorMetrics

BehaviorMetrics is now architecturally linked with **RL-Studio** to ensure a Single Source of Truth (SSOT) for perception logic and observation formatting. This guarantees that agents are evaluated under the exact same mathematical conditions they were trained on.

### The Synchronization Architecture
1. **Dynamic Path Injection:** When BehaviorMetrics loads a brain (via `brains_handler.py`), it automatically mounts the `RL-Studio` directory into the Python path.
2. **Shared Perception:** Instead of relying on duplicated scripts, BehaviorMetrics' inference brains (e.g., `brain_carla_sb_sac_yolop.py`) directly import `detect_lanes_yolop_v1_hybrid_agent` and other utilities from `RL-Studio`.
3. **Shared Observation Formatting:** The generation of the state vector (normalizing coordinates, calculating the target speed `v_goal`, and packing the array) is now entirely handled by the `CarlaObservationBuilder` class inside `RL-Studio`.

### How to Evaluate a New Model
Because the systems are linked, the workflow is extremely straightforward:
1. Train your agent in `RL-Studio` (e.g., `train_followlane_bs_sac_f1_carla.py`).
2. Tweak your YOLOP logic, curvature calculations, or observation space within `RL-Studio` as needed during training.
3. Open the corresponding execution brain in `my-BehaviorMetrics` (e.g., `brain_carla_sb_sac_yolop.py`).
4. Ensure the `brain.sac_agent = SAC.load(...)` path points to your new `best_model.zip`.
5. Press "Play" in BehaviorMetrics. The GUI will instantly use your newly trained weights *and* automatically inherit any geometric or structural perception changes you made in `RL-Studio`. 

*Note: You no longer need to manually copy `YOLOP` files, weights, or update array-flattening logic between the two repositories.*

## Running CARLA Benchmarks on Custom Ports

By default, BehaviorMetrics connects to the CARLA server on port `2000`. If you need to run evaluations against a CARLA server running on a different port (e.g., `5013`), you can use the `CARLA_PORT` environment variable.

The software (including all ROS launch files and brain scripts) will automatically read this variable and configure the `carla_ros_bridge` and client connections accordingly.

**GUI Mode:**
```bash
cd my-BehaviorMetrics/behavior_metrics
CARLA_PORT=5013 python driver_carla.py -c configs/CARLA/default_carla_benchmark_yolop_town04.yml -g
```

**Headless (TUI) Mode:**
```bash
cd my-BehaviorMetrics/behavior_metrics
CARLA_PORT=5013 python driver_carla.py -c configs/CARLA/default_carla_benchmark_yolop_town04.yml -t
```

## Technical Notes on Spawn Orientation

Previously, the system used a hardcoded `POINTS_PER_MAP` list in `utils/controller_carla.py`. Since those points didn't always have correct lane directionality, the script used a `yaw_offset` of `180.0` degrees if the `right` (clockwise) flag was False to manually turn the car around.

We have now switched to **CARLA Native Spawn Points** (`self.carla_map.get_spawn_points()`). These points are "lane-aware" and already face the legal direction of travel for the specific lane they belong to. 

**Note for future debugging:**
The following logic was **removed** from `set_car_init_pose` because it caused the Autopilot to try and U-turn against traffic:
```python
# REMOVED LOGIC:
if not right:
    yaw_offset += 180.0 # Do not set this back unless using hardcoded non-lane-aware points
```
If you ever revert to hardcoded coordinates that lack orientation, you may need to restore this `if not right` check to ensure the car isn't spawning sideways.
