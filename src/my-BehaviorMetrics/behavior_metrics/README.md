<a href="https://mmg-ai.com/en/"><img src="https://jderobot.github.io/assets/images/logo.png" width="100 " align="right" /></a>

# [DEPRECATED] Behavior Metrics Library

## **Please don't use this README since it's outdated. Checkout current [website](https://jderobot.github.io/BehaviorMetrics/)**


- [Usage](#usage)
- [CARLA Benchmarking](#carla-benchmarking)
- [Dataset](#datasets)
- [Models](#models)
- [Solutions](#solutions)
  - [Manual Solution](#manual-solution)
  - [Classification Network](#classification-network)
  - [Regression Network](#regression-network)
- [FAQ](#faq)

The objective of this project is to **take images** from the camera on a circuit where the mission is to follow a red line to complete a lap of the circuit **using classification and regression neural networks**.

## CARLA Benchmarking

This library includes tools for automated benchmarking and experiment execution in the CARLA simulator.

### 1. Running Experiments with `driver_carla.py`

The `driver_carla.py` script is the main entry point for running automated experiments. It can execute a batch of runs across multiple worlds, brains, and repetitions as defined in a YAML configuration file.

**Execution:**
```bash
python3 driver_carla.py -c configs/CARLA/default_carla_benchmark_yolop_town01.yml -s
```
* `-c`: Path to the configuration file.
* `-s`: Run in script mode (automated).

**Configuration for Repetitions:**
To run multiple repetitions of the same experiment, add the following to your YAML config:
```yaml
Behaviors:
    Experiment:
        Repetitions: 5
        Timeout: [600] # Timeout in seconds for each world
```

### 2. High-level Benchmarking with `orchestrator.py`

The `orchestrator.py` script is a wrapper that runs a sequence of benchmarks across different CARLA towns using predefined YOLOP configs. It is designed to evaluate a brain's performance across various environments automatically.

**Execution:**
```bash
python3 orchestrator.py
```

### 3. Output Artifacts

Each experiment run generates a timestamped folder (e.g., `20260506-120000_brain_name_town_name`) containing:
* **`.json` Stats**: Detailed metrics including completed distance, mean brain frequency, GPU inference time, collisions, and infractions.
* **`.bag` File**: ROS bag recording the experiment's topics for offline analysis.
* **Snapshots**: JPEG images capturing the first and last frames from the vehicle's cameras.
* **Aggregated Metrics**: After a batch of experiments completes, an `_experiments_metrics` folder is created with global statistics and comparison plots.
* **BEV Snapshots**: `orchestrator.py` saves Bird's Eye View snapshots in the `benchmark_snapshots/` directory, showing the full path taken by the vehicle on the map.

### 4. Custom Logical Lane Invasion Detection (July 2026 Aligned)
To eliminate frequent, false-positive "ghost" lane invasions triggered on curved roads by CARLA's raw OpenDrive-based `sensor.lane_invasion` (which checks the vehicle's entire rectangular footprint rather than smooth tires, clipping mathematically curved segments), Behavior Metrics implements a **logical distance offset check** from the lane centerline.

* **Trigger Threshold:** A discrete lane invasion event is registered only when the vehicle's lateral deviation from the lane center exceeds **`1.20 meters`** (representing half standard lane width 1.75m minus half vehicle width 0.9m + curve safety buffer of 0.35m to prevent OpenDrive alignment false positives).
* **Robust Verification:** This eliminates polygon-clipping false warnings from OpenDrive during tight turns, reporting true, objective lane violations.

#### How to Rollback to ROS-Sensor based Lane Invasions:
If you need to restore the raw ROS-sensor based lane invasion count in the future:
1. Open `utils/metrics_carla.py`.
2. Locate the logical check block:
   ```python
   # --- LOGICAL LANE INVASION CALCULATION (Option 1) ---
   ...
   # Overwrite the experiment metrics to reflect highly robust logical lane invasions
   experiment_metrics['lane_invasions'] = len(logical_lane_invasion_checkpoints)
   ```
3. Revert this assignment to count using the raw list registered by ROS in the bag reader:
   ```python
   experiment_metrics['lane_invasions'] = len(lane_invasion_checkpoints_different)
   ```

## Info

- More detailed info at my [Github-pages](https://roboticslaburjc.github.io/2017-tfm-vanessa-fernandez/).


## Datasets

There are currently **two sets** of data to train the neural network that resolves the circuit. One contains **images of all types** such as straights and curves and the other contains **only the curves** of the circuit. The second one is smaller and the results are good enough to solve a lap of the circuit.

- [Complete dataset](http://wiki.jderobot.org/store/jmplaza/uploads/deeplearning-datasets/vision-based-end2end-learning/complete_dataset.zip).
- [Curve dataset](http://wiki.jderobot.org/store/jmplaza/uploads/deeplearning-datasets/vision-based-end2end-learning/curves_only.zip).

## Models

The models used in this repository are the following:

| Model                     | Links                                                        | Image                                                       |
| ------------------------- | ------------------------------------------------------------ | ----------------------------------------------------------- |
| PilotNet                  | [Paper](https://arxiv.org/pdf/1704.07911.pdf). [Nvidia source.](https://devblogs.nvidia.com/explaining-deep-learning-self-driving-car/) | [Structure](./docs/imgs/model_pilotnet.png)                 |
| TinyPilotNet              | [Javier del Egido Sierra](https://ebuah.uah.es/dspace/bitstream/handle/10017/33946/TFG_Egido_Sierra_2018.pdf?sequence=1&isAllowed=y) TFG's. | -                                                           |
| LSTM                      | [Info](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) | -                                                           |
| LSTM TinyPilotNet         | -                                                            | [Structure](./docs/imgs/model_lstm_tinypilotnet.png)        |
| Deepest LSTM TinyPilotNet | [Javier del Egido Sierra](https://ebuah.uah.es/dspace/bitstream/handle/10017/33946/TFG_Egido_Sierra_2018.pdf?sequence=1&isAllowed=y) TFG's. | [Structure](./docs/imgs/model_deepestlstm_tinypilotnet.png) |
| ControlNet                | -                                                            | [Structure](./docs/imgs/model_controlnet.png)               |
| Stacked                   | -                                                            | [Structure](./docs/imgs/model_stacked.png)                  |
| Stacked Dif or Temporal   | -                                                            | -                                                           |

The models are available in the [following repository](http://wiki.jderobot.org/store/jmplaza/uploads/deeplearning-models/models.zip).


## Installation

- First of all, we need to **install the JdeRobot environment** packages. We need two packages: [JdeRobot-base](https://github.com/JdeRobot/base) and [JdeRobot-assets](https://github.com/JdeRobot/assets). You can follow [this tutorial](https://github.com/JdeRobot/base#getting-environment-ready) for the complete installation.

- Install ROS plugins typing:

    ```bash
    sudo apt install ros-melodic-gazebo-plugins
    ```

- Clone the repository :

    ```bash
    git clone https://github.com/RoboticsLabURJC/2017-tfm-vanessa-fernandez.git
    ```

- Create and activate a virtual environment:

    ```bash
    virtualenv -p python2.7 --system-site-packages neural_behavior_env
    ```

- Install `requirements`:

  ```bash
  pip install -r requirements.txt
  ```

- Launch Gazebo with the F1 world through the command:

    ```bash
    roslaunch /opt/jderobot/share/jderobot/gazebo/launch/f1_1_simplecircuit.launch
    ```

- Then you have to execute the application, which will incorporate your code:

    ```bash
    python2 driver.py driver.yml
    ```


## Usage

### 1. Manual Solution

For this solution, the **code developed in the robotics course of the Official Master's Degree** in **Computer Vision** has been used. The structure of the project allows to combine between the different solutions. As a first approach, the one developed manually by a student or user is used.

An excerpt of the solution can be seen in the following gif:

<img src="../docs/assets/images/piloto_esplicito.gif" alt="piloto_esplicito" style="zoom:40%;" />



### 2. Classification Network

The solution using **classification networks** leaves a somewhat slower solution than the manual solution but equally useful. A piece of the solution can be seen in the following gif.

<img src="./docs/assets/images/piloto_neuronal.gif" alt="piloto_neuronal" style="zoom:40%;" />

Depending on the type of network you want to run (normal or cropped) you have to change the size of the images entering the network in the `ckassification_network.py` file.

For **cropped images**, the values are:

```python
. . .
self.img_height = 60
self.img_width = 160
. . . 
```

You also need to change the predict method to configure it to the image type:

```python
def predict(self):
    input_image = self.camera.getImage()
    # Preprocessing
    img = cv2.cvtColor(input_image.data[240:480, 0:640], cv2.COLOR_RGB2BGR)
    . . .
```

For **normal images**, the default value is:

```python
. . . 
self.img_height = 120
. . .
```

The `predict` method is the same but without cropping the image:

```python
def predict(self):
    input_image = self.camera.getImage()
    # Preprocessing
    img = cv2.cvtColor(input_image.data, cv2.COLOR_RGB2BGR)
    . . .
```

In the same file you can specify the number of output classes, which refers to the number of possible rotation angles.

```python
self.num_classes_w = 7
```

#### Train Classification Network

To train the classification network to run the file:

```bash
cd 2017-tfm-vanessa-fernandez/Follow Line/dl-driver/Net/Keras/ 
python classification_train.py
```

When the program is running it will ask for data to know the characteristics of the network to be trained:

1. **Choose one of the options for the number of classes:** *Choose the number of classes you want, typically 4-5 for `v` parameter and 2, 7 or 9 for `w` parameter. Depending on the dataset created, there are different classifications in the json depending on the number of classes for each screen.*

2. **Choose the variable you want to train:** `v` or `w`: *here you put `v` or `w` depending on the type of speed you want to train (traction or turn).*

3. **Choose the type of image you want:** `normal` or `cropped`: *you can choose `normal` or `cropped`. If you want to train with the full image you have to choose `normal` and if you want to train with the cropped image choose `cropped`.*

4. **Choose the type of network you want: normal, biased or balanced:** *this option refers to the type of dataset or training you want.* 

   *The documentation talks about having on the one hand a training with the whole dataset without any type of treatment of the number of images for each class (there were many more straight lines than curves) or using a balanced dataset that we created keeping the same number of images for each class (v and w),* 

   *To train with that configuration, set the `normal` option. To train with balanced dataset, set the option: `balanced`.*

   *And finally, `biased` refers to you training with the full dataset (unbalanced) but in training you put weights to each class with `class_weigth` type.*

   ```python
   class_weight = {0: 4., 1: 2., 2: 2., 3: 1., 4:2., 5: 2., 6: 3.}
   ```

   *then with this option you can give more weight to the kinds of curves than straight lines. In that example the class 0 is the class `radically_left` and the 6 would be `radically_right`. The option that worked best was that of 'biased'.*

5. **Choose the model you want to use:** `lenet`, `smaller_vgg` or `other`: *Here you have to choose the model you want to train. The option that offers the best results is `smaller_vgg`. The `lenet` model gave very bad results because it was very basic. The `other` model loaded another model that gives worse results. The files containing the network models as such are in the folder `models/`. For classification you have them in `classification_model.py` for regression in `model_nvidia.py`.*

### 3. Regression Network

If you want to train the regression network you have to run the `regression_train.py` file which is in the `/net/keras/` path. To run it, type `python train.py`. When you run it, it will ask you for the parameters for the training.

1. **Choose the type of image you want:** `normal` or `cropped`: *you can choose `normal` or `cropped`. If you want to train with the full image you have to choose `normal` and if you want to train with the cropped image choose `cropped`.*

2. **Choose the type of network you want**: The available options are:

   - `pilotnet`.
   - `tinypilotnet`.
   - `lstm_tinypilotnet`. 
   - `lstm`
   - `deepestlstm_tinypilotnet`.
   - `controlnet`
   - `stacked`
   - `stacked_dif` or `temporal`. 

   

## FAQ

### Install Graphviz:

- Problem

    ```
    E: Unmet dependencies. Try 'apt-get -f install' with no packages (or specify a solution).
    ```

- Solution

    ```
    sudo apt autoclean && apt-get -f install && sudo dpkg --configure -a && sudo apt-get -f install
    ```
## Perception Pipeline Architecture (YOLOPv2)

The benchmarking library employs a complex, multi-stage perception pipeline to convert raw RGB camera feeds into mathematically stable lane boundaries for the RL agent. When using the yolop_v1_clean agent, the process flows through the following discrete stages:

### 1. Neural Network Inference
- **Input:** Raw BGR Image
- **Execution:** The image is passed through the pre-trained YOLOPv2 PyTorch model.
- **Output:** The network produces two primary tensors:
  - ll_seg_out: Logits representing the probability of a pixel belonging to a lane line.
  - da_seg_out: Logits representing the probability of a pixel belonging to the drivable area.
- **Post-Processing:** The tensors are passed through a Sigmoid/Softmax layer, interpolated back to the original image resolution, and thresholded to create strict binary masks. A morphological closing operation is applied to fill tiny internal gaps.

### 2. Pre-Processing A: Junction Severing
- **Problem:** When lane lines merge, fork, or cross, they create complex topological junctions. If left intact, algorithms cannot distinguish between the left line and the right line.
- **Action:** 
  1. The binary lane mask is skeletonized using fast OpenCV morphological thinning.
  2. A 3x3 filter scans the skeleton to identify pixels with more than two neighbors (Junction Points).
  3. A large circle is drawn in black over every detected junction on the original thick mask, cleanly slicing the complex intersection into isolated, simple line segments.

### 3. Pre-Processing B: Dashed Line Joiner
- **Problem:** Dashed center-lines are perceived as isolated blobs, which breaks mathematical continuity.
- **Action:**
  1. Connected components analysis isolates every separate blob.
  2. A directional vector is calculated for every blob (pointing upwards).
  3. A spatial and angular distance function evaluates every possible pair of blobs. If two blobs point in the same direction and align perfectly along that vector, they are linked.
  4. A thick white line is drawn between the linked blobs, permanently fusing the dashed line into a solid, continuous line.

### 4. Boundary Extraction and Mathematical Fit
- **Problem:** The RL agent needs a mathematical abstraction, not a raw pixel mask.
- **Action:**
  1. **Contour Extraction:** Contours of the newly cleaned, solid line segments are extracted.
  2. **Candidate Filtering:** Contours that are too short or too horizontal are discarded as noise.
  3. **Polynomial Fitting:** A robust, weighted polynomial fit is applied to the surviving candidates. Points closer to the bottom of the image are given exponentially higher weights to prioritize immediate physical proximity. Virtual anchor points are injected to force the polynomial to point straight down, preventing the curve from swinging horizontally at the bottom.
  4. **Election:** The candidates are scored based on length, slope, and proximity to the center of the car. The best scoring line on the left and the best scoring line on the right are elected as the final lane boundaries.

### 5. Final State Extraction
- The mathematical functions generated in Step 4 are sampled at fixed intervals.
- These coordinates are normalized between 0.0 and 1.0 and passed into the Reinforcement Learning agent state vector.


## Analyzing Experiment Results

After running the benchmarking suite (e.g., using `driver_carla.py` with `default_carla_multiple_sync.yml`), the system saves detailed JSON metric files containing collision data, distances, lane invasions, and spawn points.

You can easily scan these results and view a clean table of successful episodes using the `parse_successful_spawns.py` script.

### Scanning the Entire Workspace
To recursively scan the entire project directory for all JSON metrics and print a success table, simply run:
```bash
python3 parse_successful_spawns.py
```

### Scanning a Specific Folder
If you want to evaluate only a specific batch of experiments, you can pass the folder path as an argument. The script will only look for JSON files inside that specific directory:
```bash
python3 parse_successful_spawns.py path/to/experiment_folder/
```

## Mapping Collisions and Lane Invasions

If you want to identify the exact spatial coordinates where infractions (collisions or lane invasions) occurred during your experiments, you can use the `analyze_infractions.py` script. 

This is particularly useful for identifying "problem areas" on the map where the agent consistently fails.

### How to run:
```bash
# Scan everything
python3 analyze_infractions.py

# Scan a specific folder
python3 analyze_infractions.py attempt_2/
```

The script will output a table with the Town, Folder name, type of infraction, and the **exact (X, Y) coordinates**. You can then use these coordinates to place the car nearby in future experiments to debug the behavior.

## Perception-Control Noise & Error Correlation Analysis

To analyze how the noise/error in image processing (perception) correlates with your steering and control actions (steering wheel spikes, lateral deviation, and stability), this workspace features a dedicated **offline correlation analysis**:

* **Location:** `utils/metrics_carla.py`
* **Metric:** It calculates the **Pearson Correlation Coefficient (`Pearson r`)** between the perception error array (represented as $1-\text{mIoU}$ processing noise) and your control error array (representing steering wheel actions and deviations):
  $$\text{Correlation Coefficient} = \text{np.corrcoef}(pe\_arr, ce\_arr)[0, 1]$$
* **Visual Scatter Plot:** Generates a dedicated scatter plot and a dashed linear trend-line, saving it directly under your experiment metrics folder as **`perception_control_correlation.png`** for easy visual tracking and analysis of how perception drops drive steering spikes!

## Paper Statistical Analysis (`utils/analyze_paper_stats.py`)

To compute the complete Markdown tables for the paper—including **Success Rate**, **Strict (Violation-Free) Success Rate**, **All-Episode vs. Completed-Only Mean ± SD** (Tables 4, 5, and 6), **Kruskal-Wallis H tests** with $\varepsilon^2$ effect sizes, **Holm-Bonferroni adjusted Mann-Whitney U post-hoc tests** (Section 4.1), and optional **100-frame latency percentiles** from TensorBoard logs—run:

```bash
python3 utils/analyze_paper_stats.py \
  --base-dir /home/ruben/Desktop/old/BM_Logs/comparisons
```

Optional flags:
- `--variability-subdir`: relative path to Table 4 executions (default: `2025_11_18_variability_study/final_tuned/executions`)
- `--ablation-subdir`: relative path to Table 5 executions (default: `2025_11_26_ablation_tuned`)
- `--perception-subdir`: relative path to Table 6 executions (default: `2026_gt_yolop_like_vs_yolop_with_yolop_vgoal`)
- `--tensorboard-dir /path/to/tensorboard_log_dir`: compute Median, P95, and P99 total perception-action latency (ms) from `"sensor"`, `"perception"`, and `"action"` scalar tags.

To generate an all-episode Markdown summary for any folder (including both `Successful runs` and `Strict success runs`):
```bash
python3 generate_metrics_summary.py --path /path/to/experiments --output metrics_summary.md
```
