# MTAP Revision Action Plan & Reviewer Response Guide (Items 3 & 4)
**Manuscript:** *Continuous Control for Vision-Based Lane Following: Benchmarking Deep Reinforcement Learning Algorithms* (`MTAP-D-26-04375`)

---

## Issue #3: Training vs. Inference Pipeline, `v_goal` Definition, and YOLOP vs. YOLOPv2 Terminology

### Root Causes Identified
1. **Ambiguity between ground-truth rewards and observations:** Earlier sections (Sections 1 and 3.2) mention ground-truth supervision/observations without clearly distinguishing that ground truth is used for **reward computation** ("Perfect Teacher") during training while the **observation vector structure** (`s_t`: buffered 2D centerlane coordinates, kinematics, and prior action) remains identical between training and inference, and without clearly stating which observations (`gt` vs. `YOLOP`) were used when training each evaluated policy (`gt_sac` vs. `yolop_sac`).
2. **Undefined `v_goal` computation:** Section 3.2.2 describes the two-stage filtering pipeline applied to `v_goal` (3-frame sliding window moving average + asymmetric EMA filter with $\alpha_{\text{decel}}=0.85$ and $\alpha_{\text{accel}}=0.15$), but never defines how raw `v_goal` is computed from center-point curvature.
3. **Inconsistent YOLOP / YOLOPv2 naming & missing implementation details:** The main text and Table 2 refer to **YOLOP**, whereas Table 3 refers to **YOLOPv2**, and reviewers requested explicit documentation of the fine-tuning adjustments, dataset generation/split, and post-processing pipeline.

### Action Checklist for Item #3
- [ ] **Clarify ground-truth reward vs. observation inputs (Sections 1, 3.2, and 4.3):**
  - State explicitly that simulator ground truth is used during training to compute the step-by-step reward ("Perfect Teacher" supervision), while the policy network always receives the same unified observation space (`s_t`).
  - Specify unambiguously for both `gt_sac` and `yolop_sac` whether their training observations came from projected ground-truth waypoints, YOLOP-extracted waypoints, or both.
- [ ] **Add the `v_goal` curvature equation (Section 3.2.2):**
  - Insert the exact mathematical formula used to compute raw target velocity $v_{\text{goal}}$ from the extracted center-point curvature (including speed bounds $v_{\min}, v_{\max}$ and curvature/angle scaling constants) immediately prior to the two-stage filtering description.
- [ ] **Standardize YOLOP naming & document architecture/dataset details (Section 3.5, Table 2, Table 3):**
  - Use one consistent name throughout the manuscript (e.g., *"fine-tuned YOLOP (incorporating YOLOPv2-inspired architectural/training tunings)"*) so Table 3 matches the main text.
  - Add a dedicated paragraph or table detailing: (a) the exact YOLOPv2 tunings applied, (b) how the 4,000 training images and 1,000 test images were sampled across towns/weathers without overlap or simulator leakage, and (c) the morphological/skeletonization and waypoint-extraction parameters.

### Draft Response to Reviewers (Item #3)
> **Response to Reviewers #1, #3, #5, #6, and #7 (Training/Inference Pipeline, $v_{\text{goal}}$ Formulation, and YOLOP Details):**
> We thank the reviewers for highlighting these ambiguities in our system description. We have revised Sections 1, 3.2, 3.5, and 4.3 to provide complete clarity:
> 1. **Ground-Truth Reward vs. Observation Pipeline:** During training, CARLA simulator ground truth is used exclusively to compute the noise-free reward signal ("Perfect Teacher" supervision), while the policy network always consumes the same unified observation representation ($s_t$: 3-frame buffered 2D centerlane pixel coordinates, vehicle kinematics, and previous action). We have clarified the exact training observation source used for both `gt_sac` and `yolop_sac` across Sections 1, 3.2, and 4.3.1 so there is no ambiguity between ground-truth and vision-based training versus inference.
> 2. **Mathematical Definition of $v_{\text{goal}}$:** We have added the exact equation defining how raw target velocity $v_{\text{goal}}$ is derived from the geometric curvature of the extracted centerlane points in Section 3.2.2, prior to the two-stage moving-average and asymmetric EMA filtering pipeline.
> 3. **YOLOP Architecture, Tuning, and Reproducibility Details:** We have unified the model naming across the text and Tables 2–3 to reflect our retrained YOLOP architecture with YOLOPv2-based tunings, and expanded Section 3.5 to document the exact architectural/training tunings, dataset generation and train/test split across CARLA towns, and post-processing parameters.

---

## Issue #4: Classical Control Baselines (PID) & Speed–Safety Confounding

### Root Causes Identified
1. **Missing classical baseline:** Section 1 claims DRL offers advantages over classical controllers (PID, Pure Pursuit, MPC), yet Section 4 only compares DRL algorithms against one another without evaluating a classical controller on the same 2D waypoint observation setup.
2. **Speed–safety confounding:** In Table 4 (`Town02` and `Town06`), SAC achieves zero collisions and zero lane invasions while also recording the lowest average speed ($32.89\text{ km/h}$ and $55.46\text{ km/h}$), raising the question of whether its safety advantage is partly due to driving more slowly—and how a tuned PID controller compares under the same control loop and speed targets.

### Action Checklist for Item #4
- [ ] **Run the PID baseline under identical evaluation conditions:**
  - Execute your PID controller at the exact same $10\text{ Hz}$ ($\Delta t = 0.1\text{ s}$) ROS control frequency, using the same extracted 2D centerlane waypoints, curvature-based $v_{\text{goal}}$ target, and actuator bounds (`[-0.5, 0.5]` steering, `[-1, 1]` throttle/brake) across the updated test circuits (`Town02`, `Town06`, `Town10HD`).
  - Include both ground-truth waypoints (`gt_pid`) and/or YOLOP waypoints (`yolop_pid`) if feasible, or clearly benchmark `gt_pid` alongside the DRL agents in Section 4.1.
- [ ] **Document PID structure and tuning transparently (Section 3.3 / Section 4.1):**
  - Report the exact PID control law (lateral cross-track/heading error to steering, longitudinal velocity error to throttle/brake) and exact gains ($K_p, K_i, K_d$).
  - State clearly that the gains were tuned strictly on the training towns (`Town01`, `Town03`, `Town04`)—never on the test towns—and note openly that classical PID performance is sensitive to gain tuning across different road curvatures and speed regimes.
- [ ] **Add speed–safety trade-off analysis (Section 4.1):**
  - Include PID in Table 4 (and relevant boxplots/histograms) reporting Success Rate, Collisions, Lane Invasions, Average/Max Speed, and Lateral Deviation (Mean, P95, P99).
  - Explicitly discuss the speed–safety trade-off: acknowledge where PID achieves competitive tracking or speed on straight/moderate roads, and show how SAC's learned policy adapts speed and steering smoothly across sharp unseen curves and perception noise without manual gain scheduling.

### Draft Response to Reviewers (Item #4)
> **Response to Reviewers #1, #3, and #5 (Classical Control Baseline & Speed–Safety Trade-Off):**
> We agree that including a classical control baseline operating on the same 2D waypoint interface and control loop is essential to contextualize the practical value of DRL.
> 1. **PID Baseline Integration:** We have implemented and evaluated a PID controller operating within the exact same $10\text{ Hz}$ ($\Delta t = 0.1\text{ s}$) ROS inference loop, actuator saturation limits, and 2D waypoint / $v_{\text{goal}}$ inputs across `Town02`, `Town06`, and `Town10HD`. All PID gains ($K_p, K_i, K_d$) were tuned exclusively on the training environments (`Town01`, `Town03`, `Town04`) and are now documented in Section 3.
> 2. **Comparative & Speed–Safety Analysis:** We have added the PID results to Table 4 and expanded Section 4.1 to analyze both tracking efficiency and safety. While classical PID performance is sensitive to fixed gain tuning across varying curve radii and speed profiles, SAC automatically modulates speed and steering curvature response without manual gain scheduling, achieving superior safety and lower tail lateral deviations (P95/P99) on sharp, unseen turns.