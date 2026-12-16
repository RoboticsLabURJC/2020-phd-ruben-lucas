# Response to Reviewers 

**Manuscript Title:** Continuous Control for Vision-Based Lane Following: Benchmarking Deep Reinforcement Learning Algorithms

**Journal:** *Multimedia Tools and Applications* (MTAP)

**Submission Tracking:** MTAP-D-26-04375 

---

Dear Editor and Reviewers,

We sincerely thank the Associate Editor and all seven reviewers for their thorough and constructive feedback. Your comments helped us resolve several reporting inconsistencies and strengthen the methodological clarity of our study. Below is our point-by-point response detailing the changes made.

---

## Response to Reviewer #1

> **Comment 1.1:** Clearly distinguish the scientific novelty of the benchmarking framework from existing DRL comparisons for autonomous lane-following.


**Response:**

Thank you for this suggestion. We have revised Section 1 and Section 2.4 to clarify that our contribution goes beyond comparing standard DRL algorithms in isolation. Specifically, we introduce a modular benchmarking framework that isolates continuous control stability from visual perception degradation across three dimensions: (1) training scenario variety, (2) generalization to unseen road geometries, and (3) closed-loop control degradation when replacing ideal ground truth with an onboard YOLOP perception pipeline.

> **Comment 1.2:** Provide stronger justification and sensitivity analysis for the manually designed reward-function components and their weighting/scaling.

**Response:**

We have expanded Section 3.2.3 by adding a dedicated rationale subsection (*Physical Scaling and Reward Formulation Rationale*) explaining the scaling of each term:

* **Velocity objective ($\sigma = \SI{25}{km/h}$):** A minor speed error of $|\Delta v| = \SI{5}{km/h}$ retains $98.0\%$ of the Gaussian peak ($3.0 \cdot \exp(-25/1250) \approx 2.94$), an error of $1\sigma = \SI{25}{km/h}$ retains $60.7\%$ ($1.82$), and at $\pm 2\sigma$ ($|\Delta v| = \SI{50}{km/h}$) the Gaussian decays to $13.5\%$ ($0.41$). This is why the linear progression slope across $[0, \SI{120}{km/h}]$ and the $+1.0$ offset are included to preserve non-vanishing gradients from a standstill.


* **Curve over-speeding penalty ($P_{\text{over}}$) & centering clamp:** An asymmetric Huber-style cost ($0.04 \cdot \Delta v^2$ for $\Delta v \le \SI{10}{km/h}$ and $4.0 + 0.6 \cdot (\Delta v - 10)$ for $\Delta v > \SI{10}{km/h}$) discourages dangerous cornering speeds and anticipatory pre-acceleration before curve exits while allowing safe deceleration. In addition, $R_{\text{positive}}$ uses $\big(\max(0.0,\, 1.0 - |\text{center\_distance}|)\big)^2$ (with $|\text{center\_distance}|$ in meters) so the quadratic factor never inverts at large lateral offsets, while $R_t$ applies $-P_{\text{stagnation}}$ when $v < \SI{1}{m/s}$ and triggers a $-20$ `done` termination on lane departure or $|\text{center\_distance}| > \SI{1.0}{\meter}$.


* **Steering smoothness & failure penalty:** The steering rate regularizer is capped at $50\%$ of the forward step reward to dampen actuator jitter without blocking progress, while the $-20$ termination penalty corresponds to roughly 4 to 10 steps of ideal driving (compared to typical completed episode returns of $+500$ to $+1500$).



> **Comment 1.3:** Clarify the statistical analysis across the 48 training runs and 30 evaluation executions, and clarify how excluding unsuccessful/collided episodes affects the reported results.

**Response:**

We have clarified the exact sample sizes for each experimental phase in Section 3.4: $N = 24$ evaluation runs per DRL algorithm per town in the algorithm benchmark (12 converged checkpoints tested clockwise and anti-clockwise; e.g., $22/24$ route completion for TD3 in Town02), $N = 30$ runs per town for the Pure Pursuit-PID baseline, $N = 10$ runs per configuration per town in the ablation study, and $N = 30$ runs per policy per town ($90$ runs total) in the perception-control comparison. We also report both Route Completion and Strict Success rates alongside all-episode and completed-only (`[...]`) trajectory metrics so that failure frequencies and survivor bias are explicitly visible next to steady-state tracking accuracy.

> **Comment 1.4:** Compare the proposed framework with relevant classical controllers to establish its practical significance.

**Response:**

In Section 3.3.8, we added the formulation, tuned gains, and anti-windup configuration for a classical Pure Pursuit--PID baseline operating on the exact same $10\text{ Hz}$ control loop, target speed planner, and actuator limits, tuned exclusively on the training towns (Town01, Town03, Town04) before frozen evaluation ($N = 24$ runs per town) on the unseen circuits. The quantitative results are now reported alongside the DRL agents in Table 4 and discussed in Section 4.1 and Section 5: while the tuned Pure Pursuit--PID baseline achieves $100.0\%$ strict success across all three towns under ideal 3D ground truth with zero training cost, SAC achieves $37\%$--$50\%$ lower P99 lateral deviation on unseen curved circuits (Town02 and Town06) and $26.1\%$ higher average speed in Town06 while operating purely on 2D image-plane waypoints without requiring 3D reconstruction or explicit vehicle geometry.

> **Comment 1.5:** Add more references specific to traffic problems (e.g., Deepika & Santhosh, 2024).

**Response:**

We have cited Deepika & Santhosh (2024) in Section 2.2 when discussing predictive modeling and trajectory risk management at complex junctions.

> **Comment 1.6:** Clarify fair checkpoint selection across algorithms and reconcile the 31.28% CARLA Lane-Line IoU with downstream driving performance.

**Response:**

We addressed both points in the revised manuscript:

* **Fair checkpoint selection:** In Section 3.3.6, we clarified that every algorithm's candidate checkpoints were evaluated deterministically every $10,000$ environment steps on fixed validation tracks inside the training towns (Town01, Town03, Town04), selecting the highest average validation return without touching the unseen test circuits.
* **Lane-Line IoU vs. downstream control:** In Section 3.5, we explained that lane lines are only a few pixels wide, so sub-pixel shifts incur heavy intersection penalties in Lane-Line IoU ($31.28\%$) even when the line structure is preserved. Combined with morphological post-processing (`LinesPost` closing, Zhang-Suen skeletonization, spur pruning, polynomial fitting, `DrivablePost` ego-lane fallback, and 10-row 1D linear interpolation), $95\%$ of frames yield horizontal waypoint errors under $20\text{ px}$ ($\SI{0.13}{\meter}$ to $\SI{0.22}{\meter}$ at near-field $Z = 3\text{--}5\text{ m}$).

---

## Response to Reviewer #2

> **Comment 2.1:** Please add more details to the motivation, technical approach, results analysis, and comparative superiority over the state of the art.
 
 

**Response:**

We have expanded both the technical methodology and experimental discussion. In Section 3.2.2, we added the mathematical formulation of the lookahead target speed planner ($v_{\text{goal}}^{\text{raw}}$) based on cumulative path curvature ($\Theta_{\text{cum}}$) and moving-average filtering. In Sections 4.1 and 4.2, we deepened our comparative analysis explaining why SAC's entropy-regularized exploration avoids policy collapse and outperforms deterministic baselines (DDPG and TD3) on sharp unseen curves. Regarding the two additional references suggested, after careful review we found they address unrelated domains (Arabic news text classification and thermal human activity recognition) and omitted them to maintain topical focus.

---

## Response to Reviewer #3

> **Comment 3.1:** The abstract reports peaks of 90 km/h without lane departures, whereas Table 8 shows SAC reaches 75.96 km/h with ground truth and 39.60 km/h with vision, with lane invasions in Town06.

**Response:**

Thank you for catching this discrepancy. We have revised the Abstract, Section 4.3, and Conclusions to report the exact figures accurately: the ground-truth baseline reaches up to $\SI{90}{km/h}$ on full circuits ($\SI{75.96}{km/h}$ on the pruned perception-evaluation routes) with zero lane departures, while the vision-based controller (`yolop_sac`) achieves a $97.8\%$ ($88/90$) route completion and strict success rate ($100.0\%$ in Town02 and Town10HD, and $93.3\%$ [$28/30$] in Town06) at peak speeds of $\SI{39.60}{km/h}$, averaging $0.022$ collisions and $0.044 \pm 0.30$ lane invasions per episode globally. In Town06, `yolop_sac` averages $\SI{17.66 \pm 5.77}{km/h}$ across all episodes ($[\SI{18.83 \pm 3.78}{km/h}]$ completed) and $\SI{0.520 \pm 1.265}{\meter}$ lateral deviation across all episodes ($[\SI{0.193 \pm 0.083}{\meter}]$ completed). Across all 90 intersection-filtered evaluation runs, global speed drops by $11.5\%$ across all episodes ($\SI{21.83 \pm 5.32}{km/h}$ vs. $\SI{24.66 \pm 5.63}{km/h}$) and $9.6\%$ across completed episodes ($\SI{22.30 \pm 4.35}{km/h}$), while global mean lateral deviation increases from $\SI{12.43 \pm 3.92}{cm}$ (`gt_sac`) to $\SI{17.46 \pm 7.01}{cm}$ on completed runs and $\SI{28.41 \pm 74.32}{cm}$ across all 90 episodes. We also replaced broad "high-speed" claims with "speed-adaptive" where appropriate.

> **Comment 3.2:** Clarify the discrepancy between Table 5 (55.46 km/h) and Table 8 (20.40 km/h) for ground-truth SAC in Town06, clarify whether yolop_sac was trained on ground truth or YOLOP observations, and strengthen the statistical and control-smoothness analysis.

**Response:**

We resolved these points in the revised manuscript:

1. **Route differences between Tables 5 and 8:** As explained in Sections 3.4 and 4.3, Phase 1 (Table 5) evaluated full town circuits including long straight highway segments. In Phase 2 (Table 8), unmarked intersections were excluded because a single front-facing camera cannot infer lane markings across open crossroads. Removing these intersections leaves shorter, curvier road segments, which naturally lowers average speeds across both `gt_sac` and `yolop_sac` while ensuring a fair comparison on identical routes.


2. **Training observations for `yolop_sac`:** In Sections 1 and 3.2, we clarified that `yolop_sac` was trained online using live 2D waypoints predicted by our fine-tuned YOLOP model, while CARLA ground truth was used solely in the reward function ("Perfect Teacher" supervision) to provide noise-free learning feedback.


3. **Statistical rigor, completion metrics, and speed-matched smoothness:** In Section 4.1, we added Kruskal-Wallis tests ($\text{df}=3$) at both the episode level ($N = 24$ per town, $72$ pooled) and independent model level ($N_{\text{models}} = 12$ per algorithm pairing CW/CCW runs), alongside Holm-Bonferroni Mann-Whitney $U$ tests with 95\% bootstrap CIs and Fisher's exact tests. We standardized Route Completion vs. Strict Success and reported all-episode alongside completed-only (`[...]`) metrics across Tables 5, 7, and 8. Finally, Table 6 (`tab:smoothness_speed_matched`) and Section 4.1.1 quantify pooled actuation smoothness (SAC achieves the lowest RMS steer rate at $0.0259 \pm 0.0126$) and speed-matched lateral error across four velocity bins (in $[50\text{--}70]\text{ km/h}$, SAC logs $48,036$ steps at $0.069 \pm 0.063\text{ m}$ error).



---

## Response to Reviewer #4

> **Comment 4.1:** The manuscript is well-executed. The main limitation is that validation is restricted to simulation environments without dynamic traffic or real-world experiments.
 
 

**Response:**

Thank you for your positive feedback. We have explicitly stated these scope boundaries in Section 1 and Section 5, framing our simulation benchmark as a necessary controlled baseline prior to multi-agent traffic and physical vehicle deployment, and we have published our code, weights, and evaluation logs on GitHub to support reproducibility.

---

## Response to Reviewer #5

> **Comment 5.1:** Reconcile the numerical contradictions, address the validation-test overlap in checkpoint selection, explain the TuLane Global mIoU drop, and fix the YOLOPv2 naming inconsistency.
 
 

**Response:**

We have addressed all of these points:

* **Unbiased checkpoint selection:** In Section 3.3.6, we corrected the description to confirm that checkpoints were selected deterministically every $10,000$ steps on validation tracks strictly inside the training towns (Town01, Town03, Town04), keeping Town02, Town06, and Town10HD completely isolated for final testing.


* **TuLane segmentation trade-off:** In Section 3.5, we explained that fine-tuning improved real-world lane-line IoU on TuLane by $+8.20\%$ (from $30.72\%$ to $38.92\%$), whereas Global mIoU decreased from $34.72\%$ to $29.18\%$ because real-world highway shoulders and guardrails differ from CARLA's road geometry, yielding more conservative drivable-area masks without affecting centerline extraction.


* **Consistent terminology & clean figures:** We standardized the naming to YOLOP throughout Table 3 and the main text, aligned the convergence units in Table 2 to episodes, removed auto-generated plot titles from the histogram figure files (`combined_Town02_Opt_speeds.png` and `combined_Town02_Opt_position_deviations_with_sign.png`), and released our configurations, weights, and scripts publicly.



---

## Response to Reviewer #6

> **Comment 6.1:** Explain the pixel-to-meter waypoint error conversion, clarify the ablation conclusions, document the observation/control parameters, and address challenging visual conditions and scope limitations.

**Response:**

In Section 3.5 (Equations 7 and 8), we derived the pinhole camera projection showing that a $20$-pixel horizontal error ($W = 1280$, $\text{FOV}_h = 110^\circ$, $f_x \approx 448.13\text{ px}$) translates to $\SI{0.13}{\meter}$ to $\SI{0.22}{\meter}$ at near-field distances ($Z = 3\text{--}5\text{ m}$), which is under $7\%$ of lane width. In Section 4.2 and Conclusions, we revised the ablation interpretation to show that Initial Position Variety (Feature A) and Abrupt Curve Exposure (Feature D) have the largest impact on reliability while addressing distinct failure modes (lane drift and off-center recovery vs. sharp 90-degree curve survival), alongside the factor-interaction discussion in Section 4.2. Finally, Section 3.3 and Section 3.5 document the randomized lighting, shadow, cloudiness, and fog conditions used during training and YOLOP fine-tuning, and the new Section 4.4 (*Limitations and Scope*) explicitly defines the boundaries regarding obstacle-free simulation, unseen road archetypes, unmarked intersections, and severe night or heavy-rain occlusions.

---

## Response to Reviewer #7

> **Comment 7.1 (Major Comment 3):** Clarify how comparable training budgets, environment interactions, gradient updates, hyperparameter tuning, and computational resources were ensured across PPO, DDPG, TD3, and SAC.
 
 

**Response:**

In Sections 3.3.1 and 3.3.3–3.3.6, we documented the fairness controls across all 48 baseline training runs:

* **Shared architecture and wall-clock budget:** All algorithms used identical 5-layer MLPs ($128$ units per layer, ReLU), Adam learning rates ($3 \times 10^{-4}$), discount factor ($\gamma = 0.90$), state normalization, synchronous CARLA step ($\Delta t = \SI{0.1}{s}$), and a unified maximum training budget of $\SI{72}{hours}$ per run on identical workstation hardware.


* **Native update dynamics:** We preserved Stable-Baselines3's standard update mechanics for each paradigm: one gradient update per environment step (`train_freq=1`, `gradient_steps=1` after `learning_starts=100`) with a replay buffer capacity of $1 \times 10^6$ transitions and minibatch size of $256$ for all off-policy algorithms (DDPG, TD3, SAC), compared to rollout batch updates ($10$ epochs per rollout, minibatch size $1024$) for on-policy PPO.


* **Unbiased tuning and model selection:** Hyperparameters were tuned via identical preliminary sweeps exclusively on the training towns, and best checkpoints were chosen deterministically on internal training-town validation routes.



> **Comment 7.2 (Major Comments 5 & 7):** Translate the 20-pixel waypoint error into physical lateral displacement and clarify the real-time latency pipeline.

**Response:**

In Section 3.5, we added the pinhole geometric conversion showing near-field lateral errors of $\SI{0.13}{\meter}$ to $\SI{0.22}{\meter}$ ($Z = 3\text{--}5\text{ m}$) and far-field errors of $\SI{0.67}{\meter}$ to $\SI{0.89}{\meter}$ ($Z = 15\text{--}20\text{ m}$). We also optimized the evaluation pipeline and updated Table 4 with full latency percentiles measured across $N = 395$ frames, reducing total average cycle latency to $\SI{58.84}{ms}$ (median: $\SI{51.03}{ms}$, P95: $\SI{93.23}{ms}$, P99: $\SI{108.39}{ms}$), including ROS communication and state normalization overhead of $\SI{2.41}{ms}$, confirming real-time execution within our $\SI{100}{ms}$ control time step at the 95th percentile. Specifically, we implemented three profiling-driven optimizations:

- **Eliminated per-frame GPU cache flushes:** Removed unnecessary GPU memory clearing on every step to prevent synchronization stalls.
- **Disabled evaluation-mode debug overhead:** Skipped per-frame debug overlays, intermediate image copies, and non-essential ground-truth error queries during evaluation.
- **Localized lane-component extraction:** Restricted lane-segment searches to each component's local region rather than repeatedly scanning the full image, cutting coordinate extraction mean latency from $\SI{45.9}{ms}$ to $\SI{15.00}{ms}$.

> **Comment 7.3 (Minor Comment 15):** *Please clarify the observation dimensions, coordinate normalization, waypoint-buffer representation, reward components and units, and exploration strategies used by each algorithm.*

**Response:**  
We have updated Section 3.2.2 to explicitly specify the observation dimensions, normalization, and temporal stacking across phases:
- **Normalized Single-Frame Observation ($\mathbf{o}_t \in \mathbb{R}^{25}$):** Each frame concatenates $20$ normalized 2D pixel coordinates ($[u_0, \dots, u_9, v_0, \dots, v_9]$ divided by camera resolution), $3$ normalized kinematic variables ($\theta_{\text{steer}} \in [-1, 1]$, $v / v_{\text{base}}$, and $v_{\text{goal}} / v_{\text{base}}$), and $2$ previous control actions ($\mathbf{a}_{t-1}$).
- **Frame-Stacking Representation:** Phase 1 uses single-frame noise-free observations ($\mathbf{s}_t \in \mathbb{R}^{25}$), whereas Phase 2 (`gt_sac` vs. `yolop_sac`) stacks the last $3$ consecutive observation frames ($\mathbf{s}_t = [\mathbf{o}_{t-2}, \mathbf{o}_{t-1}, \mathbf{o}_t] \in \mathbb{R}^{75}$, initialized at $t=0$ via Stable-Baselines3's zero-padded history buffer $[\mathbf{0}, \mathbf{0}, \mathbf{o}_0]$) to dampen frame-to-frame visual perception jitter while maintaining an identical input structure across both conditions.
- **Reward Units & Exploration:** Reward component units and scaling (including $|\text{center\_distance}|$ in meters, the $\max(0.0, 1.0 - |\text{center\_distance}|)^2$ clamp, and $|\text{center\_distance}| > \SI{1.0}{\meter}$ termination) are detailed in Section 3.2.3, and algorithm-specific exploration strategies are documented in Sections 3.3.2–3.3.5.

> **Comment 7.4 (Major Comment 9):** *Please justify the reward-function coefficients and discuss how the selected reward formulation may influence the relative ranking of the algorithms. Moreover, claims concerning real-world deployment, safety, and robustness should be moderated.*

**Response:**  
In addition to the reward-scaling rationale in Section 3.2.3, we added a discussion in Section 4.1 explaining how the multiplicative lateral centering factor $(1 - |\text{center\_distance}|)^2$ and the asymmetric Huber curve penalty ($P_{\text{over}}$) penalize aggressive corner-cutting in deterministic policies (DDPG, TD3) while favoring the smoother, entropy-regularized speed adaptation of SAC. We also moderated our hardware claims in Section 3.1, clarifying that the ROS bridge emulates distributed software communication constraints prior to physical vehicle testing.

> **Comment 7.5 (Minor Comment 14):** *The Introduction and Related Work sections could be more focused. Please strengthen the identification of the research gap and clarify the contribution of this benchmark relative to existing continuous-control and autonomous lane-following studies.*

**Response:**  
We condensed the opening motivation in Section 1 to focus directly on modular continuous control under perception uncertainty, and added Table 1 (Section 2.4) comparing our study against recent DRL lane-following benchmarks across multi-seed rigor, scenario-diversity ablation, vision-versus-ground-truth isolation, and classical PID comparison.

> **Comment 7.6 (Major Comment 6):** *Clarify the number of independent runs, statistical reliability, and potential interactions between scenario-design factors in the ablation study.*

**Response:**  
We clarified the exact run counts and denominators ($N = 10$ per configuration per town) in Section 3.4 and directly inside Table 7 (Section 4.2). We also added a dedicated paragraph (*Factor Interactions and Ablation Scope*) in Section 4.2 discussing how our leave-one-out design captures primary main effects while acknowledging multi-factor interactions, such as the coupling between Initial Position Variety (A) and Abrupt Curve Exposure (D) when starting near sharp corners, which are left for future factorial exploration due to simulation cost.

> **Comment 7.7 (Minor Comment 13):** *Improve the explanation of the segmentation, latency, and evaluation tables, including exact counts and denominators alongside reported percentages.*

**Response:**  

We added exact success-to-total fractions `(successes/total)` next to all percentage rates in the algorithm benchmark (Table 5), scenario ablation (Table 7, including `20.0% (2/10)` for Setup 4 in Town02), and perception comparison (Table 8) tables, and clarified in the Table 3 footnote that Global mIoU averages all three segmentation classes (background, drivable area, and lane line). Additionally, we expanded Table 4 (Section 3.5) to report Mean, Median, P95, and P99 latencies across $N = 395$ evaluated frames.

---

We again thank the Editor and all Reviewers for their valuable time and insights.

Regards,
Rubén Lucas Zaragoza