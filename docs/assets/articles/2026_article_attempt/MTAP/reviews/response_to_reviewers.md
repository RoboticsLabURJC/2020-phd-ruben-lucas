# Response to Reviewers

**Manuscript Title:** Continuous Control for Vision-Based Lane Following: Benchmarking Deep Reinforcement Learning Algorithms

**Journal:** *Multimedia Tools and Applications* (MTAP)

**Submission Tracking:** MTAP-D-26-04375

---

Dear Editor and Reviewers,

We sincerely thank the Associate Editor and all seven reviewers for your detailed and constructive feedback. Your comments helped us fix several reporting inconsistencies and make our methodology clearer. Please note that, because we added new tables and subsections during the revision (Table 1, Table 6, Table 7, Section 3.3.8, Section 4.1.1, and Section 4.4), some section and table numbers have shifted relative to the original submission; wherever helpful, we note both the new number/title and the previous number. Below is our point-by-point response detailing the changes made across the manuscript.

---

## Response to Reviewer #1

> **Comment 1.1:** Clearly distinguish the scientific novelty of the benchmarking framework from existing DRL comparisons for autonomous lane-following.

**Response:**

Thank you for this suggestion. We have revised Section 1 (*Introduction*) and Section 2.4 (*Continuous Lane-Following Control Benchmarks*), adding a comparison table (Table 1, *Comparison of Recent DRL Continuous Control Benchmarks*) to clarify that our contribution goes beyond comparing standard DRL algorithms on their own. Specifically, we introduce a modular benchmarking framework that isolates continuous control stability from visual perception degradation across three dimensions: (1) training scenario variety, (2) generalization to unseen test circuits, and (3) closed-loop control degradation when replacing ideal ground truth with an onboard YOLOP perception pipeline, benchmarked alongside a tuned classical Pure Pursuit-PID baseline.

---

> **Comment 1.2:** Provide stronger justification and sensitivity analysis for the manually designed reward-function components and their weighting/scaling.

**Response:**

We have expanded Section 3.2.3 (*Reward Function*) by adding a dedicated rationale paragraph (*Physical Scaling and Reward Formulation Rationale*) explaining the scaling of each term in Equation 3:
- **Asymmetric velocity objective ($\sigma_{\text{eff}} \in \{\SI{8}{km/h}, \SI{25}{km/h}\}$):** The Gaussian peak penalizes overspeeding more sharply than cautious underspeeding ($\sigma_{\text{eff}} = \SI{8}{km/h}$ for $v > v_{\text{goal}}$ vs. $\SI{25}{km/h}$ for $v \le v_{\text{goal}}$): driving below the target by $|\Delta v| = \SI{10}{km/h}$ retains $92.3\%$ of the peak ($3.0 \cdot \exp(-100/1250) \approx 2.77$), whereas overspeeding by $+\SI{10}{km/h}$ drops it to $45.8\%$ ($3.0 \cdot \exp(-100/128) \approx 1.37$) before $P_{\text{over}}$ is applied. At larger speed errors (e.g., $-\SI{50}{km/h}$, where the Gaussian decays to $13.5\%$, $\approx 0.41$), the bounded linear progression slope across $[0, \SI{120}{km/h}]$ and the $+1.0$ baseline offset (giving a $+5.0$ ideal per-step maximum for $R_{\text{positive}}$) preserve non-vanishing gradients from a standstill. We also corrected the original draft's typographical speed-tolerance value ($\SI{12}{km/h}$) to match the exact asymmetric tolerances used in the codebase.
- **Overspeed penalty ($P_{\text{over}}$) & lane-centering bounds:** Inside curves ($v_{\text{goal}} < \SI{40}{km/h}$), a piecewise Huber cost ($0.04 \cdot \Delta v^2$ for $\Delta v \le \SI{10}{km/h}$ and $4.0 + 0.6 \cdot (\Delta v - 10)$ for $\Delta v > \SI{10}{km/h}$) discourages dangerous cornering speeds and anticipatory pre-acceleration before curve exits while allowing safe deceleration; on straights ($v_{\text{goal}} \ge \SI{40}{km/h}$), a gentler variant applies after a $\SI{2}{km/h}$ deadband ($0.015\,\Delta v_{\text{str}}^2$ up to $\SI{10}{km/h}$ and $1.5 + 0.3\,(\Delta v_{\text{str}} - 10)$ above). Meanwhile, $R_{\text{positive}}$ uses $\big(1.0 - |\text{center\_distance}|\big)^2$ (with $|\text{center\_distance}|$ in meters), while $R_t$ applies $-P_{\text{stagnation}}$ when $v < \SI{1}{m/s}$ and triggers a $-20$ `done` termination on lane departure or $|\text{center\_distance}| > \SI{1.0}{\meter}$ (keeping $|\text{center\_distance}| \le \SI{1.0}{\meter}$ on all non-terminal steps).
- **Steering smoothness & failure penalty:** The steering rate regularizer ($\text{clip}(3 \cdot |\Delta\text{steer}|,\, 0.0,\, 0.5)$) is capped at $50\%$ of $R_{\text{positive}}$, dampening high-frequency actuator chatter while preserving positive step reward during rapid $90^\circ$ cornering maneuvers; meanwhile, the $-20$ termination penalty corresponds to roughly 4 to 10 steps of ideal driving (compared to typical completed episode returns of roughly $+1{,}200$ to $+2{,}800$).

---

> **Comment 1.3:** Clarify the statistical analysis across the 48 training runs and 30 evaluation executions, including confidence intervals or significance testing where appropriate.

**Response:**

We clarified the exact sample sizes for each experimental phase in Section 3.4 (*Evaluation Setup*): $N = 24$ evaluation runs per controller per town in Phase 1 (12 converged checkpoints tested clockwise and anti-clockwise for each of the four DRL algorithms, plus $N = 24$ runs per town for the classical Pure Pursuit-PID baseline; e.g., $22/24$ route completion for TD3 in Town02), $N = 10$ runs per configuration per town in the Phase 1 ablation study, and $N = 30$ runs per controller per town ($90$ runs total per controller) in the Phase 2 perception-control comparison. In Section 4.1 (*Algorithms Benchmark*), we added non-parametric Kruskal-Wallis tests ($\text{df}=3$) at both the episode and independent model ($N_{\text{models}} = 12$) levels, Holm-Bonferroni Mann-Whitney $U$ tests with 95\% bootstrap confidence intervals, and Fisher's exact tests. Across Table 5 (*Standardized Benchmark Results of DRL Algorithms and Pure Pursuit-PID across Inference Towns*, formerly Table 4), Table 8 (*Ablation Study Quantitative Results across Inference Towns*, formerly Table 5), and Table 9 (*Performance Comparison: Ideal Perception vs. Estimated Perception*, formerly Table 6), we report both **Route Completion** and **Strict Success** rates alongside all-episode $\text{Mean} \pm \text{SD}$ trajectory metrics with explicit episode counts ($N = 24$, $N = 10$, and $N = 30$ per town, respectively), and we added a dedicated Table 6 (*Impact of Survivor Bias in Phase 1*) comparing all-episode against completed-only lateral deviations so that failure frequencies and survivor bias are explicitly visible.

---

> **Comment 1.4:** Explain more rigorously how the "best agent" checkpoint selection may affect the fairness of comparisons among PPO, DDPG, TD3, and SAC.

**Response:**

In Section 3.3.6 (*Variability and Agent Selection*), we clarified that in all Phase 1 runs (Tables 5 and 8), every algorithm's candidate checkpoints were evaluated deterministically every $10{,}000$ environment steps on the exact same fixed validation tracks strictly inside the training towns (Town01, Town03, and Town04), saving the checkpoint with the highest average validation return without touching the unseen test circuits (Town02, Town06, and Town10HD). The 6-location Town02/Town06/Town10HD validation setup mentioned in the original draft applied only to Phase 2 (Section 4.3), which we corrected to validate strictly on training-town tracks and re-ran.

---

> **Comment 1.5:** Strengthen the training-variety ablation by reporting quantitative effects and statistical variability for each individual variety component.

**Response:**

Table 8 (*Ablation Study Quantitative Results across Inference Towns*, formerly Table 5) in Section 4.2 (*Variety Contribution*) now reports $\text{Mean} \pm \text{SD}$ (statistical variability), explicit episode counts ($N = 10$ per town), Route Completion, Strict Success, and all-episode trajectory metrics (including terminated runs) for every ablated setup (e.g., removing Feature A causes $24.9$ lane invasions/ep. in Town06, while removing Feature D drops route completion to $20.0\%$ in both Town02 and Town06). Section 4.2 also adds a dedicated paragraph (*Factor Interactions and Ablation Scope*) discussing the leave-one-out design and factor coupling between Initial Position Variety (A) and Abrupt Curve Exposure (D).

---

> **Comment 1.6:** Provide sufficient details of the YOLOP fine-tuning dataset generation, train/test separation, and preprocessing to ensure reproducibility and avoid potential simulator-data leakage.

**Response:**

We expanded Section 3.5 (*DeepLearning-based lane perception*) to document the complete dataset generation, split, preprocessing, and fine-tuning protocol:

- **Synthetic dataset generation:** All synthetic frames were captured in CARLA in synchronous mode ($\Delta t = \SI{0.1}{s}$) at $1280 \times 720$ resolution ($\text{FOV}_h = 110^\circ$, camera pose $x = \SI{0.3}{m}, y = \SI{0.0}{m}, z = \SI{2.5}{m}, \text{pitch} = -1.0^\circ$) under randomized dry-asphalt lighting (uniform sun azimuth $[0^\circ, 360^\circ]$, sun elevation $\{8^\circ, 15^\circ, 25^\circ, 35^\circ, 50^\circ, 75^\circ\}$, cloudiness $[0, 100]\%$, and fog density $\{0, 5, 15\}$).
- **Strict train/test separation:** The 4,000 fine-tuning frames collected from the training towns (Town01, Town03, and Town04) were split 80\%/20\% into training and validation subsets using a fixed random seed alongside real-world TuLane samples, whereas the 1,000 synthetic test images were captured exclusively from the unseen test circuits (Town02, Town06, and Town10HD), ensuring zero town or frame overlap.
- **Preprocessing and two-phase fine-tuning:** Images are aspect-ratio resized and letterbox-padded (gray border 114) to $640 \times 384$ with ImageNet normalization, augmented via random perspective ($\pm 10^\circ$ rotation, $0.1$ translation, $0.25$ scale), HSV jitter, and horizontal flip ($p = 0.5$). Fine-tuning uses Adam ($\text{lr}_0 = 5 \times 10^{-5}$, cosine decay, 3 warmup epochs, batch size 2) in two sequential phases (Encoder and Drivable-Area head first, then Lane-Line head alone so drivable-area gradients do not dominate thin lane markings), keeping the Detection head and Batch Normalization statistics frozen to preserve pretrained features and avoid unstable normalization updates at small batch sizes.

---

> **Comment 1.7:** Reconcile the relatively low lane-line IoU of 31.28% with the strong claims regarding highly accurate perception and robust lane-following performance.

**Response:**

We clarified this reconciliation in Section 3.5 (*DeepLearning-based lane perception*, Table 3, formerly Table 2) and moderated our perception wording in the Abstract and text:

* **Thin-structure IoU sensitivity:** Because lane markings are only a few pixels wide in $1280 \times 720$ frames, even imperceptible sub-pixel boundary shifts incur severe intersection penalties in pixel-level Lane-Line IoU ($31.28\%$) despite structurally intact line geometry.
* **Post-processing & physical waypoint accuracy:** Our morphological post-processing pipeline (`LinesPost` closing, Zhang-Suen skeletonization, spur pruning, dashed-line joining, polynomial boundary fitting, `DrivablePost` ego-lane connected-component fallback, and 10-row 1D linear interpolation) extracts smooth centerlines from these masks. As quantified via pinhole camera geometry (Equations 4 and 5 in Section 3.5), $95\%$ of evaluated frames achieve horizontal waypoint errors $\Delta u \le 20\text{ px}$, which translates to just $\SI{0.13}{\meter}$-$\SI{0.22}{\meter}$ of physical lateral error in the near field ($Z = 3-5\text{ m}$), which is under $7\%$ of a standard $\SI{3.5}{\meter}$ CARLA lane width.

---

> **Comment 1.8:** Report complete failure cases and clarify how excluding unmarked intersections and unsuccessful/collided episodes from trajectory metrics affects the reported results.

**Response:**

We addressed both survivorship bias and intersection exclusion directly:

* **Complete failure cases & eliminating survivorship bias:** In Section 3.4 (*Evaluation Setup*), we standardized two complementary completion metrics (**Route Completion** and **Strict Success**) with explicit sample sizes ($N = 24$, $N = 10$, and $N = 30$ per town) across Table 5 (formerly Table 4), Table 8 (formerly Table 5), and Table 9 (formerly Table 6). In addition, trajectory metrics (mean lateral deviation, P95/P99 deviation, and longitudinal speed) are now computed across all episodes (including failed/collided trajectories up to termination), and a dedicated Table 6 (*Impact of Survivor Bias in Phase 1*) compares all-episode against completed-only deviations for every incomplete Phase 1 configuration. As discussed in Section 4.1 (*Algorithms Benchmark*), this shows the instability that completed-only averages can hide (e.g., in Town02, DDPG's mean deviation rises from $\SI{0.097}{\meter}$ on completed runs to $\SI{0.718}{\meter}$ across all runs, and TD3's from $\SI{0.101}{\meter}$ to $\SI{0.573}{\meter}$).
* **Impact of excluding unmarked intersections (Phase 2):** As explained in Section 3.4 (*Evaluation Setup*) and Section 4.3 (*Impact of DL-based Lane Perception vs. Ground-Truth Perception*), excluding unmarked intersections in Phase 2 removes unstructured crossroads where a single front-facing camera has no road markings to infer a centerline, leaving shorter segments with fewer long straights than the full Phase 1 loops. In addition, both Phase 2 pipelines apply the same horizon ROI crop ($\approx 0.45H$) to preserve identical visual lookahead reach (Section 3.2.2). Together, these two factors explain why `gt_sac` achieves lower average speeds on the filtered segments (e.g., $\SI{27.10}{km/h}$ in Town06 vs. $\SI{55.46}{km/h}$ on the full Phase 1 loop) and peaks at $\SI{83.87}{km/h}$. Evaluating all four Phase 2 controllers (`gt_sac`, `yolop_sac`, `gt_pid`, and `yolop_pid`) on the exact same pruned segments ensures a fair, direct comparison of perception noise, with all Phase 2 failure cases (including the two Town06 `yolop_sac` lane-invasion episodes and all `yolop_pid` failures) reported explicitly in Table 9 across all $N = 30$ episodes per town.

---

> **Comment 1.9:** Avoid broad real-world deployment or sim-to-real claims because the validation remains entirely within CARLA simulation.

**Response:**

We moderated our wording throughout the Abstract, Section 1 (*Introduction*), Section 3.1 (*Frameworks*, where we clarified that the ROS bridge emulates distributed software communication constraints prior to physical vehicle testing), and Section 5 (*Conclusions*), and added Section 4.4 (*Limitations and Scope*) explicitly stating that all closed-loop tests are conducted in obstacle-free CARLA simulation without physical vehicle deployment.

---

> **Comment 1.10:** Compare the proposed framework with relevant classical controllers and recent vision-based/DRL lane-following approaches to establish its practical significance.

**Response:**

We addressed both comparisons in the revised manuscript:

* **Recent DRL lane-following approaches:** In Section 2.4 (*Continuous Lane-Following Control Benchmarks*), we added Table 1 (*Comparison of Recent DRL Continuous Control Benchmarks*) comparing our framework with recent DRL lane-following and urban driving studies in terms of multi-seed evaluation, input representation, scenario ablation, traffic scope, and middleware constraints.
* **Classical Pure Pursuit-PID controller:** In Section 3.3.8 (*Classical Control Baseline: Pure Pursuit-PID Controller*), we implemented a tuned Pure Pursuit-PID controller with integral anti-windup running on the exact same $10\text{ Hz}$ control loop, target speed planner ($v_{\text{goal}}$), actuator limits, and 10 normalized 2D image-plane waypoints (back-projected via flat-ground homography) as the DRL agents in **both** Phase 1 and Phase 2 (100\% input parity across all controllers and phases), tuned exclusively on the training towns before frozen evaluation on the unseen circuits ($N = 24$ runs/town in Phase 1; $N = 30$ runs/town in Phase 2). In Phase 1 (Section 4.1, Table 5, formerly Table 4), while Pure Pursuit-PID achieves $100.0\%$ strict success under noise-free ground-truth 2D waypoints with zero training cost, SAC achieves $36.5\%$-$49.3\%$ lower P99 lateral deviation on unseen curved circuits (Town02 and Town06) and $26.1\%$ higher average speed in Town06 while operating directly on 2D image-plane waypoints.
* **Phase 2 (`gt_pid` vs. `yolop_pid`) comparison:** In Phase 2 (Section 4.3, Table 9, formerly Table 6), `gt_pid` achieves $100.0\%$ strict success ($90/90$) under noise-free ground-truth 2D waypoints, but under the exact same live YOLOP waypoints (`yolop_pid`) its global route completion drops to $55.6\%$ ($50/90$) and strict success to $45.6\%$ ($41/90$), including $0.0\%$ strict success in Town02 ($0/30$; $1.50$ collisions/ep.) and $46.7\%$ in Town06 ($14/30$). By contrast, `yolop_sac` achieves $100.0\%$ route completion ($90/90$, zero collisions) and $97.8\%$ strict success ($88/90$) across the same routes.

---

> **Comment 1.11:** Add more references like - https://doi.org/10.1007/s13177-024-00428-x and specific to traffic problem.

**Response:**

Thank you for this recommendation. In Section 2.2 (Task-Specific Control and Environmental Adaptability), we added the suggested reference (Deepika & Pandove, 2024, doi:10.1007/s13177-024-00428-x) evaluating predictive modeling and interpretation methods for accurately estimating vehicle waiting times at intersections in SUMO, alongside Spatharis & Blekas (2024) on multi-agent reinforcement learning for traffic coordination (complementing our existing coverage of lane-changing and safe car-following benchmarks).

---

## Response to Reviewer #2

> **Comment 2.1:** Please, add more details to the motivation and technical approach.

**Response:**

We expanded both the motivation and technical methodology:

* **Motivation:** In Section 1 (*Introduction*) and Section 2.4 (*Continuous Lane-Following Control Benchmarks*, Table 1), we made the research gap clearer, focusing on how to isolate control algorithm stability, training-scenario diversity, and vision-induced perception noise on a unified 2D waypoint interface.
* **Technical approach:** In Section 3.2.2 (*Observation Space and Feature Extraction*, Equations 1-2), we added the complete mathematical formulation of the lookahead target speed planner ($v_{\text{goal}}^{\text{raw}}$) based on two-zone yaw-invariant polyline curvature ($v_{\text{far}}$, $v_{\text{near}}$), lateral offset, and asymmetric EMA smoothing, plus exact observation dimensions and 3-frame stacking. In Section 3.2.3 (*Reward Function*), we added the *Physical Scaling and Reward Formulation Rationale*, and in Section 3.5 (*DeepLearning-based lane perception*), we documented the full YOLOP dataset split, preprocessing, two-phase fine-tuning, morphological post-processing, and pinhole pixel-to-meter error conversion (Equations 4-5).

---

> **Comment 2.2:** Please, add more details to the results analysis.

**Response:**

We expanded the results analysis across Section 4 (*Results and Discussion*):

* **Statistical & behavioral analysis (Section 4.1, *Algorithms Benchmark*):** We added episode-level and model-level Kruskal-Wallis tests, Holm-Bonferroni Mann-Whitney $U$ post-hoc tests with 95\% bootstrap CIs, Fisher's exact tests, and explicit analysis of survivor bias comparing all-episode versus completed-only metrics in Table 6 (*Impact of Survivor Bias in Phase 1*) alongside Table 5 (formerly Table 4). We also added Section 4.1.1 (*Control Smoothness and Speed-Matched Precision*) and Table 7 quantifying actuation smoothness (RMS steer/throttle/brake rates) and speed-matched lateral precision across four velocity bins.
* **Ablation analysis (Section 4.2, *Variety Contribution*):** Table 8 (formerly Table 5) now reports full all-episode $\text{Mean} \pm \text{SD}$ ($N = 10$ per town), Route Completion, and Strict Success across all configurations, accompanied by a new *Factor Interactions and Ablation Scope* paragraph.
* **Perception-control analysis (Section 4.3, *Impact of DL-based Lane Perception vs. Ground-Truth Perception*):** Table 9 (formerly Table 6) now reports full all-episode $\text{Mean} \pm \text{SD}$ ($N = 30$ per town), Route Completion, and Strict Success across all four Phase 2 controllers (`gt_sac`, `yolop_sac`, `gt_pid`, and `yolop_pid`). The accompanying discussion quantifies the exact perception-induced peak-speed moderation ($\SI{83.87}{km/h}$ to $\SI{45.29}{km/h}$, with global average speed shifting from $\SI{30.28}{km/h}$ to $\SI{29.39}{km/h}$ and mean lateral deviation of $\SI{17.30}{cm}$ vs. $\SI{23.23}{cm}$ for the faster-peaking `gt_sac`), while contrasting `yolop_sac`'s $100.0\%$ route completion ($90/90$, zero collisions) and $97.8\%$ strict success ($88/90$) against `yolop_pid`'s drop to $55.6\%$ route completion ($50/90$) and $45.6\%$ strict success ($41/90$).

---

> **Comment 2.3:** Please, add more details to the comparative results analysis. Please, while doing the comparative results analysis, focus to show why the proposed methods are superior when being compared to the SOTA.

**Response:**

We expanded our comparison with both prior DRL benchmarks and a classical controller:

* **Comparison with recent DRL benchmarks:** Table 1 (Section 2.4) compares our framework with recent DRL lane-following studies, highlighting our 4-seed/48-run setup, 5-factor scenario ablation, unified 2D waypoint comparison of ground-truth vs. YOLOP perception, and ROS Noetic $10\text{ Hz}$ middleware evaluation.
* **Why SAC outperforms competing DRL algorithms:** In Section 4.1 and Section 4.1.1 (Tables 5 and 7), we explain how SAC's maximum-entropy regularization prevents premature policy collapse into aggressive corner-cutting (unlike deterministic DDPG and TD3) and avoids PPO's curve-overshoot outliers, achieving $100.0\%$ strict success across all unseen circuits and $36\%$-$74\%$ lower RMS steering rate.
* **Comparison with tuned classical Pure Pursuit-PID:** Added in Section 3.3.8, Table 5, and Table 9, operating on the exact same 10 normalized 2D image-plane waypoints via flat-ground homography in both Phase 1 and Phase 2. Under noise-free Phase 1 ground-truth waypoints, SAC achieves $36.5\%$-$49.3\%$ lower P99 lateral deviation on curved circuits (Town02, Town06) and $26.1\%$ higher average speed in Town06 while operating directly on 2D image-plane waypoints. Under live Phase 2 YOLOP perception (Table 9), `gt_pid` achieves $100.0\%$ strict success ($90/90$), whereas `yolop_pid` drops to $55.6\%$ route completion ($50/90$) and $45.6\%$ strict success ($41/90$; $0/30$ strict success in Town02), while `yolop_sac` maintains $100.0\%$ route completion ($90/90$) and $97.8\%$ strict success ($88/90$).

---

> **Comment 2.4:** Please, add the key results to the abstract and the conclusion.

**Response:**

We updated both the Abstract and Section 5 (*Conclusions*) to report the headline quantitative outcomes concisely for RQ1 (Phase 1 DRL and Pure Pursuit-PID benchmark: $100\%$ route completion and strict success for SAC, up to $26\%$ higher speeds and $36\%$-$49\%$ tighter P99 lateral bounds than Pure Pursuit-PID on curved circuits), RQ2 (Phase 1 training-variety ablation highlighting Features A and D), and RQ3 (Phase 2 perception-control comparison: $100\%$ route completion and $97.8\%$ strict success for `yolop_sac` with conservative peak-speed moderation, versus `yolop_pid` dropping sharply to $55.6\%$ route completion and $45.6\%$ strict success), while the exact granular speeds ($\SI{83.87}{km/h}$ to $\SI{45.29}{km/h}$ peak; $\SI{30.28}{km/h}$ to $\SI{29.39}{km/h}$ global average) and per-town metrics are detailed in Section 4.3 and Table 9.

---

> **Comment 2.5:** The authors may also check the following papers for images analysis and classification:
>
> Camera Coach: Activity Recognition and Assessment Using Thermal and RGB Videos, International Joint Conference on Neural Networks 2023 (IJCNN 2023), Gold Coast, Australia, 18-23 June 2023, pp. 1-8. https://ieeexplore.ieee.org/document/10191379
>
> Amina: an Arabic multi-purpose integral news articles dataset, Springer Neural Computing and Applications, doi:10.1007/s00521-024-10277-0

**Response:**

Thank you for pointing us to these references. We have cited both studies in Section 1 (*Introduction*) to note how standardized benchmarks, multimodal video analysis, and diverse datasets help verify generalization in other deep learning domains.

---

## Response to Reviewer #3

> **Comment 3.1:** The abstract reports peaks of 90 km/h without lane departures, but SAC reaches 75.96 km/h with ground truth and 39.60 km/h with vision in Table 6. The vision agent also records lane invasions and failures in Town06, so "high-speed" and "without lane departures" are not justified.

**Response:**

Thank you for catching this discrepancy. We revised the Abstract, Section 4.3 (*Impact of DL-based Lane Perception vs. Ground-Truth Perception*), and Section 5 (*Conclusions*) to remove broad "high-speed" and "without lane departures" claims, replacing them with "speed-adaptive" wording and exact per-phase metrics. Specifically, we now clearly distinguish the Phase 1 full-circuit ground-truth benchmark (where $v_{\text{goal}}$ reaches up to $\SI{90}{km/h}$ and SAC achieves $100.0\%$ strict zero-invasion success across all unseen circuits) from the Phase 2 intersection-filtered evaluation in Table 9 (formerly Table 6), where both pipelines apply the same horizon ROI crop ($\approx 0.45H$) to preserve identical visual lookahead reach (Section 3.2.2) and traverse shorter pruned segments: `gt_sac` reaches a peak speed of $\SI{83.87}{km/h}$ ($\SI{30.28}{km/h}$ global average), while `yolop_sac` reaches $\SI{45.29}{km/h}$ ($\SI{29.39}{km/h}$ global average) with $100.0\%$ ($90/90$) route completion (zero collisions) and $97.8\%$ ($88/90$) strict success (explicitly noting the two Town06 lane-invasion episodes, $28/30$, $93.3\%$).

---

> **Comment 3.2:** Ground-truth SAC results differ substantially between Tables 4 and 6 (for example, 55.46 vs. 20.40 km/h in Town06). Figures 14 and 15 appear to match Table 4 for ground truth and differ from Table 6 for vision. These discrepancies undermine the reported 9.5% speed reduction and the main perception conclusion.

**Response:**

Thank you for highlighting this. Two factors contributed to the difference between Phase 1 (Table 5, formerly Table 4) and Phase 2 (Table 9, formerly Table 6):

1. **Route differences (pruned unmarked intersections):** As explained in Section 3.4 (*Evaluation Setup*) and Section 4.3 (*Impact of DL-based Lane Perception vs. Ground-Truth Perception*), Phase 1 evaluated full town circuits including long straight highway segments, whereas Phase 2 excluded unmarked intersections where a single front-facing camera cannot infer lane markings across open crossroads. Leaving shorter segments with fewer long straights directly lowers average speeds and changes the town speed ordering (e.g., `gt_sac` in Town06 shifts from $\SI{55.46}{km/h}$ on the full circuit to $\SI{27.10}{km/h}$ on the filtered segments).
2. **Matched horizon ROI lookahead in Phase 2:** As noted in our response to Comment 3.1 and Section 3.2.2, Phase 2 applies the same horizon ROI crop ($\approx 0.45H$) to both ground-truth and YOLOP pipelines so both policies operate with identical forward visual reach, further distinguishing Phase 2 `gt_sac` speeds from the uncropped Phase 1 ground-truth benchmark.

We reconciled all text, Table 9, and Section 5 (*Conclusions*) so that the reported Phase 2 peak-speed moderation ($\SI{83.87}{km/h}$ to $\SI{45.29}{km/h}$, global average $\SI{30.28}{km/h}$ to $\SI{29.39}{km/h}$, and why `gt_sac` brakes earlier ahead of sharp bends in Town02) and lateral deviation ($\SI{23.23}{cm}$ vs. $\SI{17.30}{cm}$) match Table 9 and Figures 14-15 consistently.

---

> **Comment 3.3:** The best checkpoints are selected on Town02, Town06, and Town10, which are then presented as unseen test environments. Model selection should be repeated on separate validation scenarios, followed by a fresh evaluation. The test towns are also deliberately similar to the training towns, which limits the out-of-distribution claim.

**Response:**

We clarified both points in the revised manuscript:

- **Checkpoint selection protocol (Sections 3.3.6 and 4.3):** In the original submission, Section 3.3.6 inadvertently generalized the 6-location validation setup (two locations per town in Town02, Town06, and Town10HD) across the entire pipeline. Auditing our training configurations confirmed that all Phase 1 runs (Sections 4.1 and 4.2, Tables 5 and 8) selected best checkpoints deterministically every $10{,}000$ steps using validation tracks strictly inside the training towns (Town01, Town03, and Town04), leaving Town02, Town06, and Town10HD isolated for testing. In contrast, Phase 2 (Section 4.3, Table 9) originally validated candidate checkpoints on those 6 Town02/Town06/Town10HD locations. We corrected Phase 2 model selection to validate strictly on training-town routes and re-ran Section 4.3 with the newly selected checkpoints.
* **Moderating out-of-distribution claims:** We replaced "out-of-distribution environments" with "unseen test circuits" throughout the manuscript and clarified the scope of generalization in Section 4.4 (*Limitations and Scope*), acknowledging that Town02, Town06, and Town10HD test generalization across unseen instances of matching urban/highway layouts rather than extreme rural or off-road terrain.

---

> **Comment 3.4:** The manuscript is contradictory about whether the vision policy was trained on ground truth or YOLOP observations. It also never defines how v_goal is computed. Without these details, the claimed isolation of perception noise and the learned-risk-aversion explanation cannot be assessed.

**Response:**

We clarified both points:

* **Training protocol for `yolop_sac`:** In Section 1 (*Introduction*) and Section 3.2 (*Problem Formulation and Setup*), we explicitly clarified that `yolop_sac` was trained online using live 2D waypoints predicted by our fine-tuned YOLOP model, while CARLA ground truth was used solely inside the reward function ("Perfect Teacher" supervision).
* **Mathematical definition of $v_{\text{goal}}$:** In Section 3.2.2 (*Observation Space and Feature Extraction*, Equations 1-2), we added the exact formulation of $v_{\text{goal}}^{\text{raw}}$ from two-zone yaw-invariant polyline curvature descriptors ($v_{\text{far}}$ over the full lookahead polyline and $v_{\text{near}}$ over the nearer segment), lateral offset ($|d_{\text{center}}|$), and asymmetric Exponential Moving Average (EMA) smoothing ($\alpha_{\text{decel}} > \alpha_{\text{accel}}$).

---

> **Comment 3.5:** The paper argues that DRL is preferable to PID, Pure Pursuit, and MPC but does not compare against them. Because the task provides centerline waypoints, these baselines are essential to show that DRL offers a real advantage.

**Response:**

We implemented a tuned decoupled Pure Pursuit-PID controller with integral anti-windup in Section 3.3.8 (*Classical Control Baseline: Pure Pursuit-PID Controller*), tuned strictly on the training towns and evaluated under the exact same $10\text{ Hz}$ ROS loop, target speed planner ($v_{\text{goal}}$), actuator limits, and 10 normalized 2D image-plane waypoints (back-projected via flat-ground homography) as the DRL agents in both Phase 1 and Phase 2. In Phase 1 (Table 5, formerly Table 4), Pure Pursuit-PID achieves $100.0\%$ strict success under noise-free ground-truth 2D waypoints with zero GPU training cost, while SAC achieves $36.5\%$-$49.3\%$ lower P99 lateral deviation on curved circuits (Town02, Town06) and $26.1\%$ higher average speed in Town06 operating directly on 2D image-plane waypoints. In Phase 2 (Table 9, formerly Table 6), `gt_pid` again achieves $100.0\%$ strict success ($90/90$), whereas under live YOLOP waypoints `yolop_pid` drops to $55.6\%$ route completion ($50/90$) and $45.6\%$ strict success ($41/90$, failing strict success completely in Town02 at $0/30$), confirming that noise-aware DRL (`yolop_sac`, $100.0\%$ route completion and $97.8\%$ strict success, $88/90$) handles visual perception jitter far more reliably than fixed-gain geometric control.

---

> **Comment 3.6:** Reported sample sizes are inconsistent: 30 runs are stated, while the tables imply about 24, 23, 10, or 9. Repeated episodes from the same policies are treated as independent, and an omnibus Kruskal-Wallis test cannot establish that SAC differs from each competitor. Seed-level analysis, pairwise corrected tests, effect sizes, and confidence intervals are needed.

**Response:**

We resolved all sample-size and statistical concerns in Section 3.4 (*Evaluation Setup*) and Section 4.1 (*Algorithms Benchmark*):

* **Exact sample sizes:** Section 3.4 explicitly documents $N = 24$ runs per controller per town in Phase 1 (12 checkpoints $\times$ 2 directions), $N = 10$ runs per setup per town in the ablation study, and $N = 30$ runs per controller per town in Phase 2, with explicit episode counts ($N = 24$, $N = 10$, and $N = 30$ per town) reported in Tables 5, 8, and 9.
* **Model-level & post-hoc statistics:** Section 4.1 now runs non-parametric Kruskal-Wallis tests ($\text{df}=3$, reporting $H$, $p$, and effect size $\epsilon^2$) both at the episode level ($N = 24$/town, $72$ pooled) and at the independent model level ($N_{\text{models}} = 12$ per algorithm, pairing CW/CCW runs per checkpoint). Pairwise Holm-Bonferroni Mann-Whitney $U$ tests with 95\% bootstrap confidence intervals and Fisher's exact tests confirm that SAC significantly outperforms DDPG ($+33.3\%$, $p_{\text{Holm}} = 1.06 \times 10^{-5}$), PPO ($+22.2\%$, $p_{\text{Holm}} = 1.68 \times 10^{-4}$), and TD3 ($+19.4\%$, $p_{\text{Holm}} = 1.76 \times 10^{-4}$) on pooled Strict Success, and also reduces lane invasions (all $p_{\text{Holm}} \le 1.83 \times 10^{-4}$).

---

> **Comment 3.7:** A run can count as successful with 24.9 lane invasions, while deviation and speed are computed only on successful runs. SAC is also the slowest agent in Town02 and Town06, so its safety advantage may simply reflect lower speed. Strict success rates, all-run analysis, speed-matched comparisons, and smoothness metrics are required.

**Response:**

We addressed every part of this comment:

* **Strict Success & all-run analysis:** Across Tables 5, 8, and 9, we separated **Route Completion** from **Strict Success** (requiring zero collisions, zero lane invasions, and zero stagnation; thus, Setup 1 in Town06 with $24.9$ lane invasions/ep. now reports $0.0\%$ Strict Success), computed all trajectory metrics across all episodes (including terminated runs), and added Table 6 (*Impact of Survivor Bias in Phase 1*) comparing all-episode against completed-only deviations.
* **Smoothness & speed-matched precision:** We added Section 4.1.1 (*Control Smoothness and Speed-Matched Precision*) and Table 7 (*Pooled Control Smoothness and Speed-Matched Lateral Deviation across All 288 DRL Phase 1 Runs*). Across all 288 runs, SAC achieves the lowest RMS steering rate ($0.0259 \pm 0.0126$, roughly $4\times$ lower than DDPG and $36\%$-$40\%$ lower than TD3/PPO) and lowest RMS throttle/brake rates. In the $[50-70]\text{ km/h}$ speed bin, SAC logs $48,036$ steps (more than PPO or DDPG) at $0.069 \pm 0.063\text{ m}$ lateral error, confirming that its safety advantage is not merely an artifact of slow driving.

---

> **Comment 3.8:** Removing abrupt-curve exposure yields lower average success and more collisions than removing initial position variety, contradicting the claim that the latter is unequivocally most important. Some removals even improve certain metrics, and the design does not test interactions or separate geometry from experience distribution.

**Response:**

We revised Section 4.2 (*Variety Contribution*) and Section 5 (*Conclusions*) to remove the claim that Initial Position Variety is unequivocally most important. Instead, we show that **Initial Position Variety (Feature A)** and **Abrupt Curve Exposure (Feature D)** have the largest impact on reliability, each addressing a different failure mode (off-center recovery and preventing persistent lane drift vs. surviving sharp $90^\circ$ turns). We also added a dedicated paragraph (*Factor Interactions and Ablation Scope*) in Section 4.2 acknowledging the one-factor-at-a-time leave-one-out scope and explicitly discussing factor coupling between geometry and starting-state experience distributions.

---

## Response to Reviewer #4

> **Comment 4.1:** The manuscript presents a strong and well-executed benchmark of DRL algorithms (PPO, DDPG, TD3, and SAC) for autonomous lane following using YOLOP perception and the CARLA simulator. The experimental design is comprehensive, including statistical validation, ablation studies, latency analysis, and perception-to-control evaluation.
>
> The results clearly demonstrate the superiority of SAC and provide valuable insights into training diversity and robust autonomous driving control. The benchmark analyses are well supported by experimental evidence.
>
> The main limitation is that validation is restricted to simulation environments without dynamic traffic or real-world experiments. These limitations should be discussed more explicitly.

**Response:**

Thank you for your positive feedback. We have added a dedicated Section 4.4 (*Limitations and Scope*) and explicitly stated these boundaries in Section 1 (*Introduction*) and Section 5 (*Conclusions*), framing our simulation benchmark as a controlled baseline prior to multi-agent traffic and physical vehicle deployment.

---

## Response to Reviewer #5

> **Comment 5.1:** First, there are critical numerical contradictions across the manuscript: the Abstract claims that the best-performing SAC agent reaches peaks of 90 km/h without lane departures, whereas Table 6 reports a maximum speed of 39.60 km/h for yolop_sac and non-zero lane invasions and collisions in Town06 (93.3% success rate). Similarly, the gt_sac metrics in Table 6 (e.g., 20.40 km/h average speed in Town06) directly contradict both Table 4 (55.46 km/h) and Figure 15, and the training step units in Table 1 and Figure 4 (e.g., 2,500 steps for SAC) conflict with Section 3.3.6, which states that checkpoints are evaluated every 10,000 training steps.

**Response:**

We addressed every numerical and unit inconsistency:

- **Training convergence units:** Table 2 (*Training Convergence and Computational Cost of DRL Algorithms*, formerly Table 1) and Figure 4 now use consistent **Episodes** units, and Section 3.3.7 (*Training Convergence and Computational Cost*) explicitly reconciles episode counts with the 10,000-step validation interval: given the explicit `Maximum Episode Length` truncation cap (600 steps in Phase 1 and 300 steps in Phase 2 vision-based training, Section 3.2.3) and stabilized Phase 1 episodes averaging roughly 400–600 environment steps, SAC's 2,500 convergence episodes correspond to approximately 1,000,000–1,500,000 environment steps (i.e., 100–150 validation checks).
- **Phase 1 vs. Phase 2 speed consistency:** Phase 2 (Table 9, formerly Table 6) evaluates shorter intersection-filtered segments with matched horizon ROI cropping ($\approx 0.45H$, Section 3.2.2) rather than the full uncropped loops in Phase 1 (Table 5, formerly Table 4), which directly explains why `gt_sac` records lower speeds in Table 9 (e.g., $\SI{27.10}{km/h}$ in Town06, $\SI{83.87}{km/h}$ peak in Town02) than in Table 5 ($\SI{55.46}{km/h}$ in Town06). We also removed the broad "90 km/h without lane departures" wording from the Abstract and synchronized every Abstract, Section 4.3, Table 9, Figures 14-15, and Section 5 figure (`gt_sac` $\SI{30.28}{km/h}$ avg / $\SI{83.87}{km/h}$ peak vs. `yolop_sac` $\SI{29.39}{km/h}$ avg / $\SI{45.29}{km/h}$ peak, $100.0\%$ route completion, and $97.8\%$ strict success, $88/90$).

---

> **Comment 5.2:** Second, there is a validation leakage issue: Section 3.4 describes Town02, Town06, and Town10HD as "completely unseen inference circuits," yet Section 3.3.6 states that best-agent checkpoint selection was performed using validation episodes inside those exact three towns.

**Response:**

Thank you for flagging this discrepancy. In the original submission, Section 3.3.6 inadvertently generalized the 6-location validation setup (two locations per town in Town02, Town06, and Town10HD) across the entire pipeline. Checking our training configurations confirmed that all Phase 1 runs (Sections 4.1 and 4.2, Tables 5 and 8) selected best checkpoints deterministically every $10{,}000$ steps using fixed validation tracks strictly inside the training towns (Town01, Town03, and Town04), leaving Town02, Town06, and Town10HD isolated for testing; accordingly, the Phase 1 metrics in Tables 5 and 8 are unchanged (aside from restoring two previously omitted runs, TD3 in Town02 and Setup 4 in Town02, and computing P95/P99 as per-episode mean $\pm$ SD). In contrast, Phase 2 (Section 4.3, Table 9) originally validated candidate checkpoints on those 6 Town02/Town06/Town10HD locations. We corrected Section 3.3.6 and Phase 2 model selection to validate strictly on training-town routes and re-ran Section 4.3 with the newly selected checkpoints.

---

> **Comment 5.3:** Third, the training protocol for yolop_sac is ambiguous—Sections 1 and 3.2 imply that ground-truth-trained policies are deployed directly on YOLOP outputs, whereas Section 4.3.1 states that the agent was trained using realistic YOLOP perception. The authors must reconcile all numerical discrepancies, clarify the exact training-versus-inference pipeline for Phase 2, and address the validation-test overlap.

**Response:**

We revised Section 1 (*Introduction*) and Section 3.2 (*Problem Formulation and Setup*) to make clear that `yolop_sac` was trained online using live 2D waypoints predicted by our fine-tuned YOLOP model, while CARLA ground truth was used exclusively in the reward function ("Perfect Teacher" supervision). Section 3.2.2 (*Observation Space and Feature Extraction*) also clarifies the exact Phase 1 ($\mathbf{s}_t \in \mathbb{R}^{25}$) versus Phase 2 ($\mathbf{s}_t \in \mathbb{R}^{75}$, 3-frame stacking) observation pipelines.

---

> **Comment 5.4:** To further strengthen the scientific rigor and presentation of the study, the authors should include a classical control baseline (e.g., Pure Pursuit or PID) operating on the identical 2D waypoint observation space to contextualize the practical value of DRL in obstacle-free lane following, and report standard deviations alongside means in Tables 4, 5, and 6.

**Response:**

We implemented a tuned decoupled Pure Pursuit-PID controller in Section 3.3.8 (*Classical Control Baseline: Pure Pursuit-PID Controller*) operating on the exact same 10 normalized 2D image-plane waypoints via flat-ground homography in **both** Phase 1 (Table 5, formerly Table 4) and Phase 2 (Table 9, formerly Table 6), and added $\text{Mean} \pm \text{SD}$ across all result tables (Tables 5, 6, 7, 8, and 9). In Phase 2, `gt_pid` achieves $100.0\%$ strict success ($90/90$), while under live YOLOP waypoints `yolop_pid` drops to $55.6\%$ route completion ($50/90$) and $45.6\%$ strict success ($41/90$), compared with $100.0\%$ route completion ($90/90$) and $97.8\%$ strict success ($88/90$) for `yolop_sac`.

---

> **Comment 5.5:** In Table 2, the authors should also acknowledge and explain the drop in real-world TuLane Global mIoU (from 34.72% to 29.18%) rather than highlighting only the Lane Line IoU gain, and resolve the naming inconsistency between YOLOP (main text) and YOLOPv2 (Table 3).

**Response:**

* **TuLane Global mIoU artifact corrected:** Checking our segmentation evaluation script showed that the earlier TuLane Global mIoU drop ($34.72\%$ to $29.18\%$) was a metric artifact: Global mIoU is an unweighted 3-class mean (background, drivable area, lane lines), and because TuLane lacks drivable-area ground truth, passing an all-zero dummy drivable-area mask penalized every predicted road pixel as a background false negative, artificially lowering Background IoU for the better-performing fine-tuned model. We have corrected Table 3 (*Overall Perception Backbone Benchmark: Baseline YOLOP vs. Fine-Tuned YOLOP*, formerly Table 2) to mark TuLane Global mIoU as `—` (with an explanatory footnote) and updated Section 3.5 to report the valid real-world Lane Line IoU gain of $+8.20\%$ ($30.72\%$ to $38.92\%$).
* **Consistent terminology:** We standardized naming to `YOLOP` throughout Table 4 (*Computational Execution Time Breakdown of the Perception-Action Pipeline*, formerly Table 3) and the main text.

---

> **Comment 5.6:** Finally, several presentation issues should be cleaned up—including replacing the raw auto-generated plot titles in Figures 10 and 11 (e.g., "Experiment speed histograms Histogram")—and the authors are strongly encouraged to release their custom training configurations, YOLOP fine-tuning weights, and evaluation scripts in a public repository to ensure reproducibility.

**Response:**

We removed the raw auto-generated plot titles from Figures 10 and 11 (`combined_Town02_Opt_speeds.png` and `combined_Town02_Opt_position_deviations_with_sign.png`), and released all custom source code, training configurations, routes, seeds, Pure Pursuit-PID controller, and analysis scripts on GitHub (`https://github.com/RoboticsLabURJC/2020-phd-ruben-lucas`) as well as evaluation logs, latency records, trained DRL checkpoints, and fine-tuned YOLOP weights on Hugging Face (`https://huggingface.co/datasets/roboticslaburjc/cav_followlane_benchmark` and `https://huggingface.co/roboticslaburjc/cav_followlane_benchmark/`), documented in the *Availability of Data and Materials* and *Code Availability* sections.

---

## Response to Reviewer #6

> **Comment 6.1:** 1. Explain why lane-line IoU improves while overall mIoU decreases after YOLOP fine-tuning.

**Response:**

Thank you for catching this. Checking our segmentation evaluation script showed that the earlier TuLane Global mIoU drop ($34.72\%$ to $29.18\%$) was an evaluation artifact rather than a real-world regression. Global mIoU is computed as an unweighted 3-class mean (background, drivable area, lane lines), and because TuLane lacks drivable-area ground truth, the script passed an all-zero dummy drivable-area mask. As a result, the fine-tuned model's more complete road-surface segmentation was penalized as false negatives against the background class, artificially pulling down 3-class mIoU even though real-world Lane Line IoU improved by $+8.20\%$ ($30.72\%$ to $38.92\%$). We have corrected Table 3 (*Overall Perception Backbone Benchmark*, formerly Table 2) to report `—` for TuLane Global mIoU (with a footnote defining 3-class Global mIoU) and updated Section 3.5 (*DeepLearning-based lane perception*) accordingly.

---

> **Comment 6.2:** 2. Resolve inconsistencies between the abstract, experimental tables, and reported performance claims.

**Response:**

We checked and synchronized all reported numbers across the Abstract, Section 4.1, Section 4.3, Tables 5-9, Figures 14-15, and Section 5. In particular, we removed broad "90 km/h without lane departures" claims from the Abstract, clarified why Phase 2 intersection-filtered segments with matched horizon ROI cropping ($\approx 0.45H$, Section 3.2.2) yield lower speeds than Phase 1 full circuits, and reported exact per-phase metrics (`gt_sac` $\SI{30.28}{km/h}$ global avg / $\SI{83.87}{km/h}$ peak vs. `yolop_sac` $\SI{29.39}{km/h}$ global avg / $\SI{45.29}{km/h}$ peak, $100.0\%$ route completion, and $97.8\%$ strict success, $88/90$; `gt_pid` $100.0\%$, $90/90$ vs. `yolop_pid` $55.6\%$ route completion, $50/90$, and $45.6\%$ strict success, $41/90$).

---

> **Comment 6.3:** 3. Provide complete statistical test results, including sample sizes, p-values, and variability measures.

**Response:**

Section 4.1 (*Algorithms Benchmark*) now reports exact sample sizes ($N = 24$/town, $72$ pooled per DRL algorithm; $N_{\text{models}} = 12$ independent checkpoints), Kruskal-Wallis $H$, $\text{df} = 3$, $p$, and $\epsilon^2$, Holm-Bonferroni Mann-Whitney $U$ tests with 95\% bootstrap CIs, and Fisher's exact tests, alongside $\text{Mean} \pm \text{SD}$ in all result tables (Tables 5, 6, 7, 8, and 9).

---

> **Comment 6.4:** 4. Justify the hyperparameters and training budgets used for comparing the four algorithms.

**Response:**

Sections 3.3.1-3.3.5 and 3.3.7 document the shared 5-layer MLP architecture ($128$ units, ReLU), Adam learning rate ($3 \times 10^{-4}$), $\gamma = 0.99$ (the Stable-Baselines3 default), identical 72-hour maximum wall-clock budget (with convergence reached in 14-40 hours across algorithms in Table 2), native Stable-Baselines3 v2.4.1 defaults (`train_freq=1`, `gradient_steps=1`, `learning_starts=100`, replay buffer $1 \times 10^6$, minibatch $256$ for off-policy agents vs. 10 epochs / minibatch $1024$ for PPO, with all remaining algorithm-internal settings kept at SB3 v2.4.1 defaults to avoid manual retuning bias), and algorithm-specific parameters selected via preliminary tuning strictly on the training towns (Town01, Town03, and Town04).

---

> **Comment 6.5:** 5. Clarify the number of training runs, random seeds, evaluation episodes, and checkpoint-selection criteria.

**Response:**

Section 3.3.6 (*Variability and Agent Selection*) specifies the 4 fixed seeds (`1, 42, 888, 1234`), 3 independent runs per seed ($48$ total baseline runs), and deterministic checkpoint selection every $10{,}000$ steps on training-town validation routes (Town01, Town03, and Town04) for all Phase 1 runs. Phase 2's validation setup, which originally used 6 locations in Town02, Town06, and Town10HD, was corrected to validate strictly on training-town routes and re-run. Section 3.4 (*Evaluation Setup*) explicitly lists evaluation episode counts for every phase ($N = 24$/town in Phase 1, $N = 10$/town in the ablation, $N = 30$/town in Phase 2).

---

> **Comment 6.6:** 6. Evaluate robustness under challenging conditions, such as missing lane markings, illumination changes, and severe perception errors.

**Response:**

We did not run separate per-condition stress-test tables (e.g., isolated fog-only, night, or synthetic dropout sweeps), and we state that scope explicitly in Section 4.4 (*Limitations and Scope*). Instead, we document the robustness mechanisms, existing empirical evaluations, and boundary conditions across the manuscript:

- **Illumination and weather variation:** Section 3.3 (*Training Setup*) documents training under multiple weather profiles and lighting ranging from clear noon to sunset, while Section 3.5 (*DeepLearning-based lane perception*) specifies the randomized dry-asphalt YOLOP fine-tuning conditions (sun azimuth $[0^\circ, 360^\circ]$, sun elevation $\{8^\circ, 15^\circ, 25^\circ, 35^\circ, 50^\circ, 75^\circ\}$, cloudiness $[0, 100]\%$, and fog density $\{0, 5, 15\}$).
- **Missing lane markings and perception-error handling:** Undetected points are explicitly encoded as `-1` (Sections 3.2.2 and 3.5), and `DrivablePost` provides an ego-lane connected-component fallback when lane markings are absent (Section 3.5). During Phase 2, 3-frame observation stacking (Section 3.2.2) further dampens frame-to-frame jitter.
- **Empirical and geometric error bounds:** On the geometric side, Equations 4-5 (Section 3.5) convert the 95th-percentile waypoint error ($\Delta u \le 20\text{ px}$) into physical lateral error ($\SI{0.13}{\meter}$-$\SI{0.22}{\meter}$ at near-field $Z = 3-5\text{ m}$ and $\SI{0.67}{\meter}$-$\SI{0.89}{\meter}$ at $Z = 15-20\text{ m}$). Empirically, cross-domain robustness under unseen real-world lighting and markings is evaluated on 2,000 TuLane frames (Table 3, $+8.20\%$ Lane Line IoU gain), and closed-loop resilience under live YOLOP jitter and transient dropouts is evaluated in Phase 2 (Section 4.3, Table 9), where `yolop_sac` achieves $100.0\%$ route completion ($90/90$) and $97.8\%$ strict success ($88/90$) while `yolop_pid` drops from $100.0\%$ under ground truth ($90/90$) to $55.6\%$ route completion ($50/90$) and $45.6\%$ strict success ($41/90$).
- **Explicit boundary conditions:** Section 4.4 (*Limitations and Scope*) explicitly defines what remains out of scope for the current single-camera setup, including completely unmarked junctions (pruned in Phase 2) as well as severe night and heavy-rain occlusions, which we leave for future multi-condition benchmarking.

---

> **Comment 6.7:** 7. Validate the reported effects of training-scenario diversity through experiments across multiple random seeds as ablation study.

**Response:**

Each ablated configuration in Table 8 (*Ablation Study Quantitative Results across Inference Towns*, formerly Table 5) was evaluated across $N = 10$ independent runs per unseen town ($30$ runs per setup across 3 towns) with full all-episode $\text{Mean} \pm \text{SD}$, Route Completion, and Strict Success reported. In Section 4.2 (*Variety Contribution*, paragraph *Factor Interactions and Ablation Scope*), we explicitly acknowledge that our leave-one-out ablation captures primary main effects while running a full multi-seed $2^5$ factorial ablation grid across synchronous CARLA remains computationally prohibitive and is left for future work. We also refined our conclusions to show that Initial Position Variety (Feature A) and Abrupt Curve Exposure (Feature D) have the largest impact on reliability, each addressing a different failure mode.

---

> **Comment 6.8:** 8. Clarify YOLOP model versions, inference configurations, filtering procedures, and their interactions with the control system.

**Response:**

We standardized naming to `YOLOP` throughout the manuscript and expanded Section 3.5 (*DeepLearning-based lane perception*) to document the exact preprocessing ($640 \times 384$ letterbox, ImageNet normalization), two-phase Adam fine-tuning with frozen Detection/BatchNorm statistics, morphological post-processing (`LinesPost` closing, Zhang-Suen skeletonization, spur pruning, polynomial fitting; `DrivablePost` closing fallback; 10-row linear interpolation), and how 3-frame observation stacking ($\mathbf{s}_t \in \mathbb{R}^{75}$, Section 3.2.2) interacts with the SAC controller to dampen frame-to-frame perception jitter.

---

## Response to Reviewer #7

> **Comment 7.1 (Major Comment 1):** 1. Experimental design and sample sizes: The manuscript provides inconsistent descriptions of the training and evaluation procedures across Sections 3.3.6, 3.4, and 4.1. Please reconcile these descriptions and clearly report the number of independent runs, episodes, and observations for each algorithm, evaluation circuit, and experiment.

**Response:**

Section 3.4 (*Evaluation Setup*) now provides an explicit itemized breakdown of $N$ for every phase: $N = 24$ runs per controller per town in Phase 1 (12 converged checkpoints $\times$ 2 directions for each DRL policy, plus $N = 24$ for Pure Pursuit-PID), $N = 10$ runs per configuration per town in the ablation study, and $N = 30$ runs per controller per town ($90$ total) in Phase 2. All numbers match Tables 5, 6, 7, 8, and 9.

---

> **Comment 7.2 (Major Comment 2):** 2. Statistical analysis: The statistical comparisons, including the Kruskal-Wallis tests, require more complete reporting. Please provide test statistics, degrees of freedom, exact sample sizes, p-values, effect sizes, and appropriate post-hoc comparisons. Confidence intervals and corrections for multiple comparisons should also be considered. Furthermore, excluding failed episodes from trajectory-based metrics may introduce survivorship bias; failure rates should therefore be reported alongside these metrics.

**Response:**

Section 4.1 (*Algorithms Benchmark*) now reports complete episode-level and model-level Kruskal-Wallis tests ($H$, $\text{df} = 3$, $p$, $\epsilon^2$), Holm-Bonferroni Mann-Whitney $U$ tests with 95\% bootstrap CIs, and Fisher's exact tests. All result tables (Tables 5, 8, and 9) report both **Route Completion** and **Strict Success** with explicit sample sizes ($N$) alongside all-episode $\text{Mean} \pm \text{SD}$ trajectory metrics, complemented by Table 6 (*Impact of Survivor Bias in Phase 1*) comparing all-episode against completed-only lateral deviations to eliminate survivorship bias.

---

> **Comment 7.3 (Major Comment 3):** 3. Fairness of algorithm comparisons: Please clarify how comparable training budgets, environment interactions, gradient updates, hyperparameter tuning, and computational resources were ensured across PPO, DDPG, TD3, and SAC. Algorithm-specific settings, exploration strategies, and model-selection procedures should also be sufficiently documented.

**Response:**

In Sections 3.3.1-3.3.7, we documented the fairness controls across all 48 baseline training runs:

* **Shared architecture and wall-clock budget:** All algorithms used identical 5-layer MLPs ($128$ units per layer, ReLU), Adam learning rates ($3 \times 10^{-4}$), discount factor ($\gamma = 0.99$), state normalization, synchronous CARLA step ($\Delta t = \SI{0.1}{s}$), and a unified maximum training budget of $\SI{72}{hours}$ per run on identical workstation hardware.
* **Native update dynamics and default parity:** We preserved Stable-Baselines3 v2.4.1 native defaults for each paradigm: one gradient update per environment step (`train_freq=1`, `gradient_steps=1` after `learning_starts=100`) with a replay buffer capacity of $1 \times 10^6$ transitions and minibatch size of $256$ for all off-policy algorithms (DDPG, TD3, SAC), compared to rollout batch updates ($10$ epochs per rollout, minibatch size $1024$) for on-policy PPO, with all remaining algorithm-internal settings kept at Stable-Baselines3 v2.4.1 defaults to avoid manual retuning bias.
* **Unbiased tuning and model selection:** Hyperparameters were tuned via identical preliminary sweeps exclusively on the training towns (Town01, Town03, and Town04), and all Phase 1 best checkpoints were chosen deterministically every $10{,}000$ steps on internal training-town validation routes. The 6-location Town02/Town06/Town10HD validation setup mentioned in the original draft applied only to Phase 2 (Section 4.3), which was corrected to validate strictly on training-town routes and re-run.

---

> **Comment 7.4 (Major Comment 4):** 4. Perception performance and generalization: Table 2 indicates that although fine-tuning substantially improves segmentation performance in CARLA, global mIoU on the real-world TuLane dataset decreases from 34.72% to 29.18%. This discrepancy requires explanation, particularly regarding class-level performance and generalization. Claims concerning improved real-world perception should be appropriately qualified.

**Response:**

Checking our evaluation script showed that the earlier TuLane Global mIoU decrease ($34.72\%$ to $29.18\%$) was caused by scoring predicted drivable-area pixels against an all-zero dummy ground-truth mask on TuLane (which lacks drivable-area labels). We have corrected Table 3 (*Overall Perception Backbone Benchmark*, formerly Table 2) to mark TuLane Global mIoU as `—` with an explanatory footnote defining 3-class Global mIoU, retained the valid real-world Lane Line IoU improvement ($+8.20\%$, from $30.72\%$ to $38.92\%$), and qualified our real-world claims to offline perception validation alongside closed-loop CARLA simulation.

---

> **Comment 7.5 (Major Comment 5):** 5. Waypoint estimation accuracy: The reported waypoint localization error of approximately 20 pixels in 95% of images does not directly establish acceptable physical positioning accuracy. Please explain the relationship between pixel-level errors and lateral displacement, considering camera geometry and perspective, and provide further validation if possible.

**Response:**

In Section 3.5 (*DeepLearning-based lane perception*, Equations 4 and 5), we added the pinhole geometric conversion $\Delta X(Z) = (\Delta u \cdot Z) / f_x$ with $f_x = W / (2 \tan(\text{FOV}_h / 2)) \approx 448.13\text{ px}$ ($W = 1280\text{ px}$, $\text{FOV}_h = 110^\circ$). Evaluating this relation shows that a $20$-pixel horizontal error corresponds to just $\SI{0.13}{\meter}$-$\SI{0.22}{\meter}$ in the near field ($Z = 3-5\text{ m}$, under $7\%$ of a $\SI{3.5}{\meter}$ CARLA lane width) and $\SI{0.67}{\meter}$-$\SI{0.89}{\meter}$ in the far field ($Z = 15-20\text{ m}$), where immediate steering relies primarily on the more accurate near-field waypoints.

---

> **Comment 7.6 (Major Comment 6):** 6. Scenario-diversity ablation: The substantial performance reductions observed when initial-position variety or abrupt-curve exposure is removed are interesting. However, please clarify the number of independent runs and the statistical reliability of these results. Potential interactions between scenario-design factors should also be discussed.

**Response:**

We clarified the exact run counts and denominators ($N = 10$ per configuration per town) in Section 3.4 (*Evaluation Setup*) and directly inside Table 8 (*Ablation Study Quantitative Results across Inference Towns*, formerly Table 5) in Section 4.2 (*Variety Contribution*), alongside $\text{Mean} \pm \text{SD}$ over all episodes. We also added a dedicated paragraph (*Factor Interactions and Ablation Scope*) in Section 4.2 discussing how our leave-one-out design captures primary main effects while acknowledging multi-factor interactions (such as the coupling between Initial Position Variety (A) and Abrupt Curve Exposure (D) when starting near sharp corners), which are left for future work due to the high simulation cost.

---

> **Comment 7.7 (Major Comment 7):** 7. Real-time performance: The reported average processing latency of 88 ms per frame is close to the 100 ms simulation time step. Please provide latency variability, including median and high-percentile values, and report whether any deadlines were missed. It should also be clarified whether the measurement includes the complete perception-to-action pipeline and communication overhead.

**Response:**

We optimized the evaluation pipeline and expanded Table 4 (*Computational Execution Time Breakdown of the Perception-Action Pipeline*, formerly Table 3) in Section 3.5 to report Mean, Median, P95, and P99 latencies across $N = 395$ consecutive frames for the complete perception-to-action loop, including SAC policy inference ($\SI{3.06}{ms}$) and ROS communication and state normalization overhead ($\SI{2.41}{ms}$). Total average cycle latency dropped from $\SI{88.0}{ms}$ to $\SI{58.84}{ms}$ (median: $\SI{51.03}{ms}$, P95: $\SI{93.23}{ms}$, P99: $\SI{108.39}{ms}$). Through the 95th percentile, the loop completes within the $\SI{100}{ms}$ control step budget; rare deadline overruns occur only in the upper tail, driven primarily by variance in centerlane and boundary coordinate extraction (median $\SI{6.52}{ms}$ vs. P99 $\SI{54.95}{ms}$). In our asynchronous ROS Noetic loop, such brief overruns simply delay the next command slightly (introducing minor scheduling jitter while the previous action remains active) rather than halting control, which also explains why the earlier higher-latency pipeline remained operationally stable, especially since its $\SI{88.0}{ms}$ figure was inflated by non-essential diagnostic overhead rather than algorithmic bottlenecks.

Specifically, we applied three runtime optimizations that leave the segmentation masks, extracted waypoints, and policy outputs mathematically unchanged:

- **Eliminated per-frame GPU cache flushes:** Removed unnecessary GPU memory clearing on every step to prevent synchronization stalls.
- **Disabled evaluation-mode debug overhead:** Skipped per-frame debug overlays, intermediate image copies, and non-essential ground-truth error queries during evaluation.
- **Localized lane-component extraction:** Restricted lane-segment searches to each component's local region rather than repeatedly scanning the full image, cutting coordinate extraction mean latency from $\SI{45.9}{ms}$ to $\SI{15.00}{ms}$.

---

> **Comment 7.8 (Major Comment 8):** 8. Ground-truth versus vision-based control: The degradation observed with YOLOP-based perception, particularly the increase in lateral deviation and reduction in speed, requires further discussion. Please clarify whether the policies were trained using ground-truth observations, vision-based observations, or both, and explain the corresponding training and evaluation procedures.

**Response:**

Section 1 (*Introduction*), Section 3.2 (*Problem Formulation and Setup*), and Section 4.3 (*Impact of DL-based Lane Perception vs. Ground-Truth Perception*) now explicitly distinguish Phase 1 (ground-truth training and evaluation) from Phase 2 (`yolop_sac` trained online on live YOLOP 2D waypoints with ground-truth reward supervision, compared against `gt_sac`, `gt_pid`, and `yolop_pid` on identical intersection-free routes with matched horizon ROI cropping $\approx 0.45H$, Section 3.2.2). Section 4.3 and Table 9 quantify the exact trade-offs under live YOLOP perception: peak speed is moderated from $\SI{83.87}{km/h}$ (`gt_sac`) to $\SI{45.29}{km/h}$ (`yolop_sac`), global average speed shifts from $\SI{30.28}{km/h}$ to $\SI{29.39}{km/h}$ (with `gt_sac` decelerating earlier before dense Town02 curves due to its cleaner far-horizon lookahead), and `yolop_sac` maintains a tight $\SI{17.30}{cm}$ global mean lateral deviation (vs. $\SI{23.23}{cm}$ for the faster-peaking `gt_sac`) while achieving $100.0\%$ route completion ($90/90$, zero collisions) and $97.8\%$ strict success ($88/90$) versus `yolop_pid`'s drop to $55.6\%$ route completion ($50/90$) and $45.6\%$ strict success ($41/90$).

---

> **Comment 7.9 (Major Comment 9):** 9. Reward design and generalization: Please justify the reward-function coefficients and discuss how the selected reward formulation may influence the relative ranking of the algorithms. Moreover, since the experiments are conducted in CARLA without realistic dynamic traffic participants, claims concerning real-world deployment, safety, and robustness should be moderated.

**Response:**

In addition to the *Physical Scaling and Reward Formulation Rationale* added in Section 3.2.3 (*Reward Function*), we added a discussion in Section 4.1 (*Algorithms Benchmark*) explaining how each algorithm handles the speed-versus-safety trade-off in our shared reward function ($R_t$ in Equation 3) without algorithm-specific retuning, causing deterministic policies (DDPG, TD3) to collapse into aggressive trajectories while favoring SAC's smoother, entropy-regularized speed adaptation. We also moderated our hardware claims in Section 3.1 (*Frameworks*) and added Section 4.4 (*Limitations and Scope*).

---

> **Comment 7.10 (Major Comment 10):** 10. Reproducibility and data availability: The statement that implementation details and datasets are available upon request is insufficient for independent verification. The authors are encouraged to provide the implementation, CARLA configurations, scenario-generation procedures, random seeds, trained model checkpoints, YOLOP weights, and evaluation scripts in a publicly accessible repository.

**Response:**

We updated the *Availability of Data and Materials* and *Code Availability* declarations to point to our public repositories: source code, training configurations, CARLA routes, random seeds, Pure Pursuit-PID controller, and analysis scripts are available at `https://github.com/RoboticsLabURJC/2020-phd-ruben-lucas`, and evaluation logs, latency records, trained DRL checkpoints, and fine-tuned YOLOP weights are hosted on Hugging Face at `https://huggingface.co/datasets/roboticslaburjc/cav_followlane_benchmark` and `https://huggingface.co/roboticslaburjc/cav_followlane_benchmark/`.

---

> **Comment 7.11 (Minor Comment 11):** 11. Please clarify how the convergence steps reported in Table 1 are defined and how they relate to the training curves in Figure 4.

**Response:**

Section 3.3.7 (*Training Convergence and Computational Cost*) now defines `Convergence Episodes` in Table 2 (*Training Convergence and Computational Cost of DRL Algorithms*, formerly Table 1) as the episode at which the deterministic training-town validation return (evaluated every 10,000 steps) levels off at its final plateau in Figure 4. It also explains how episode counts map to the 10,000-step validation interval: given the explicit `Maximum Episode Length` truncation cap (600 steps in Phase 1 and 300 steps in Phase 2 vision-based training, Section 3.2.3) and stabilized Phase 1 episodes averaging roughly 400–600 environment steps, SAC's 2,500 convergence episodes correspond to approximately 1,000,000–1,500,000 environment steps (i.e., 100–150 validation checks).

---

> **Comment 7.12 (Minor Comment 12):** 12. The peak speed of 90 km/h reported in the abstract should be distinguished from the maximum speed achieved by the vision-based controller (39.60 km/h).

**Response:**

We revised the Abstract, Section 4.3 (*Impact of DL-based Lane Perception vs. Ground-Truth Perception*), and Section 5 (*Conclusions*) to clearly distinguish the Phase 1 $\SI{90}{km/h}$ straightaway target speed from the Phase 2 intersection-filtered evaluation speeds reported in Table 9, where `gt_sac` peaks at $\SI{83.87}{km/h}$ (under matched $\approx 0.45H$ horizon ROI cropping, Section 3.2.2) and the vision-based controller `yolop_sac` peaks at $\SI{45.29}{km/h}$.

---

> **Comment 7.13 (Minor Comment 13):** 13. Please improve the explanation and interpretation of Tables 2-6, particularly the real-world segmentation results, latency measurements, evaluation percentages, sample sizes, and lateral-deviation results. Exact counts and denominators should accompany the reported percentages.

**Response:**

We added explicit episode counts ($N = 24$, $N = 10$, and $N = 30$ per town) and all-episode $\text{Mean} \pm \text{SD}$ metrics to Table 5 (*Algorithms Benchmark*, formerly Table 4), Table 8 (*Ablation Study*, formerly Table 5, reporting `20.0%` route completion over $N = 10$ for Setup 4 in Town02), and Table 9 (*Perception Comparison*, formerly Table 6, with exact episode counts such as $90/90$, $88/90$, $50/90$, and $41/90$ reported in Section 4.3), added Table 6 (*Impact of Survivor Bias in Phase 1*) comparing all-episode against completed-only lateral deviations, expanded the Section 3.5 (*DeepLearning-based lane perception*) discussion of Table 3's CARLA and TuLane segmentation results (formerly Table 2), and expanded Table 4 (formerly Table 3) to report Mean, Median, P95, and P99 latencies across $N = 395$ evaluated frames, alongside a complete explanation of all Phase 2 `gt_sac`, `yolop_sac`, `gt_pid`, and `yolop_pid` metrics in Section 4.3 and Table 9.

---

> **Comment 7.14 (Minor Comment 14):** 14. The Introduction and Related Work sections could be more focused. Please strengthen the identification of the research gap and clarify the contribution of this benchmark relative to existing continuous-control and autonomous lane-following studies.

**Response:**

We condensed the opening motivation in Section 1 (*Introduction*) to focus directly on modular continuous control under perception uncertainty, and added Table 1 (*Comparison of Recent DRL Continuous Control Benchmarks*) in Section 2.4 (*Continuous Lane-Following Control Benchmarks*) comparing our study with recent DRL lane-following benchmarks in terms of multi-seed evaluation, scenario-diversity ablation, vision-versus-ground-truth isolation, and middleware constraints.

---

> **Comment 7.15 (Minor Comment 15):** 15. Please clarify the observation dimensions, coordinate normalization, waypoint-buffer representation, reward components and units, and exploration strategies used by each algorithm.

**Response:**

We updated Section 3.2.2 (*Observation Space and Feature Extraction*) to explicitly specify the observation dimensions, normalization, and temporal stacking across phases:

* **Normalized Single-Frame Observation ($\mathbf{o}_t \in \mathbb{R}^{25}$):** Each frame concatenates $20$ normalized 2D pixel coordinates ($[u_0, \dots, u_9, v_0, \dots, v_9]$ divided by camera resolution), $3$ normalized kinematic variables ($\theta_{\text{steer}} \in [-1, 1]$, $v / v_{\text{base}}$, and $v_{\text{goal}} / v_{\text{base}}$), and $2$ previous control actions ($\mathbf{a}_{t-1}$).
* **Frame-Stacking Representation:** Phase 1 uses single-frame noise-free observations ($\mathbf{s}_t \in \mathbb{R}^{25}$), whereas Phase 2 (`gt_sac` vs. `yolop_sac`) stacks the last $3$ consecutive observation frames ($\mathbf{s}_t = [\mathbf{o}_{t-2}, \mathbf{o}_{t-1}, \mathbf{o}_t] \in \mathbb{R}^{75}$, initialized at $t=0$ via Stable-Baselines3's zero-padded history buffer $[\mathbf{0}, \mathbf{0}, \mathbf{o}_0]$) to dampen frame-to-frame visual perception jitter while maintaining an identical input structure across both conditions.
* **Reward Units & Exploration:** Reward component units and scaling (including $|\text{center\_distance}|$ in meters, the $(1.0 - |\text{center\_distance}|)^2$ centering factor, and $|\text{center\_distance}| > \SI{1.0}{\meter}$ termination) are detailed in Section 3.2.3 (*Reward Function*), and algorithm-specific exploration strategies are documented in Sections 3.3.2-3.3.5.

---

We again thank the Editor and all Reviewers for their valuable time and insights.

Regards,
Rubén Lucas Zaragoza
