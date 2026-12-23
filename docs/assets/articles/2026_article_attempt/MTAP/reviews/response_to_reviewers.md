# Response to Reviewers

**Manuscript Title:** Continuous Control for Vision-Based Lane Following: Benchmarking Deep Reinforcement Learning Algorithms

**Journal:** *Multimedia Tools and Applications* (MTAP)

**Submission Tracking:** MTAP-D-26-04375

---

Dear Editor and Reviewers,

We sincerely thank the Associate Editor and all seven reviewers for their thorough and constructive feedback. Your comments helped us resolve several reporting inconsistencies and strengthen the methodological clarity of our study. Below is our point-by-point response detailing the changes made across the manuscript.

---

## Response to Reviewer #1

> **Comment 1.1:** Clearly distinguish the scientific novelty of the benchmarking framework from existing DRL comparisons for autonomous lane-following.

**Response:**

Thank you for this suggestion. We have revised Section 1 and Section 2.4 (including a new comparative positioning table, Table 1) to clarify that our contribution goes beyond comparing standard DRL algorithms in isolation. Specifically, we introduce a modular benchmarking framework that isolates continuous control stability from visual perception degradation across three dimensions: (1) training scenario variety, (2) generalization to unseen road geometries, and (3) closed-loop control degradation when replacing ideal ground truth with an onboard YOLOP perception pipeline, benchmarked alongside a tuned classical Pure Pursuit--PID baseline.

> **Comment 1.2:** Provide stronger justification and sensitivity analysis for the manually designed reward-function components and their weighting/scaling.

**Response:**

We have expanded Section 3.2.3 by adding a dedicated rationale subsection (*Physical Scaling and Reward Formulation Rationale*) explaining the scaling of each term:

* **Velocity objective ($\sigma = \SI{25}{km/h}$):** A minor speed error of $|\Delta v| = \SI{5}{km/h}$ retains $98.0\%$ of the Gaussian peak ($3.0 \cdot \exp(-25/1250) \approx 2.94$), an error of $1\sigma = \SI{25}{km/h}$ retains $60.7\%$ ($1.82$), and at $\pm 2\sigma$ ($|\Delta v| = \SI{50}{km/h}$) the Gaussian decays to $13.5\%$ ($0.41$). This is why the linear progression slope across $[0, \SI{120}{km/h}]$ and the $+1.0$ offset are included to preserve non-vanishing gradients from a standstill. We also corrected a typographical error in the speed-tolerance parameter (from $\SI{12}{km/h}$ to the actual $\sigma = \SI{25}{km/h}$ used in the codebase) for reproducibility.
* **Curve over-speeding penalty ($P_{\text{over}}$) & centering clamp:** An asymmetric Huber-style cost ($0.04 \cdot \Delta v^2$ for $\Delta v \le \SI{10}{km/h}$ and $4.0 + 0.6 \cdot (\Delta v - 10)$ for $\Delta v > \SI{10}{km/h}$) discourages dangerous cornering speeds and anticipatory pre-acceleration before curve exits while allowing safe deceleration. In addition, $R_{\text{positive}}$ uses $\big(\max(0.0,\, 1.0 - |\text{center\_distance}|)\big)^2$ (with $|\text{center\_distance}|$ in meters) so the quadratic factor never inverts at large lateral offsets, while $R_t$ applies $-P_{\text{stagnation}}$ when $v < \SI{1}{m/s}$ and triggers a $-20$ `done` termination on lane departure or $|\text{center\_distance}| > \SI{1.0}{\meter}$.
* **Steering smoothness & failure penalty:** The steering rate regularizer is capped at $50\%$ of the forward step reward to dampen actuator jitter without blocking progress, while the $-20$ termination penalty corresponds to roughly 4 to 10 steps of ideal driving (compared to typical completed episode returns of $+500$ to $+1500$).

> **Comment 1.3:**  Clarify the statistical analysis across the 48 training runs and 30 evaluation executions, including confidence intervals or significance testing where appropriate.

**Response:**

We clarified the exact sample sizes for each experimental phase in Section 3.4: $N = 24$ evaluation runs per controller per town in Phase 1 (12 converged checkpoints tested clockwise and anti-clockwise for each of the four DRL algorithms, plus $N = 24$ runs per town for the classical Pure Pursuit--PID baseline; e.g., $22/24$ route completion for TD3 in Town02), $N = 10$ runs per configuration per town in the Phase 1 ablation study, and $N = 30$ runs per controller per town ($90$ runs total per controller) in the Phase 2 perception-control comparison. In Section 4.1, we added non-parametric Kruskal-Wallis tests ($\text{df}=3$), Holm-Bonferroni Mann-Whitney $U$ tests with 95\% bootstrap CIs, and Fisher's exact tests at both episode and model levels. Across Tables 5, 7, and 8, we report both Route Completion and Strict Success rates with exact fractions `(successes/total)` alongside all-episode and completed-only (`[...]`) trajectory metrics so that failure frequencies and survivor bias are explicitly visible.

> **Comment 1.4:** Explain more rigorously how the "best agent" checkpoint selection may affect the fairness of comparisons among PPO, DDPG, TD3, and SAC.

**Response:**

In Section 3.3.6, we clarified that every algorithm's candidate checkpoints were evaluated deterministically every $10,000$ environment steps on the exact same fixed validation tracks strictly inside the training towns (Town01, Town03, Town04), saving the checkpoint with the highest average validation return without touching the unseen test circuits (Town02, Town06, Town10HD).

> **Comment 1.5:** Strengthen the training-variety ablation by reporting quantitative effects and statistical variability for each individual variety component.

**Response:**

Table 7 (Section 4.2) now reports $\text{Mean} \pm \text{SD}$ across all episodes (alongside completed-only `[...]` values), Route Completion and Strict Success rates, collision counts, and lane-invasion counts for every ablated setup. Section 4.2 also adds a dedicated paragraph (*Factor Interactions and Ablation Scope*) discussing the leave-one-out design and factor coupling between Initial Position Variety (A) and Abrupt Curve Exposure (D).

> **Comment 1.6:** Provide sufficient details of the YOLOP fine-tuning dataset generation, train/test separation, and preprocessing, and reconcile the 31.28% lane-line IoU with downstream driving performance.

**Response:**

We expanded Section 3.5 to cover both points in detail:

* **Dataset, split, and preprocessing:** All synthetic frames were captured in CARLA synchronous mode ($\Delta t = \SI{0.1}{s}$, $1280 \times 720$, $\text{FOV}_h = 110^\circ$, camera pose $x = \SI{0.3}{m}, y = \SI{0.0}{m}, z = \SI{2.5}{m}, \text{pitch} = -1.0^\circ$) under randomized dry-asphalt lighting, sun angles, cloudiness, and fog. The 4,000 fine-tuning frames from Town01, Town03, and Town04 were split 80\%/20\% (`random_state=42`) alongside real-world TuLane samples, while the 1,000 synthetic test images came exclusively from unseen Town02, Town06, and Town10HD (zero town or frame overlap). Images are letterbox-resized to $640 \times 384$ with ImageNet normalization and perspective/HSV/flip augmentations, and fine-tuned with Adam ($\text{lr}_0 = 5 \times 10^{-5}$, cosine decay, 3 warmup epochs, batch size 2) in two sequential phases with the Detection head and BatchNorm statistics frozen in `eval()` mode.
* **Lane-Line IoU vs. downstream control:** Because lane lines are only a few pixels wide, sub-pixel shifts incur heavy intersection penalties in Lane-Line IoU ($31.28\%$) even when line structure is preserved. Combined with our morphological post-processing (`LinesPost` closing, Zhang-Suen skeletonization, spur pruning, polynomial fitting, `DrivablePost` ego-lane fallback, and 10-row 1D linear interpolation), $95\%$ of frames yield horizontal waypoint errors under $20\text{ px}$ ($\SI{0.13}{\meter}$ to $\SI{0.22}{\meter}$ at near-field $Z = 3\text{--}5\text{ m}$).

> **Comment 1.7:** Avoid broad real-world deployment or sim-to-real claims because the validation remains entirely within CARLA simulation.

**Response:**

We moderated our wording throughout the Abstract, Section 1, Section 3.1 (clarifying that the ROS bridge emulates distributed software communication constraints prior to physical vehicle testing), and Conclusions, and added Section 4.4 (*Limitations and Scope*) explicitly stating that all closed-loop tests are conducted in obstacle-free CARLA simulation without physical vehicle deployment.

> **Comment 1.8:** Compare the proposed framework with relevant classical controllers and recent vision-based/DRL lane-following approaches to establish its practical significance, and add references specific to traffic problems (e.g., Deepika & Pandove, 2024).

**Response:**

In Section 2.4 (Table 1), we positioned our framework against recent DRL lane-following benchmarks, and in Section 2.2 we cited Deepika & Pandove (2024) on predictive modeling and trajectory risk management at complex junctions. In Section 3.3.8, we added a tuned Pure Pursuit--PID controller with integral anti-windup running on the exact same $10\text{ Hz}$ control loop, target speed planner, and actuator limits, tuned exclusively on the training towns before frozen evaluation on the unseen circuits ($N = 24$ runs/town in Phase 1; $N = 30$ runs/town in Phase 2, reading the exact same 2D image-plane waypoints via flat-ground homography). Quantitative results are reported in Table 5 and Table 8 and analyzed in Sections 4.1, 4.3, and 5: while Pure Pursuit--PID achieves $100.0\%$ strict success under ideal ground truth with zero training cost, SAC achieves $37\%$--$50\%$ lower P99 lateral deviation on unseen curved circuits (Town02 and Town06) and $26.1\%$ higher average speed in Town06 while operating directly on 2D image-plane waypoints, and `yolop_pid` degrades severely under live YOLOP perception in Phase 2 ($32.2\%$ route completion, $15.6\%$ strict success).

---

## Response to Reviewer #2

> **Comment 2.1:** Please add more details to the motivation, technical approach, results analysis, and comparative superiority over the state of the art. Also add the key results to the abstract and the conclusion, and consider the two suggested references.

**Response:**

We have expanded the motivation, technical methodology, and comparative analysis throughout the manuscript:

* **Motivation and SOTA positioning:** We added Table 1 (Section 2.4) positioning our benchmark against recent DRL lane-following studies across multi-seed rigor, scenario-diversity ablation, vision-versus-ground-truth isolation, and middleware constraints. We also incorporated the two suggested references (`Camera Coach`, IJCNN 2023; and `Amina`, *Neural Computing and Applications*, 2024) in Section 1 to contextualize the role of dataset diversity and multimodal deep learning benchmarks across broader domains.
* **Technical approach:** In Section 3.2.2, we added the mathematical formulation of the lookahead target speed planner ($v_{\text{goal}}^{\text{raw}}$) based on cumulative path curvature ($\Theta_{\text{cum}}$) and moving-average filtering, alongside the full YOLOP fine-tuning and morphological post-processing pipeline in Section 3.5.
* **Comparative results analysis:** In Sections 4.1 and 4.2, we deepened our analysis explaining why SAC's entropy-regularized exploration avoids policy collapse and outperforms DDPG, TD3, and PPO on sharp unseen curves, supported by multi-level statistical testing, actuation smoothness and speed-matched precision results (Table 6), and a tuned Pure Pursuit--PID baseline (Tables 5 and 8).
* **Abstract and Conclusions:** We updated both the Abstract and Section 5 to report the key quantitative results for all three research questions (RQ1, RQ2, and RQ3).

---

## Response to Reviewer #3

> **Comment 3.1:** The abstract reports peaks of 90 km/h without lane departures, whereas Table 8 shows SAC reaches 75.96 km/h with ground truth and 39.60 km/h with vision, with lane invasions in Town06.

**Response:**

Thank you for catching this discrepancy. We have revised the Abstract, Section 4.3, and Conclusions to report the exact figures accurately: the ground-truth baseline reaches up to $\SI{90}{km/h}$ on full circuits ($\SI{75.96}{km/h}$ on the pruned perception-evaluation routes) with zero lane departures, while the vision-based controller (`yolop_sac`) achieves a $97.8\%$ ($88/90$) route completion and strict success rate ($100.0\%$ in Town02 and Town10HD, and $93.3\%$ [$28/30$] in Town06) at peak speeds of $\SI{39.60}{km/h}$, averaging $0.022$ collisions and $0.044 \pm 0.30$ lane invasions per episode globally. In Town06, `yolop_sac` averages $\SI{17.66 \pm 5.77}{km/h}$ across all episodes ($[\SI{18.83 \pm 3.78}{km/h}]$ completed) and $\SI{0.520 \pm 1.265}{\meter}$ lateral deviation across all episodes ($[\SI{0.193 \pm 0.083}{\meter}]$ completed). Across all 90 intersection-filtered evaluation runs, global speed drops by $11.5\%$ across all episodes ($\SI{21.83 \pm 5.32}{km/h}$ vs. $\SI{24.66 \pm 5.63}{km/h}$) and $9.6\%$ across completed episodes ($\SI{22.30 \pm 4.35}{km/h}$), while global mean lateral deviation increases from $\SI{12.43 \pm 3.92}{cm}$ (`gt_sac`) to $\SI{17.46 \pm 7.01}{cm}$ on completed runs and $\SI{28.41 \pm 74.32}{cm}$ across all 90 episodes. We also replaced broad "high-speed" claims with "speed-adaptive" where appropriate.

> **Comment 3.2:** Clarify the discrepancy between Table 5 (55.46 km/h) and Table 8 (20.40 km/h) for ground-truth SAC in Town06, clarify checkpoint selection and unseen-town claims, clarify `yolop_sac` training observations and $v_{\text{goal}}$, add a classical baseline, and strengthen the statistical, smoothness, and ablation analyses.

**Response:**

We resolved every one of these points in the revised manuscript:

1. **Route differences between Tables 5 and 8:** As explained in Sections 3.4 and 4.3, Phase 1 (Table 5) evaluated full town circuits including long straight highway segments. In Phase 2 (Table 8), unmarked intersections were excluded because a single front-facing camera cannot infer lane markings across open crossroads. Removing these intersections leaves shorter, curvier road segments, which naturally lowers average speeds across both `gt_sac` and `yolop_sac` while ensuring a fair comparison on identical routes.
2. **Unbiased checkpoint selection & unseen-town wording:** Section 3.3.6 confirms that best checkpoints were selected deterministically every $10,000$ steps on validation tracks strictly inside the training towns (Town01, Town03, Town04), keeping Town02, Town06, and Town10HD isolated for testing. We also replaced "out-of-distribution environments" with "unseen test circuits" and explicitly scoped road-archetype generalization in Section 4.4 (*Limitations and Scope*).
3. **Training observations for `yolop_sac` and $v_{\text{goal}}$ definition:** In Sections 1 and 3.2, we clarified that `yolop_sac` was trained online using live 2D waypoints predicted by our fine-tuned YOLOP model, while CARLA ground truth was used solely in the reward function ("Perfect Teacher" supervision). Section 3.2.2 (Equations 1--3) now explicitly defines $v_{\text{goal}}$ from cumulative waypoint curvature ($\Theta_{\text{cum}}$), lateral offset, and 10-step moving-average smoothing.
4. **Classical Pure Pursuit--PID baseline:** Added in Section 3.3.8 and evaluated in both Phase 1 (Table 5) and Phase 2 (Table 8), demonstrating that fixed-gain geometric control matches SAC under ideal ground truth but collapses under live YOLOP perception ($32.2\%$ route completion, $15.6\%$ strict success).
5. **Statistical rigor, completion metrics, and speed-matched smoothness:** Section 4.1 adds Kruskal-Wallis tests ($\text{df}=3$) at both the episode level ($N = 24$ per town, $72$ pooled) and independent model level ($N_{\text{models}} = 12$ per algorithm pairing CW/CCW runs), alongside Holm-Bonferroni Mann-Whitney $U$ tests with 95\% bootstrap CIs and Fisher's exact tests. Route Completion vs. Strict Success and all-episode alongside completed-only (`[...]`) metrics are standardized across Tables 5, 7, and 8. Table 6 (`tab:smoothness_speed_matched`) and Section 4.1.1 quantify pooled actuation smoothness (SAC achieves the lowest RMS steer rate at $0.0259 \pm 0.0126$) and speed-matched lateral error across four velocity bins (in $[50\text{--}70]\text{ km/h}$, SAC logs $48,036$ steps at $0.069 \pm 0.063\text{ m}$ error).
6. **Ablation interpretation:** Section 4.2 and Section 5 now state that Initial Position Variety (Feature A) and Abrupt Curve Exposure (Feature D) have the largest impact on reliability while targeting distinct failure modes (lane drift/off-center recovery vs. sharp 90-degree curve survival), and discuss factor interactions explicitly.

---

## Response to Reviewer #4

> **Comment 4.1:** The manuscript is well-executed. The main limitation is that validation is restricted to simulation environments without dynamic traffic or real-world experiments.

**Response:**

Thank you for your positive feedback. We have added a dedicated Section 4.4 (*Limitations and Scope*) and explicitly stated these boundaries in Section 1 and Section 5, framing our simulation benchmark as a controlled baseline prior to multi-agent traffic and physical vehicle deployment. To support reproducibility, we have published our source code on GitHub (`https://github.com/RoboticsLabURJC/2020-phd-ruben-lucas`) and our evaluation logs, latency records, and trained model checkpoints on Hugging Face (`https://huggingface.co/datasets/roboticslaburjc/cav_followlane_benchmark` and `https://huggingface.co/roboticslaburjc/cav_followlane_benchmark/`).

---

## Response to Reviewer #5

> **Comment 5.1:** Reconcile the numerical contradictions, address the validation-test overlap in checkpoint selection, clarify the Phase 2 training-versus-inference pipeline, add a classical baseline and standard deviations in tables, explain the TuLane Global mIoU drop, fix the YOLOPv2 naming inconsistency, clean up figure titles, and release code/weights.

**Response:**

We have addressed every one of these points:

* **Numerical consistency & Phase 2 pipeline:** All Abstract, Section 4.3, Table 5, Table 8, and Conclusions numbers are now fully synchronized, explaining the route pruning between Table 5 and Table 8 and clarifying that `yolop_sac` was trained online on live YOLOP waypoints with ground-truth reward supervision (see Response to Comments 3.1 and 3.2).
* **Unbiased checkpoint selection & convergence units:** Section 3.3.6 confirms that checkpoints were selected deterministically every $10,000$ steps on validation tracks strictly inside the training towns (Town01, Town03, Town04). Table 2 now uses consistent **Episodes** units, and Section 3.3.7 reconciles episode counts with the 10,000-step validation interval ($2,500$ episodes $\approx 0.75\text{--}1.0 \times 10^6$ steps).
* **Classical baseline & variability measures:** Added the tuned Pure Pursuit--PID baseline in Section 3.3.8, Table 5, and Table 8, and reported $\text{Mean} \pm \text{SD}$ across all result tables (Tables 5, 6, 7, and 8).
* **TuLane Global mIoU artifact corrected:** Thank you for flagging the earlier TuLane Global mIoU drop ($34.72\%$ to $29.18\%$). Inspecting our evaluation script revealed that this drop was a metric artifact: Global mIoU is computed as an unweighted 3-class mean (background, drivable area, lane lines), and because TuLane provides lane-line annotations only (no drivable-area ground truth), passing an all-zero dummy drivable-area ground-truth mask penalized every predicted road pixel as a background false negative, so the more complete road segmentation of the fine-tuned model artificially lowered Background IoU. We have corrected Table 3 to mark TuLane Global mIoU as `—` (with an explanatory footnote) and updated Section 3.5 to report the valid real-world Lane Line IoU gain of $+8.20\%$ ($30.72\%$ to $38.92\%$).
* **Consistent terminology, clean figures, and public release:** We standardized the naming to `YOLOP` throughout Table 4 and the main text, removed auto-generated plot titles from the histogram figure files (`combined_Town02_Opt_speeds.png` and `combined_Town02_Opt_position_deviations_with_sign.png`), and released all code (`https://github.com/RoboticsLabURJC/2020-phd-ruben-lucas`) and logs/checkpoints (`https://huggingface.co/datasets/roboticslaburjc/cav_followlane_benchmark` and `https://huggingface.co/roboticslaburjc/cav_followlane_benchmark/`).

---

## Response to Reviewer #6

> **Comment 6.1:** Explain why lane-line IoU improves while overall mIoU decreases after YOLOP fine-tuning.

**Response:**

Thank you for catching this. Auditing our segmentation evaluation script revealed that the earlier TuLane Global mIoU drop ($34.72\%$ to $29.18\%$) was an evaluation artifact rather than a real-world regression. Global mIoU is computed as an unweighted 3-class mean (background, drivable area, lane lines), and because TuLane lacks drivable-area ground truth, the script passed an all-zero dummy drivable-area mask. As a result, the fine-tuned model's more complete road-surface segmentation was penalized as false negatives against the background class, artificially pulling down 3-class mIoU even though real-world Lane Line IoU improved by $+8.20\%$ ($30.72\%$ to $38.92\%$). We have corrected Table 3 to report `—` for TuLane Global mIoU (with a footnote defining 3-class Global mIoU) and updated Section 3.5 accordingly.

> **Comment 6.2:** Resolve inconsistencies between the abstract, experimental tables, and reported performance claims.

**Response:**

All quantitative claims across the Abstract, Section 4.1, Section 4.3, Tables 5--8, and Section 5 have been audited and synchronized (see Response to Comment 3.1).

> **Comment 6.3:** Provide complete statistical test results, including sample sizes, p-values, and variability measures.

**Response:**

Section 4.1 now reports exact sample sizes ($N = 24$/town, $72$ pooled per DRL algorithm; $N_{\text{models}} = 12$ independent checkpoints), Kruskal-Wallis $H$, $\text{df}$, $p$, and $\epsilon^2$, Holm-Bonferroni Mann-Whitney $U$ tests with 95\% bootstrap CIs, and Fisher's exact tests, alongside $\text{Mean} \pm \text{SD}$ in all result tables (Tables 5, 6, 7, and 8).

> **Comment 6.4:** Justify the hyperparameters and training budgets used for comparing the four algorithms.

**Response:**

Sections 3.3.1--3.3.5 document the shared 5-layer MLP architecture, Adam learning rate, $\gamma = 0.90$, identical 72-hour maximum wall-clock budget, native Stable-Baselines3 update mechanics (`train_freq=1`, `gradient_steps=1`, replay buffer $10^6$, minibatch $256$ for off-policy agents vs. 10 epochs / batch size $1024$ for PPO), and preliminary tuning sweeps conducted strictly on the training towns.

> **Comment 6.5:** Clarify the number of training runs, random seeds, evaluation episodes, and checkpoint-selection criteria.

**Response:**

Section 3.3.6 specifies the 4 fixed seeds (`1, 42, 888, 1234`), 3 independent runs per seed ($48$ total baseline runs), and deterministic checkpoint selection every $10,000$ steps on training-town validation routes. Section 3.4 explicitly lists evaluation episode counts for every phase ($N = 24$/town in Phase 1, $N = 10$/town in the ablation, $N = 30$/town in Phase 2).

> **Comment 6.6:** Evaluate robustness under challenging conditions, such as missing lane markings, illumination changes, and severe perception errors.

**Response:**

Section 3.3 and Section 3.5 document the randomized daytime-to-sunset lighting, cast shadows, cloudiness ($[0, 100]\%$), and fog conditions used during training and YOLOP fine-tuning, as well as explicit missing-point (`-1`) encoding and the `DrivablePost` ego-lane connected-component fallback when lane markings are absent. Section 3.5 (Equations 7--8) translates the $20$-pixel waypoint error into physical lateral error ($\SI{0.13}{\meter}$--$\SI{0.22}{\meter}$ at near-field $Z = 3\text{--}5\text{ m}$), and Section 4.4 (*Limitations and Scope*) candidly defines the boundaries regarding unmarked junctions and severe night or heavy-rain occlusions.

> **Comment 6.7:** Validate the reported effects of training-scenario diversity through experiments across multiple random seeds as ablation study.

**Response:**

Each ablated configuration in Table 7 was evaluated across $N = 10$ independent runs per unseen town ($30$ runs per setup across 3 towns) with full $\text{Mean} \pm \text{SD}$ and exact completion fractions reported. In Section 4.2 (*Factor Interactions and Ablation Scope*), we explicitly acknowledge that our leave-one-out ablation captures primary main effects while running a full multi-seed $2^5$ factorial ablation grid across synchronous CARLA remains computationally prohibitive and is left for future work. We also refined our conclusions to show that Initial Position Variety (Feature A) and Abrupt Curve Exposure (Feature D) have the largest impact on reliability while addressing distinct failure modes.

> **Comment 6.8:** Clarify YOLOP model versions, inference configurations, filtering procedures, and their interactions with the control system.

**Response:**

We standardized naming to `YOLOP` throughout the manuscript and expanded Section 3.5 to document the exact preprocessing ($640 \times 384$ letterbox, ImageNet normalization), two-phase Adam fine-tuning with frozen Detection/BatchNorm statistics, morphological post-processing (`LinesPost` closing, Zhang-Suen skeletonization, spur pruning, polynomial fitting; `DrivablePost` closing fallback; 10-row linear interpolation), and how 3-frame observation stacking ($\mathbf{s}_t \in \mathbb{R}^{75}$) interacts with the SAC controller to dampen frame-to-frame perception jitter.

---

## Response to Reviewer #7

> **Comment 7.1 (Major Comment 1):** Reconcile experimental design and sample size descriptions across Sections 3.3.6, 3.4, and 4.1.

**Response:**

Section 3.4 now provides an explicit itemized breakdown of $N$ for every phase: $N = 24$ runs per controller per town in Phase 1 (12 converged checkpoints $\times$ 2 directions for each DRL policy, plus $N = 24$ for PID), $N = 10$ runs per configuration per town in the ablation study, and $N = 30$ runs per controller per town ($90$ total) in Phase 2. All numbers match Tables 5, 6, 7, and 8.

> **Comment 7.2 (Major Comment 2):** Provide complete statistical analysis (test statistics, df, sample sizes, p-values, effect sizes, post-hoc tests, CIs) and address survivorship bias.

**Response:**

Please see our detailed response to Comment 1.3 and Comment 3.2 (item 5): Section 4.1 now reports complete episode-level and model-level Kruskal-Wallis tests ($H$, $\text{df} = 3$, $p$, $\epsilon^2$), Holm-Bonferroni Mann-Whitney $U$ tests with 95\% bootstrap CIs, and Fisher's exact tests. All result tables report both Route Completion and Strict Success alongside all-episode and completed-only (`[...]`) trajectory metrics to eliminate survivorship bias.

> **Comment 7.3 (Major Comment 3):** Clarify how comparable training budgets, environment interactions, gradient updates, hyperparameter tuning, and computational resources were ensured across PPO, DDPG, TD3, and SAC.

**Response:**

In Sections 3.3.1--3.3.6, we documented the fairness controls across all 48 baseline training runs:

* **Shared architecture and wall-clock budget:** All algorithms used identical 5-layer MLPs ($128$ units per layer, ReLU), Adam learning rates ($3 \times 10^{-4}$), discount factor ($\gamma = 0.90$), state normalization, synchronous CARLA step ($\Delta t = \SI{0.1}{s}$), and a unified maximum training budget of $\SI{72}{hours}$ per run on identical workstation hardware.
* **Native update dynamics:** We preserved Stable-Baselines3's standard update mechanics for each paradigm: one gradient update per environment step (`train_freq=1`, `gradient_steps=1` after `learning_starts=100`) with a replay buffer capacity of $1 \times 10^6$ transitions and minibatch size of $256$ for all off-policy algorithms (DDPG, TD3, SAC), compared to rollout batch updates ($10$ epochs per rollout, minibatch size $1024$) for on-policy PPO.
* **Unbiased tuning and model selection:** Hyperparameters were tuned via identical preliminary sweeps exclusively on the training towns, and best checkpoints were chosen deterministically on internal training-town validation routes.

> **Comment 7.4 (Major Comment 4):** Explain the TuLane Global mIoU decrease (34.72% to 29.18%) and qualify real-world perception claims.

**Response:**

Please see our response to Comment 6.1: auditing our evaluation script revealed that the earlier TuLane Global mIoU decrease ($34.72\%$ to $29.18\%$) was caused by scoring predicted drivable-area pixels against an all-zero dummy ground-truth mask on TuLane (which lacks drivable-area labels). We have corrected Table 3 to mark TuLane Global mIoU as `—` with an explanatory footnote defining 3-class Global mIoU, retained the valid real-world Lane Line IoU improvement ($+8.20\%$, from $30.72\%$ to $38.92\%$), and qualified our real-world claims to offline perception validation alongside closed-loop CARLA simulation.

> **Comment 7.5 (Major Comments 5 & 7):** Translate the 20-pixel waypoint error into physical lateral displacement and clarify the real-time latency pipeline.

**Response:**

In Section 3.5 (Equations 7 and 8), we added the pinhole geometric conversion showing near-field lateral errors of $\SI{0.13}{\meter}$ to $\SI{0.22}{\meter}$ ($Z = 3\text{--}5\text{ m}$) and far-field errors of $\SI{0.67}{\meter}$ to $\SI{0.89}{\meter}$ ($Z = 15\text{--}20\text{ m}$). We also optimized the evaluation pipeline and updated Table 4 with full latency percentiles measured across $N = 395$ frames, reducing total average cycle latency to $\SI{58.84}{ms}$ (median: $\SI{51.03}{ms}$, P95: $\SI{93.23}{ms}$, P99: $\SI{108.39}{ms}$), including ROS communication and state normalization overhead of $\SI{2.41}{ms}$, confirming real-time execution within our $\SI{100}{ms}$ control time step through the 95th percentile. Specifically, we implemented three profiling-driven optimizations:

* **Eliminated per-frame GPU cache flushes:** Removed unnecessary GPU memory clearing on every step to prevent synchronization stalls.
* **Disabled evaluation-mode debug overhead:** Skipped per-frame debug overlays, intermediate image copies, and non-essential ground-truth error queries during evaluation.
* **Localized lane-component extraction:** Restricted lane-segment searches to each component's local region rather than repeatedly scanning the full image, cutting coordinate extraction mean latency from $\SI{45.9}{ms}$ to $\SI{15.00}{ms}$.

> **Comment 7.6 (Major Comment 6):** Clarify the number of independent runs, statistical reliability, and potential interactions between scenario-design factors in the ablation study.

**Response:**

We clarified the exact run counts and denominators ($N = 10$ per configuration per town) in Section 3.4 and directly inside Table 7 (Section 4.2). We also added a dedicated paragraph (*Factor Interactions and Ablation Scope*) in Section 4.2 discussing how our leave-one-out design captures primary main effects while acknowledging multi-factor interactions, such as the coupling between Initial Position Variety (A) and Abrupt Curve Exposure (D) when starting near sharp corners, which are left for future factorial exploration due to simulation cost.

> **Comment 7.7 (Major Comment 8):** Clarify ground-truth versus vision-based training and evaluation procedures and discuss the observed degradation.

**Response:**

Sections 1, 3.2, and 4.3 now explicitly distinguish Phase 1 (ground-truth training and evaluation) from Phase 2 (`yolop_sac` trained online on live YOLOP 2D waypoints with ground-truth reward supervision, compared against `gt_sac`, `gt_pid`, and `yolop_pid` on identical intersection-free routes), and quantify both the speed reduction and lateral-deviation increase across all 90 episodes.

> **Comment 7.8 (Major Comment 9):** Justify the reward-function coefficients, discuss how the reward formulation may influence algorithm ranking, and moderate real-world deployment claims.

**Response:**

In addition to the reward-scaling rationale in Section 3.2.3, we added a discussion in Section 4.1 explaining how the multiplicative lateral centering factor $(1 - |\text{center\_distance}|)^2$ and the asymmetric Huber curve penalty ($P_{\text{over}}$) penalize aggressive corner-cutting in deterministic policies (DDPG, TD3) while favoring the smoother, entropy-regularized speed adaptation of SAC. We also moderated our hardware claims in Section 3.1 and added Section 4.4 (*Limitations and Scope*).

> **Comment 7.9 (Major Comment 10):** Release implementation, CARLA configurations, seeds, checkpoints, YOLOP weights, and evaluation scripts in a public repository.

**Response:**

We updated the *Availability of Data and Materials* and *Code Availability* declarations to point to our public repositories: source code, training configurations, CARLA routes, random seeds, Pure Pursuit--PID controller, and analysis scripts are available at `https://github.com/RoboticsLabURJC/2020-phd-ruben-lucas`, and evaluation logs, latency records, trained DRL checkpoints, and fine-tuned YOLOP weights are hosted on Hugging Face at `https://huggingface.co/datasets/roboticslaburjc/cav_followlane_benchmark` and `https://huggingface.co/roboticslaburjc/cav_followlane_benchmark/`.

> **Comment 7.10 (Minor Comments 11 & 12):** Clarify convergence steps in Table 2 relative to Figure 4, and distinguish the 90 km/h ground-truth peak from the 39.60 km/h vision-based peak.

**Response:**

Section 3.3.7 now defines `Convergence Episodes` in Table 2 as the episode at which deterministic training-town validation return reaches and remains within 95\% of its asymptotic plateau in Figure 4, reconciling 2,500 episodes with $0.75\text{--}1.0 \times 10^6$ environment steps (75--100 validation intervals). The Abstract, Section 4.3, and Conclusions clearly separate the $\SI{90}{km/h}$ full-circuit ground-truth target ($\SI{75.96}{km/h}$ on pruned routes) from the $\SI{39.60}{km/h}$ vision-based peak.

> **Comment 7.11 (Minor Comment 13):** Improve the explanation of the segmentation, latency, and evaluation tables, including exact counts and denominators alongside reported percentages.

**Response:**

We added exact success-to-total fractions `(successes/total)` next to all percentage rates in the algorithm benchmark (Table 5), scenario ablation (Table 7, including `20.0% (2/10)` for Setup 4 in Town02), and perception comparison (Table 8) tables, expanded the Section 3.5 discussion of Table 3's CARLA and TuLane segmentation results, and expanded Table 4 (Section 3.5) to report Mean, Median, P95, and P99 latencies across $N = 395$ evaluated frames.

> **Comment 7.12 (Minor Comment 14):** Strengthen the identification of the research gap and clarify the contribution relative to existing continuous-control studies.

**Response:**

We condensed the opening motivation in Section 1 to focus directly on modular continuous control under perception uncertainty, and added Table 1 (Section 2.4) comparing our study against recent DRL lane-following benchmarks across multi-seed rigor, scenario-diversity ablation, vision-versus-ground-truth isolation, and classical PID comparison.

> **Comment 7.13 (Minor Comment 15):** Clarify the observation dimensions, coordinate normalization, waypoint-buffer representation, reward components and units, and exploration strategies used by each algorithm.

**Response:**

We updated Section 3.2.2 to explicitly specify the observation dimensions, normalization, and temporal stacking across phases:

* **Normalized Single-Frame Observation ($\mathbf{o}_t \in \mathbb{R}^{25}$):** Each frame concatenates $20$ normalized 2D pixel coordinates ($[u_0, \dots, u_9, v_0, \dots, v_9]$ divided by camera resolution), $3$ normalized kinematic variables ($\theta_{\text{steer}} \in [-1, 1]$, $v / v_{\text{base}}$, and $v_{\text{goal}} / v_{\text{base}}$), and $2$ previous control actions ($\mathbf{a}_{t-1}$).
* **Frame-Stacking Representation:** Phase 1 uses single-frame noise-free observations ($\mathbf{s}_t \in \mathbb{R}^{25}$), whereas Phase 2 (`gt_sac` vs. `yolop_sac`) stacks the last $3$ consecutive observation frames ($\mathbf{s}_t = [\mathbf{o}_{t-2}, \mathbf{o}_{t-1}, \mathbf{o}_t] \in \mathbb{R}^{75}$, initialized at $t=0$ via Stable-Baselines3's zero-padded history buffer $[\mathbf{0}, \mathbf{0}, \mathbf{o}_0]$) to dampen frame-to-frame visual perception jitter while maintaining an identical input structure across both conditions.
* **Reward Units & Exploration:** Reward component units and scaling (including $|\text{center\_distance}|$ in meters, the $\max(0.0, 1.0 - |\text{center\_distance}|)^2$ clamp, and $|\text{center\_distance}| > \SI{1.0}{\meter}$ termination) are detailed in Section 3.2.3, and algorithm-specific exploration strategies are documented in Sections 3.3.2--3.3.5.

---

We again thank the Editor and all Reviewers for their valuable time and insights.

Regards,
Rubén Lucas Zaragoza
