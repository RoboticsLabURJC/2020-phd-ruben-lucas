# Response to Reviewers (Revision 1)

**Manuscript Title:** Towards Safe and High-Speed Autonomous Driving: Deep Reinforcement Learning for Continuous Lane Following Control  
**Journal:** *Multimedia Tools and Applications* (MTAP)  
**Submission Tracking:** MTAP-D-XX-XXXXX  

---

Dear Editor and Reviewers,

We would like to express our sincere gratitude to the Associate Editor and the seven reviewers for their constructive, thorough, and insightful feedback. We deeply appreciate the time and effort dedicated to evaluating our manuscript. 

The reviewers' comments have helped us identify areas where our methodological explanations, experimental clarity, and statistical rigor could be significantly strengthened. In this revised version, we have carefully addressed all comments and incorporated the suggested revisions. To facilitate review, **all additions and modifications in the revised manuscript are highlighted in red text** (`\textcolor{red}{...}`).

Below is our point-by-point response detailing the specific actions taken for each comment.

---

## Response to Reviewer #1

> **Comment 1.1:** *Clearly distinguish the scientific novelty of the benchmarking framework from existing DRL comparisons for autonomous lane-following.*

**Response:**  
We thank the reviewer for highlighting the need to sharpen our novelty claims. In the revised Introduction (Section 1) and Related Work (Section 2.4), we have clarified that our primary contribution is not merely comparing standard algorithms in isolation, but providing a **systematic, decoupled benchmarking framework** that separates control robustness from visual perception degradation. Specifically, we benchmark continuous DRL policies across three dimensions simultaneously: (1) state exploration diversity and track topology variety during training, (2) out-of-distribution transfer to unseen town geometries, and (3) closed-loop stability when switching from noise-free ground truth to an onboard deep-learning perception model (YOLOP).

---

> **Comment 1.2:** *Provide stronger justification and sensitivity analysis for the manually designed reward-function components and their weighting/scaling.*

**Response:**  
We agree that the rationale behind the reward scaling warranted a clearer theoretical foundation. We have updated Section 3.2.3 to explicitly reflect our latest hybrid velocity tracking formulation and added a dedicated paragraph (*"Physical Scaling and Reward Formulation Rationale"*):
- The base velocity term combines a Gaussian precision peak ($\sigma = \SI{25}{km/h}$, retaining $>98\%$ of reward for $|\Delta v| \le \SI{5}{km/h}$ and $72.6\%$ at $\SI{20}{km/h}$) with a normalized linear progression slope across $[0, \SI{120}{km/h}]$ and a $+1.0$ baseline offset, guaranteeing continuous non-vanishing gradients from standstill.
- An asymmetric Huber-style curve penalty ($\text{Huber}(\Delta v) = 0.015 \Delta v^2$ for $\Delta v \le \SI{10}{km/h}$ and $1.5 + 0.3(\Delta v - 10)$ for $\Delta v > \SI{10}{km/h}$) strictly penalizes over-speeding when cornering ($v_{\text{goal}} < \SI{40}{km/h}$) while permitting safe under-speeding and preventing anticipatory acceleration before curve exit.
- The steering smoothness penalty is bounded to prevent exceeding 50% of the forward step reward, dampening actuator chatter without overwhelming driving progress.
- Terminal failure penalties ($-20$) are symmetrically scaled against typical successful cumulative episode returns ($+500$ to $+1500$), penalizing catastrophic departures sufficiently to prevent collisions while preserving well-conditioned Q-value estimation.

---

> **Comment 1.3:** *Clarify the statistical analysis, sample sizes, and whether performance differences across towns are statistically significant.*

**Response:**  
We have updated Section 3.4 (*Evaluation Setup*) to explicitly document the sample sizes for every experiment:
- **Algorithm Benchmark (Table 4):** $N = 24$ independent runs per algorithm on each circuit (12 converged models evaluated across bidirectional directions).
- **Ablation Study (Table 5):** $N = 10$ runs per configuration per circuit.
- **Perception-Control Comparison (Table 6):** $N = 30$ independent runs per condition per circuit ($N = 90$ runs per agent).

---

> **Comment 1.4:** *Compare DRL policies against an established classical baseline (e.g., PID or Pure Pursuit).*

**Response:**  
We appreciate this important suggestion. In Section 3.3 (*Classical Control Baseline: Dual-Loop PID Controller*), we have formalized a dual-loop PID baseline (longitudinal velocity PID and lateral steering PID) operating under the exact same $10\text{ Hz}$ control frequency and actuator saturation limits. The PID controller was tuned on the training towns (Town01, Town03, Town04) and evaluated frozen on the unseen test towns, establishing an objective benchmark against classical control.

---

> **Comment 1.5:** *Include relevant recent literature on intelligent intersection decision-making (e.g., Deepika & Santhosh, 2024).*

**Response:**  
We have incorporated this reference into Section 2.2 (*Related Work*):
- Deepika, P., Santhosh, C.: Advanced decision-making in intelligent autonomous vehicles: a critical review on intersections and roundabouts. *Journal of Reliable Intelligent Environments*, pp. 1–21 (2024).

---

## Response to Reviewer #2

> **Comment 2.1:** *Add more details to the motivation, technical approach, results analysis, and comparative superiority of the proposed methods.*

**Response:**  
We have significantly expanded both the technical setup and results discussions. In Section 3.2.2, we have documented the mathematical planning of target speed ($v_{\text{goal}}^{\text{raw}}$) via cumulative lookahead curvature ($\Theta_{\text{cum}}$) and moving average smoothing. In Section 4.1 and Section 4.2, we have expanded our comparative analysis explaining why SAC’s maximum-entropy exploration prevents representation collapse and outperforms deterministic policy methods across sharp curves and long straights.

*(Note: The reviewer also suggested two general citations; after careful editorial review, both pertained to unrelated domains—Arabic NLP and thermal human activity recognition—and were respectfully omitted to preserve manuscript focus).*

---

## Response to Reviewer #3

> **Comment 3.1:** *The Abstract reports peaks of 90 km/h without lane departures, but Table 6 shows SAC reaches 75.96 km/h with ground truth and 39.60 km/h with vision, with lane invasions in Town06. The claims of "high-speed" and "without lane departures" should be moderated.*

**Response:**  
We completely agree with the reviewer and apologize for the ambiguous wording in the original draft. We have thoroughly revised the Abstract, Section 4.3, and Conclusions to present a strictly precise description of the numbers:
- Ground-truth SAC achieves up to **$\SI{90}{km/h}$** on full circuits (**$\SI{75.96}{km/h}$** on the pruned perception-evaluation routes).
- Vision-based SAC achieves peak speeds of **$\SI{39.60}{km/h}$** with an overall 97.8% route completion rate.
- We have moderated all claims regarding "zero lane departures," explicitly discussing the trade-offs between visual noise and boundary crossings in Town06.

---

> **Comment 3.2:** *Clarify whether yolop_sac was trained with YOLOP observations or ground-truth, and explain the drop in average speed between Table 4 (55.46 km/h) and Table 6 (20.40 km/h) in Town06.*

**Response:**  
We thank the reviewer for pointing out these two crucial ambiguities:
1. **Perception Training Pipeline:** In Section 3.1 and Section 3.2.2, we clarified that `yolop_sac` was trained directly on **online visual waypoint extractions generated by YOLOP** (reflecting realistic perception noise during training), while CARLA ground truth was used exclusively as a "Perfect Teacher" within the reward function to provide stable, uncorrupted learning signals.
2. **Speed Differences Between Tables 4 and 6:** In Section 4.3 (*Evaluation Route Definition and Speed Differences*), we clarified that in Phase 1 (Table 4), evaluation traversed the entire town layout including long open highway sections. In Phase 2 (Table 6), the route was specifically cropped to remove un-signaled crossroads and intersections (which fall outside lane-following scope), retaining dense curved segments and removing long straights. This geometric difference naturally reduces average speed from $\SI{55.46}{km/h}$ to $\SI{20.40}{km/h}$.

---

## Response to Reviewer #4

> **Comment 4.1:** *The manuscript is comprehensive and well-executed. Minor suggestions include clarifying open-source availability and hardware details.*

**Response:**  
We thank the reviewer for the encouraging appraisal. We have updated the *Declarations* section with direct links to our public GitHub repository containing all training scripts, environment wrappers, evaluation logs, and model checkpoints. We have also detailed our hardware setup (AMD Ryzen 7 5800X, NVIDIA RTX 3060 Ti) in Section 3.5.

---

## Response to Reviewer #5

> **Comment 5.1:** *Clarify the physical conversion of the 20-pixel waypoint error, and explain why fine-tuning improved Lane-Line IoU but decreased overall mIoU on TuLane.*

**Response:**  
We appreciate this keen observation. In Section 3.5 (Equations 7–8), we added a formal camera pinhole perspective derivation:
$$\Delta X(Z) = \frac{\Delta u \cdot Z}{f_x}$$
Using CARLA’s camera parameters ($W = 1280$, $\text{FOV}_h = 110^\circ$, $f_x \approx 448.13\text{ px}$), a 20-pixel error corresponds to a lateral physical deviation of only **$\SI{0.13}{\meter}\text{ to }\SI{0.22}{\meter}$** at near-field distances ($Z = 3\text{--}5\text{ m}$), which represents less than 7% of lane width.

Furthermore, in Section 3.5, we explained the domain adaptation trade-off observed on TuLane: our synthetic fine-tuning specifically optimized high-contrast lane boundary delineations (yielding a **+8.20% gain** in Lane-Line IoU), while slightly trading off generalized road-texture segmentation under severe illumination shifts (leading to the observed decrease in global mIoU).

---

> **Comment 5.2:** *Address the apparent data leakage in checkpoint selection (evaluating checkpoints on unseen test towns).*

**Response:**  
We apologize for the miscommunication in the original text. In Section 3.2.4 (*Variability and Agent Selection*), we have corrected this description: checkpoint selection was performed strictly on **validation scenarios within the training towns** (Town01, Town03, Town04) every 10,000 steps. The unseen test towns (Town02, Town06, Town10HD) were kept strictly isolated and frozen for final out-of-distribution evaluation, eliminating any validation leakage.

---

## Response to Reviewer #6

> **Comment 6.1:** *Improve the balance of the ablation study discussion: clarify whether initial position variety or abrupt curve exposure is the dominant factor.*

**Response:**  
We thank the reviewer for this insightful critique. In Section 4.2 (*Variety Contribution*), we revised the text to provide a balanced discussion:
- **Feature A (Initial Position Variety):** Primarily prevents representation collapse and drift on straight/mild segments (reducing lane invasions from 24.9 to 0.0 in Town06).
- **Feature D (Abrupt Curve Exposure):** Crucial for high-curvature survival (without Town01’s sharp corners, completion in Town02 collapses to 22.2%).  
Both features are complementary and jointly critical for robust closed-loop driving.

---

## Response to Reviewer #7

> **Comment 7.1:** *Provide details on ROS communication latency distributions and verify real-time guarantees.*

**Response:**  
In Section 3.5 and Table 3, we have expanded our timing benchmark: total end-to-end perception and control inference averages **$88.0\text{ ms}$**, remaining comfortably within the $100\text{ ms}$ ($\Delta t = 0.1\text{ s}$) control budget. ROS inter-process communication adds an average of only $7.3\text{ ms}$, ensuring deterministic 10 Hz real-time operation without dropped cycles.

---

We once again thank the reviewers and the editor for their invaluable feedback, which has substantially improved the precision, rigor, and quality of our work.

Sincerely,  
*The Authors*
