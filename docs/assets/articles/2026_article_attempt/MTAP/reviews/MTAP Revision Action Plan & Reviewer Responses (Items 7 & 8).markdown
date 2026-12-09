# MTAP Revision Action Plan & Reviewer Response Guide (Items 7 & 8)
**Manuscript:** *Continuous Control for Vision-Based Lane Following: Benchmarking Deep Reinforcement Learning Algorithms* (`MTAP-D-26-04375`)

---

## Issue #7: Ablation Study Interpretation (Section 4.2) & Reward Weight Justification (Section 3.2.3)

### 1. Nuanced Interpretation of the Variety Ablation Study (Table 5)
- **What the data actually shows:**
  - Removing **Initial Position Variety (Feature A, Training Setup 1)** collapses Town02 success (`30.0%`, `0.800` collisions), lowers Town10HD success (`60.0%`, `0.600` collisions), and causes severe lane-keeping instability in Town06 (`24.900` average lane invasions despite `100.0%` completion).
  - Removing **Abrupt Curve Exposure (Feature D, Training Setup 4)** causes the steepest drop in **collision-free completion** across both Town02 (`22.2%`, `0.778` collisions) and Town06 (`20.0%`, `0.900` collisions).
  - Meanwhile, removing **Dynamic Friction Variations (Feature B, Setup 2)** or **Weather/Illumination Variations (Feature E, Setup 5)** yields higher average speeds on certain circuits (`44.14 km/h` and `45.32 km/h` in Town02 vs. `32.89 km/h` for full variety), reflecting a classic **conservatism vs. speed trade-off**: policies trained under adverse friction and lighting adopt safer speed margins on unseen turns, whereas policies trained only in nominal conditions drive faster at the cost of higher collision/invasion risk under domain shifts.
- **How to revise the text:** Soften the claim that Feature A is *"unequivocally the single most critical feature"* and instead conclude that **Feature A (initial state diversity)** and **Feature D (abrupt curve exposure)** are jointly the two primary drivers of generalization—with Feature A governing recovery from off-center spawns and Feature D governing high-curvature turn survival—while Features B and E act as regularizers that trade slightly lower nominal speed for robustness across friction and lighting variations.

### 2. Principled Justification of Reward Function Weights (Section 3.2.3)
Using the exact equations in Section 3.2.3 (`Eq. 3–7`), every coefficient has a clear physical and scale-balancing rationale that you can state directly:
- **Per-step dense reward scale ($[0, 3]$):** The Gaussian velocity reward peaks at $3.0$ when $v = v_{\text{goal}}$, while the lateral Huber penalty (`0.015` inside $\delta_{\text{lat}} = 0.25\text{ m}$) and action-smoothness Huber penalty (`0.3` inside $\delta_{\text{act}} = 0.05$) subtract small fractional penalties ($\sim 10^{-3}$ to $10^{-2}$ per step) so the agent prioritizes forward progress at $v_{\text{goal}}$ while smoothly dampening micro-oscillations without freezing in place.
- **Velocity Gaussian width ($\sigma_v^2 = 120$ in $\exp(-(v - v_{\text{goal}})^2 / 120)$):** At $v$ in $\text{km/h}$, a $5\text{ km/h}$ tracking error retains $\exp(-25/120) \approx 0.81$ of peak reward, while a $15\text{ km/h}$ error drops to $\exp(-225/120) \approx 0.15$. This smooth gradient prevents abrupt throttle/brake bang-bang oscillations while penalizing large speed deviations.
- **Terminal collision penalty ($-20$) vs. stagnation penalty ($-20$ over $20$ consecutive frames at $v < 1\text{ km/h}$):** At $10\text{ Hz}$, an episode of $200\text{–}400$ steps accumulates roughly $+200$ to $+800$ reward; setting terminal collision and stagnation penalties equally at $-20$ (equivalent to losing $\approx 7\text{–}10$ steps of optimal driving) strongly discourages both crashing and exploiting zero-speed local optima ("reward hacking" by standing still) without destabilizing Q-value estimates across off-policy critics (SAC, TD3, DDPG) and on-policy PPO.
- **Uniform reward across all algorithms:** Crucially, all four DRL algorithms (SAC, TD3, DDPG, PPO) were trained under the exact same reward formulation and hyperparameters without per-algorithm reward shaping, ensuring a fair, apples-to-apples benchmark.

### Action Checklist for Item #7
- [ ] **Revise Section 4.2 prose (Table 5 discussion):** Reframe the conclusion so Features A and D are jointly identified as the top two drivers (recovery from off-center states vs. high-curvature survival), and explain the speed–conservatism trade-off observed when Features B and E are ablated. Add standard deviations across seeds/runs to Table 5.
- [ ] **Expand Section 3.2.3 (Reward Design Rationale):** Add a concise paragraph explaining the physical scaling of the reward terms ($3.0$ velocity peak, $\sigma_v^2 = 120$, Huber thresholds $\delta_{\text{lat}} = 0.25\text{ m}$ and $\delta_{\text{act}} = 0.05$, and $-20$ collision/stagnation penalties) and emphasizing that identical reward weights were shared across all algorithms.

### Draft Response to Reviewers (Item #7)
> **Response to Reviewers #1, #3, #6, and #7 (Ablation Study Interpretation & Reward Design Rationale):**
> We thank the reviewers for these insightful observations regarding our ablation analysis and reward formulation. We have revised Sections 3.2.3 and 4.2 as follows:
> 1. **Nuanced Ablation Interpretation (Section 4.2 & Table 5):** We revised our discussion of Table 5 to reflect that **Initial Position Variety (Feature A)** and **Abrupt Curve Exposure (Feature D)** are jointly the most critical contributors to generalization: removing Feature A causes severe lane-keeping instability (`24.9` average invasions in Town06) and low Town02 success (`30.0%`), whereas removing Feature D yields the lowest completion rates across both Town02 (`22.2%`) and Town06 (`20.0%`) due to unrecovered sharp turns. We also discuss how ablating friction (B) or lighting (E) variations slightly increases nominal speed on certain circuits at the expense of conservative cornering margins, and we have added run-level dispersion metrics to Table 5.
> 2. **Justification of Reward Weights (Section 3.2.3):** We added an explicit explanation of the physical and numerical scaling behind each reward term—showing how the Gaussian velocity bandwidth ($\sigma_v^2 = 120$), Huber smoothness thresholds ($\delta_{\text{lat}} = 0.25\text{ m}$, $\delta_{\text{act}} = 0.05$), and symmetric $-20$ collision/stagnation penalties balance progress, trajectory smoothness, and anti-stagnation behavior while applying the exact same reward function across all benchmarked algorithms.

---

## Issue #8: Scope Moderation, Reproducibility Repository, Literature Coverage, & Reviewer References

### 1. Moderating Real-World / Sim-to-Real Claims & Defining Future Scope
- **Current issue:** Several passages in the Abstract, Introduction, and Conclusion describe the system as ready for real-world deployment or validate sim-to-real transfer primarily through offline TuLane segmentation tests, whereas all closed-loop driving experiments were conducted in single-agent, obstacle-free CARLA simulation.
- **Fix:** Frame the work accurately as a **closed-loop simulation benchmark for vision-guided continuous lane following**, note that offline TuLane evaluation tests **perception-level** cross-domain transfer only, and explicitly list multi-agent traffic, dynamic obstacles, real-vehicle hardware-in-the-loop deployment, and formal safety verification as concrete future work in Section 5.

### 2. Reproducibility & Code/Data Availability
- **Current issue:** Saying *"available upon reasonable request"* does not meet modern reproducibility standards.
- **Fix:** Upload your RL-Studio / BehaviorMetrics configurations, CARLA route definitions, random seeds (`1, 42, 888, 1234`), YOLOP fine-tuning scripts/weights, PID baseline script, and evaluation logs to a public GitHub repository (archived with a Zenodo DOI if possible) and insert the permanent URL in the **Data/Code Availability Statement**.

### 3. Handling Suggested References from Reviewer #1 and Reviewer #2
- **Reviewer #1's reference (`doi:10.1007/s13177-024-00428-x` — *Advanced modeling and interpretation for accurate intersection traffic conflict risk assessment*, IJITS, 2024):**
  - **Action:** Cite this paper in Section 2 (Related Work) or Section 5 (Limitations / Future Work) when discussing **intersection complexity and traffic conflict risk assessment**—which aligns naturally with your exclusion of unmarked/complex intersections in Section 3.4 and future extension to multi-agent intersections.
- **Reviewer #2's references (*Camera Coach*, IJCNN 2023; *Amina* Arabic news dataset, NCAA 2024):**
  - **Action:** Neither paper is related to autonomous driving, lane following, or reinforcement learning (one addresses thermal/RGB human activity recognition and the other an Arabic NLP news corpus). Do **not** insert irrelevant citations; instead, give a polite, factual explanation in the rebuttal letter.

### Action Checklist for Item #8
- [ ] **Moderate sim-to-real / deployment claims (Abstract, Section 1, Section 3.5, Section 5):** Clarify that closed-loop validation is performed in obstacle-free CARLA simulation and that TuLane evaluates offline perception transfer rather than closed-loop physical deployment.
- [ ] **Publish public code & artifact repository:** Create a public GitHub repository containing training configs, evaluation routes, seeds, fine-tuned YOLOP weights, PID controller code, and analysis scripts, and replace *"available upon reasonable request"* in the Data Availability section with the repository link.
- [ ] **Expand Related Work & cite Reviewer #1's intersection conflict paper:** Add a brief discussion of recent end-to-end/hybrid vision-DRL driving and intersection safety literature in Section 2, citing `doi:10.1007/s13177-024-00428-x` in the context of intersection conflict modeling and future multi-agent extensions.
- [ ] **Proofread formatting, notation, and typos:** Fix minor typos (e.g., `"discretized 2d points"` $\rightarrow$ `"discretized 2D points"`, `"slight variations in speed are tolerated"`), ensure all mathematical symbols are defined at first use, and verify consistent capitalization of `CARLA`, `ROS`, `YOLOP`, `Town02`, `Town06`, and `Town10HD`.

### Draft Response to Reviewers (Item #8)
> **Response to Reviewers #1, #2, #4, #5, and #7 (Scope, Reproducibility, Literature, and Presentation):**
> We thank all reviewers for their constructive suggestions to strengthen the clarity, reproducibility, and positioning of our manuscript:
> 1. **Scope & Sim-to-Real Framing (Abstract, Sections 1, 3.5, and 5):** We have moderated our real-world readiness claims throughout the manuscript to state clearly that closed-loop control is evaluated in obstacle-free CARLA simulation, while the TuLane experiment evaluates offline cross-domain perception transfer. Extension to dynamic traffic, multi-agent intersections, and physical vehicle deployment is outlined as future work in Section 5.
> 2. **Public Code and Artifact Availability (Data Availability Statement):** To ensure full reproducibility, we have made our training configurations, CARLA route definitions, random seeds, fine-tuned YOLOP model weights, PID baseline implementation, and evaluation scripts publicly available at `[INSERT GITHUB/ZENODO URL]` and updated the Data Availability Statement accordingly.
> 3. **Related Work & Suggested References (Sections 2 and 5):** We have expanded our discussion of classical-vs-learned control and intersection safety in Sections 2 and 5, incorporating the suggested reference on intersection traffic conflict risk assessment (`doi:10.1007/s13177-024-00428-x`) where we discuss intersection complexity and future multi-agent extensions. Regarding the two additional references suggested by Reviewer #2 (*Camera Coach* and *Amina*), we carefully reviewed both works; because they address human activity recognition and Arabic news text classification rather than autonomous driving or reinforcement learning control, we opted not to include them so that our bibliography remains focused on relevant intelligent transportation and control literature.
> 4. **Manuscript Polish:** We have performed a thorough line-by-line proofread to standardize technical terminology, verify equation notation, and correct minor typographical errors.