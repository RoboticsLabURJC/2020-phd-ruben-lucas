---
name: scientific-paper-review-guard
description: >-
  Audits, validates, and guards scientific manuscripts (LaTeX, text, tables, figures)
  and responses to reviewers against methodology contradictions, numerical discrepancies,
  sample size inconsistencies, validation leakage, statistical reporting flaws, and ungrounded claims.
---

# Scientific Paper Review & Integrity Guard

This skill establishes a systematic protocol for drafting, auditing, and revising peer-reviewed scientific papers (specifically in Machine Learning, Deep Reinforcement Learning, Robotics, and Autonomous Systems).

It was designed based on real-world review feedback (MTAP, IEEE, Springer) to prevent recurring pitfalls: internal contradictions, data leaks, statistical reporting omissions, and ambiguous experimental protocols.

---

## 1. Core Principles & Verification Checklist

Whenever drafting or revising paper sections, tables, figures, or reviewer responses, systematically audit against these 6 dimensions:

### 1.1 Methodology & Pipeline Clarity (The Training vs. Inference Protocol)
* **Explicit Observation vs. Reward Separation:** If using Ground Truth (GT) as a "Perfect Teacher", clearly distinguish between:
  - **Policy Input Observations ($s_t$):** What the neural network actually sees (e.g., noisy coordinates from YOLOP vs. ideal GT coordinates).
  - **Reward Calculation ($r_t$):** What the simulator supervisor uses to compute penalties/rewards during training.
* **Training vs. Inference Pipeline:**
  - Are agents evaluated zero-shot with perception noise, or trained end-to-end / fine-tuned with perception noise?
  - Never allow ambiguous phrasing in the Introduction, Abstract, or Method that contradicts the Results section.
* **Checkpoint Selection & Validation Leakage:**
  - Checkpoint selection must **never** be performed on the exact same routes or circuits reported as "unseen test environments".
  - If validation was done on those maps during early iterations, explicitly document the convergence/early stopping policy or evaluate fixed checkpoint models to maintain integrity.

### 1.2 Numerical Consistency Across Text, Tables, and Figures
* **The "Single Source of Truth" Rule:**
  - Every number mentioned in the Abstract, Introduction, Results, and Conclusion must have a traceable cell in a table or data point in a figure.
  - If Table 6 reports a maximum speed of $39.6\text{ km/h}$ for the vision agent, the Abstract must **not** claim peak speeds of $90\text{ km/h}$ without explicitly clarifying that $90\text{ km/h}$ applies strictly to the GT baseline on straightaways.
* **Segment Lengths & Evaluation Conditions:**
  - If different tables present different speeds or deviations for the same agent (e.g., Table 4 vs. Table 6), verify if the evaluation route differed (e.g., filtering out intersections, removing straights).
  - If routes or filters differ, state it explicitly in the section caption and text: *"Section X uses intersection-filtered routes, resulting in shorter segments and lower average velocities"*.
* **Plot Fidelity:** Ensure boxplots and histograms match the exact data batch reported in the corresponding summary table.

### 1.3 Sample Sizes ($N$), Units, and Denominators
* **Unit Clarity:**
  - Distinguish between **Environment Steps**, **Agent Steps**, **Training Episodes (Runs)**, and **Checkpoint Evaluation Intervals**.
  - Example: If a model converges in 2,500 *episodes*, do not label the table axis as *steps* if checkpoints are evaluated every 10,000 *environment steps*.
* **Sample Size Transparency:**
  - Every percentage must have an explicit denominator (e.g., $93.3\%$ based on $N = 30$ episodes, or $14/15$).
  - Avoid mixed or unexplained sample sizes ($N=24$, $N=10$, $N=30$) across related tables without explaining the experimental batch.

### 1.4 Statistical Rigor & Survivorship Bias Prevention
* **Measures of Dispersion:**
  - Never report bare means without variability. Always report $\text{mean} \pm \text{std}$, median with Interquartile Range (IQR), or explicit confidence intervals.
* **Statistical Significance:**
  - Do not stop at an omnibus test (e.g., Kruskal-Wallis or ANOVA $p < 0.001$).
  - Report degrees of freedom, test statistics, post-hoc pairwise comparisons with correction (e.g., Dunn-Bonferroni, Tukey HSD), and effect sizes (e.g., Cliff's delta, Cohen's $d$, $\eta^2$).
* **Survivorship Bias:**
  - If trajectory deviation and speed are computed only on successful runs, explicitly state this limitation.
  - Report the strict success rate, collision count, and lane invasion count directly alongside conditional trajectory metrics so less stable algorithms cannot appear artificially precise.

### 1.5 Grounded Claims, Tone Moderation & Fair Baselines
* **Sim-to-Real & Scope Moderation:**
  - If closed-loop tests are conducted exclusively in simulation (e.g., CARLA) and dataset tests (e.g., TuLane) are offline perception benchmarks, **never** claim full real-world autonomous deployment.
  - Frame it accurately: *"Closed-loop simulation benchmark with offline cross-domain perception validation"*.
  - Explicitly document future work: multi-agent traffic, dynamic obstacles, physical vehicle deployment.
* **Fair Baseline Comparisons:**
  - When comparing DRL against classical baselines (PID, Pure Pursuit, MPC), ensure the baseline is tuned rigorously rather than setting up an easily defeated comparison.
  - Benchmark complementary dimensions: not just speed, but control smoothness, jerk ($\frac{da}{dt}$), lateral acceleration, and stability in tight curves.
* **Balanced Ablation Analysis:**
  - When analyzing multi-factor ablations, avoid declaring one factor "unequivocally the single most important" if other ablations cause catastrophic failures (e.g., 80% failure rate when removing sharp curve exposure vs. lane drift when removing starting variety). Acknowledge distinct failure modes.

### 1.6 Reproducibility Standards
* Ensure the paper includes:
  - Exact random seeds used across training and evaluation runs.
  - Complete observation space dimensions, coordinate normalization ranges, and vehicle dynamics parameters.
  - Sensor configurations (camera FOV, mounting height, pitch angle, resolution, frame rate).
  - Explicit reward formulation formulas, including target speed calculation ($v_{\text{goal}}(\kappa)$) and scaling constants.
  - Public repository link (GitHub/Zenodo) with weights, scenario routes, and evaluation scripts.

---

## 2. Review Revision Workflow

When applying this skill during a journal/conference revision:

1. **Step 1: Audit Raw Reviews vs. Code/Logs**
   - Extract every reviewer question into an itemized matrix.
   - Trace each critique back to the codebase, training scripts, or log files before writing responses.
2. **Step 2: Reconcile Contradictions First**
   - Fix internal text/table/figure discrepancies before addressing conceptual or philosophical queries.
3. **Step 3: Draft Point-by-Point Responses (Response to Reviewers)**
   - Format: Quote reviewer comment $\rightarrow$ Direct, courteous answer $\rightarrow$ Exact manuscript change quotation with section/line numbers.
   - Tone: Constructive, appreciative, clear, and mathematically precise.
4. **Step 4: Cross-Check LaTeX Diff**
   - Ensure every promised change in the response document has an exact corresponding change in the manuscript (`attempt_2`).
