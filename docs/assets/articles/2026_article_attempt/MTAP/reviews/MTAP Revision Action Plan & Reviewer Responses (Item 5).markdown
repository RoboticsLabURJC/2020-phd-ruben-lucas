# MTAP Revision Action Plan & Reviewer Response Guide (Item #5)
**Manuscript:** *Continuous Control for Vision-Based Lane Following: Benchmarking Deep Reinforcement Learning Algorithms* (`MTAP-D-26-04375`)

---

## Issue #5: Sample Sizes ($N$), Statistical Rigor, and Survivorship Bias

### Root Causes Identified
1. **Unexplained sample-size shifts across tables (`30` vs. `24`, `23`, `10`, `9`):** The Abstract and Section 3.4 state `"30 independent executions on each inference circuit"` as a general protocol, whereas:
   - **Section 4.1 (Table 4)** evaluated **24 runs** (`12 trained models × 2 routes`), with **23 valid runs** for TD3 in Town02 (`91.3% = 21/23`, `0.130 = 3/23`) due to a simulator timeout.
   - **Section 4.2 (Table 5)** evaluated **10 runs** per ablated configuration, with **9 valid runs** for Training Setup 4 in Town02 (`22.2% = 2/9`, `0.778 = 7/9`) due to a simulator timeout.
   - **Section 4.3 (Table 6)** evaluated **30 runs** per configuration (`93.3% = 28/30`).
2. **Incomplete statistical reporting & unit of analysis:** Repeated episodes from the same trained checkpoints were treated as independent observations, and the Kruskal–Wallis test in Section 4.1 reported only $p < 0.001$ without test statistics ($H$), degrees of freedom ($df$), exact $N$, post-hoc pairwise comparisons with multiple-comparison correction, effect sizes, or variability measures (SD / IQR) in Tables 4–6.
3. **Survivorship bias & definition of "Success" vs. "Lane Invasion":** Trajectory metrics (speed, lateral deviation) were computed solely on completed runs, and episodes with minor center-line wheel touches (lane invasions) still counted as successful completions without quantitative threshold definitions or all-run comparisons.

### Action Checklist for Item #5
- [ ] **Clarify exact sample sizes ($N$) across Abstract, Section 3.4, and Tables 4–6:**
  - Update the Abstract and Section 3.4 so the `30-run` protocol is tied specifically to Section 4.3, while explicitly stating the `24-run` (`12 models × 2 routes`) protocol for Section 4.1 and `10-run` protocol for Section 4.2.
  - Display exact `success/total` fractions (e.g., `22/24`, `21/23`, `2/9`, `28/30`) inside Tables 4, 5, and 6, and add a brief footnote explaining the single simulator-timeout exclusion (`N=23` in Table 4 and `N=9` in Table 5).
- [ ] **Upgrade statistical reporting (Section 4.1 & Tables 4–6):**
  - Aggregate episode metrics **per independent model/seed** first when comparing algorithms so repeated episodes are not treated as independent observations.
  - Report mean $\pm$ SD (and/or median + IQR) in Tables 4, 5, and 6.
  - Report the full Kruskal–Wallis results ($H$, $df$, $N$, exact $p$-value) alongside Holm–Bonferroni-corrected post-hoc pairwise comparisons (Dunn's or Mann–Whitney $U$ tests) and effect sizes comparing SAC against PPO, TD3, DDPG, and PID.
- [ ] **Define "Success" and "Lane Invasion" quantitatively & mitigate survivorship bias (Section 3.4 & Tables 4–6):**
  - State the exact geometric/sensor criterion for a lane invasion (wheel contact stepping onto/across the center lane line, specifying the lane width and threshold in meters) and distinguish minor non-terminal wheel touches from terminal collisions/stagnation.
  - Add a **Strict Success Rate** column (completed with **zero** collisions *and* **zero** lane invasions) and report **all-run** mean speed and lateral deviation (computed up to termination) alongside completed-only metrics.

### Draft Response to Reviewers (Item #5)
> **Response to Reviewers #1, #3, #5, #6, and #7 (Sample Sizes, Statistical Analysis, and Survivorship Bias):**
> We thank the reviewers for identifying the inconsistencies in reported sample sizes and the need for more complete statistical reporting. We have made the following revisions:
> 1. **Explicit Sample Sizes ($N$) and Simulator Timeouts (Abstract, Section 3.4, Tables 4–6):** We clarified that the three experimental phases used distinct evaluation budgets: $N = 24$ runs ($12$ trained models $\times 2$ routes) in Section 4.1 (Table 4), $N = 10$ runs per configuration in the Section 4.2 ablation study (Table 5), and $N = 30$ independent runs in the Section 4.3 perception comparison (Table 6). In two isolated cases (`TD3` in Town02, Table 4, $N = 23$; and `Setup 4` in Town02, Table 5, $N = 9$), a single episode was excluded due to a CARLA simulator timeout. We now report exact `success/total` counts alongside percentages in every table and note these exclusions explicitly.
> 2. **Seed/Model-Level Aggregation & Post-Hoc Statistical Tests (Section 4.1, Tables 4–6):** To avoid treating repeated episodes from the same policy as independent samples, we aggregated episode metrics per trained model/seed prior to hypothesis testing. We added standard deviations alongside means in Tables 4–6 and reported the full Kruskal–Wallis test statistics ($H$, $df$, $N$, $p$-values), effect sizes, and Holm–Bonferroni-corrected pairwise post-hoc comparisons between SAC and each baseline.
> 3. **Quantitative Definition of Lane Invasions & All-Run Metrics (Section 3.4, Tables 4–6):** We added the exact quantitative definition of a lane invasion (wheel stepping onto the center lane boundary) versus terminal collision/stagnation failures. To eliminate survivorship bias, we now report both **Strict Success Rate** (zero collisions and zero lane invasions) and **all-run** trajectory averages (computed across all episodes up to termination) alongside completed-episode averages.