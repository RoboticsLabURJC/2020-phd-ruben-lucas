# MTAP Revision Action Plan & Reviewer Response Guide (Items 1 & 2)
**Manuscript:** *Continuous Control for Vision-Based Lane Following: Benchmarking Deep Reinforcement Learning Algorithms* (`MTAP-D-26-04375`)

---

## Issue #1: Internal Numerical Contradictions & Reporting Alignment

### Root Causes Identified
1. **Shorter route segments in Section 4.3:** Excluding unmarked and ambiguous intersections in Town06 and Town10HD for the `gt_sac` vs. `yolop_sac` comparison shortened the evaluated road segments compared to Section 4.1, cutting out long straightaways and shifting average/peak speeds and town ordering.
2. **Ground-truth vs. YOLOP claims in the Abstract:** The Abstract stated peaks of $90\text{ km/h}$ "without lane departures" without clearly separating ground-truth SAC performance from vision-based `yolop_sac` performance (which peaks at $39.60\text{ km/h}$ in Town02 and records minor lane invasions/collisions in Town06).
3. **Training units ("2,500"):** The `2,500` figure reported for SAC in Table 1 and Figure 4 represents **training episodes/runs**, not environment steps, whereas Section 3.3.6 evaluates checkpoints every **10,000 training steps**.
4. **Inconsistent sample sizes ($N$) & Figure 15 mismatch:** Text descriptions (`30 runs` vs. `12 versions × 2 runs`) and table percentages (`91.3%`, `22.2%`, `30.0%`) imply different denominators (`30`, `24`, `23`, `10`, `9`), and Figure 15's Town06 `gt_based_sac` boxplot (~$55\text{ km/h}$) clashes with Table 6 ($20.40\text{ km/h}$).

### Action Checklist for Item #1
- [ ] **Audit raw logs for Table 4, Table 5, Table 6, and Figures 14–15:** Verify the exact checkpoint, route list, and episode count ($N$) behind every cell.
- [ ] **Regenerate Figure 15 (and Figure 14 if needed):** Ensure the `gt_based_sac` boxplot in Town06 matches the exact same intersection-filtered evaluation batch reported in Table 6.
- [ ] **Update Section 3.4 & Section 4.3:** Explicitly state that excluding unmarked intersections in Section 4.3 produces shorter evaluation segments with fewer long straightaways than Section 4.1, explaining the lower speeds and changed town ordering between Table 4 and Table 6.
- [ ] **Rewrite the Abstract & Conclusion:** Separate ground-truth SAC results (peaks up to ~$90\text{ km/h}$, zero lane invasions/collisions) from vision-based `yolop_sac` results (peaks up to $39.60\text{ km/h}$, $97.8\%$ overall success rate, minor invasions/collisions in Town06).
- [ ] **Fix Table 1 & Figure 4 labels:** Change the unit label from `Training Steps` / `Convergence Steps` to `Training Episodes (Runs)` (or provide both episodes and corresponding environment steps) and reconcile this with the `10,000-step` checkpoint evaluation interval in Section 3.3.6.
- [ ] **Add explicit sample sizes ($N$) and dispersion metrics:** Include exact episode/seed counts ($N$) and standard deviations / interquartile ranges in Tables 4, 5, and 6.

### Draft Response to Reviewers (Item #1)
> **Response to Reviewers #1, #3, #5, #6, and #7 (Numerical Consistency & Reporting):**
> We thank the reviewers for carefully auditing the numerical consistency across the manuscript. We have conducted a full audit of our raw evaluation logs and corrected the following discrepancies:
> 1. **Ground-Truth vs. Vision-Based Claims (Abstract & Conclusion):** The reference to peak speeds of ~$90\text{ km/h}$ without lane departures applied specifically to the ground-truth baseline rather than the vision-based `yolop_sac` policy. We have revised the Abstract and Section 5 to distinguish clearly between ground-truth performance and `yolop_sac` performance (maximum speed of $39.60\text{ km/h}$ in Town02 and $93.3\%$ success rate in Town06).
> 2. **Speed Differences Between Section 4.1 (Table 4) and Section 4.3 (Table 6):** In Section 4.3, unmarked and ambiguous intersections in Town06 and Town10HD were excluded so that `gt_sac` and `yolop_sac` could be compared fairly on identical lane-marked segments. Because these exclusions shorten the continuous driving segments and remove long straightaways, both average and peak speeds are lower than in the full-circuit evaluations of Section 4.1. We have clarified this explicitly in Sections 3.4 and 4.3 and updated Figure 15 so that all plots match Table 6 verbatim.
> 3. **Training Episodes vs. Training Steps (Table 1 & Figure 4):** The value of `2,500` reported for SAC in Table 1 and Figure 4 referred to training episodes (runs) rather than individual environment steps. We have updated the axis and column headers in Figure 4 and Table 1 to specify episodes/runs clearly alongside the `10,000-step` checkpoint evaluation schedule in Section 3.3.6.
> 4. **Sample Sizes ($N$):** We have added exact sample counts ($N$) and variability metrics across Tables 4–6 and reconciled the episode counts reported in Sections 3.4, 4.1, and 4.3.

---

## Issue #2: Validation–Test Leakage (Option 1: Clean Validation Split)

### Root Cause Identified
In Section 3.3.6, candidate checkpoints were evaluated every 10,000 training steps on 6 validation routes inside **Town02, Town06, and Town10**, and those same three towns were later presented in Section 3.4 as **"completely unseen inference circuits."** Even though the validation routes were distinct segments from the 30 test routes, using the test towns during model selection introduces town-level selection leakage.

### Action Checklist for Item #2 (Option 1 Execution)
- [ ] **Define a held-out validation route set inside the training towns (Town01, Town03, Town04):** Select 6 fixed validation routes/starting points in Town01, Town03, and Town04 that are strictly disjoint from the training spawn points/segments (or use a dedicated validation town excluded from both training and final testing).
- [ ] **Re-run checkpoint selection (`Best Agent Selection`):** Across your existing saved 10,000-step checkpoints (from the 48 training runs across seeds `1, 42, 888, 1234`), evaluate each checkpoint solely on the new held-out validation scenarios and select the checkpoint with the highest mean cumulative reward.
- [ ] **Re-evaluate the newly selected checkpoints on Town02, Town06, and Town10HD:** Run the full evaluation protocol on Town02, Town06, and Town10HD—which now remain **100% unseen** until final inference—and update Tables 4, 5, and 6 and Figures 6–15 with the new results.
- [ ] **Update Section 3.3.6 and Section 3.4 text:** Document the exact disjoint validation split used for checkpoint selection and confirm that Town02, Town06, and Town10HD were never accessed during training or model selection.

### Draft Response to Reviewers (Item #2)
> **Response to Reviewers #1, #3, #5, and #7 (Separation of Validation and Test Environments):**
> We agree with the reviewers that using routes within Town02, Town06, and Town10 during checkpoint selection compromises the claim that these towns are completely unseen test environments, even when the validation routes differ from the evaluation routes.
> 
> To eliminate any validation–test leakage, we have revised our experimental protocol as follows:
> 1. **Disjoint Validation Split (Section 3.3.6):** Best-agent checkpoint selection every 10,000 training steps is now performed exclusively on 6 held-out validation scenarios located in disjoint route segments of the training environments (`Town01`, `Town03`, and `Town04`), completely separated from both the training spawn segments and the test towns.
> 2. **Strict Unseen Testing (Section 3.4 & Section 4):** The selected checkpoints were re-evaluated from scratch on `Town02`, `Town06`, and `Town10HD`, ensuring that all three inference circuits remain strictly unseen prior to final testing. All tables, figures, and statistical comparisons in Section 4 have been updated accordingly.