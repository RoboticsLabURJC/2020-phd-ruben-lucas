# MTAP Revision Action Plan & Reviewer Response Guide (Item #6)
**Manuscript:** *Continuous Control for Vision-Based Lane Following: Benchmarking Deep Reinforcement Learning Algorithms* (`MTAP-D-26-04375`)

---

## Issue #6: TuLane Global mIoU Drop, Pixel-to-Meter Waypoint Error, and Real-Time Tail Latency

### Root Causes & Technical Explanations

#### 1. Why TuLane Global mIoU Drops (`34.72%` $\rightarrow$ `29.18%`) While Lane-Line IoU Improves (`30.72%` $\rightarrow$ `38.92%`)
- **Domain shift in drivable-area boundaries:** TuLane real-world images include diverse multi-lane highways, shoulders, curbs, shadows, and unannotated/adjacent road regions that differ visually from CARLA's synthetic asphalt textures and sharp curb geometries.
- **Class-specific adaptation trade-off:** Fine-tuning YOLOP on CARLA (with frozen Batch Normalization and Detection layers) sharpens sensitivity to thin lane-marking structures—boosting CARLA Lane-Line IoU (`1.14%` $\rightarrow$ `31.28%`) and transferring positively to real-world lane markings (`+8.20%` on TuLane)—while slightly narrowing or over-specializing **Drivable Area** segmentation boundaries to CARLA road geometry, which pulls down the unweighted class-averaged **Global mIoU** (`34.72%` $\rightarrow$ `29.18%`).
- **Why this does not degrade downstream control:** Because centerlane extraction relies primarily on the lane-line mask (with drivable-area segmentation serving only as a secondary fallback/region constraint), improving lane-line segmentation directly benefits waypoint extraction while the drivable-area domain shift is transparently acknowledged as a limitation.

#### 2. Converting the `20-Pixel` Waypoint Error Into Physical Lateral Meters
Using standard pinhole camera perspective geometry on a `1280 px` wide front-facing camera with horizontal field of view $\text{FOV}_h$ (typically $90^\circ$ in CARLA, giving focal length $f_x = \frac{1280}{2 \tan(\text{FOV}_h / 2)} \approx 640\text{ px}$):
$$\Delta X(Z) = \frac{\Delta u \cdot Z}{f_x}$$
where $\Delta u = 20\text{ px}$ is the horizontal image-plane error and $Z$ is the forward lookahead distance along the road:
- **Near-field waypoints ($Z = 3\text{–}5\text{ m}$ ahead of the vehicle):**
  $$\Delta X \approx \frac{20 \times 3}{640} \approx 0.09\text{ m}\quad \text{to}\quad \frac{20 \times 5}{640} \approx 0.16\text{ m}$$
  This is roughly **9–16 cm**, which is under $5\%$ of a standard CARLA lane width ($\approx 3.5\text{ m}$) and explains why closed-loop lateral tracking error stays around $0.15\text{–}0.24\text{ m}$.
- **Far-field waypoints ($Z = 15\text{–}20\text{ m}$ ahead):**
  $$\Delta X \approx \frac{20 \times 15}{640} \approx 0.47\text{ m}\quad \text{to}\quad \frac{20 \times 20}{640} \approx 0.63\text{ m}$$
  Because perspective foreshortening compresses distant road pixels, a $20\text{ px}$ error at the horizon corresponds to larger physical lateral uncertainty—which is precisely why the asymmetric EMA filter and DRL policy weight near-field waypoints more heavily for immediate steering while using far-field points mainly for curvature anticipation.

*(Note: Verify your exact CARLA RGB camera `image_size_x`, `image_size_y`, `fov`, height `z`, and pitch in your sensor config and plug those exact numbers into the formula above.)*

#### 3. Real-Time Latency Variability & Deadline Analysis (`88.0 ms` vs. `100 ms`)
- Because an average latency of `88.0 ms` sits close to the `100 ms` (`10 Hz`) simulation step, reporting only the mean leaves open whether latency spikes exceed `100 ms` during closed-loop execution.
- Running a quick diagnostic benchmark during closed-loop ROS inference will give you the exact **median, 95th percentile (P95), 99th percentile (P99)** latencies and the **percentage of frames exceeding `100 ms`**, plus confirmation that Table 3 includes full ROS transport/serialization overhead.

---

### Action Checklist for Item #6
- [ ] **Acknowledge and explain the TuLane Global mIoU drop in Section 3.5 & Table 2:**
  - Report the complete breakdown in Table 2 (including TuLane Drivable Area IoU) and add a dedicated bullet explaining the domain-adaptation trade-off between thin lane-line sharpening (`+8.20%`) and real-world drivable-area boundary shift (`Global mIoU: 34.72% -> 29.18%`), while moderating real-world generalization claims.
- [ ] **Add the camera calibration & pixel-to-meter conversion in Section 3.5:**
  - State your exact CARLA camera resolution (`1280 × H`), horizontal FOV, mounting height, and pitch, and add the perspective projection equation $\Delta X = \Delta u \cdot Z / f_x$ showing physical lateral error in meters at near ($3\text{–}5\text{ m}$) and far ($15\text{–}20\text{ m}$) lookahead distances.
- [ ] **Log latency distribution (Median, P95, P99, and `>100 ms` deadline misses) for Table 3:**
  - Run a 100–300 frame closed-loop ROS timing test and update Table 3 (and Section 3.5) with median, P95, and P99 latencies, the exact rate of frames exceeding `100 ms`, and how asynchronous ROS buffering handles any late frame.

### Draft Response to Reviewers (Item #6)
> **Response to Reviewers #1, #5, #6, and #7 (Perception Generalization, Pixel-to-Meter Error Conversion, and Real-Time Tail Latency):**
> We thank the reviewers for these insightful technical comments on our perception and latency evaluations. We have updated Section 3.5, Table 2, and Table 3 as follows:
> 1. **TuLane Global mIoU Drop (Section 3.5 & Table 2):** We have explicitly acknowledged and explained the drop in real-world TuLane Global mIoU (`34.72%` to `29.18%`) alongside the `+8.20%` gain in Lane-Line IoU (`30.72%` to `38.92%`). Fine-tuning on CARLA sharpens thin lane-marking detection across domains, whereas drivable-area boundaries experience synthetic-to-real domain shift due to differences in road textures, shoulders, and curbs. We have moderated our real-world generalization claims accordingly and noted why lane-line accuracy remains the primary driver for centerlane waypoint extraction.
> 2. **Physical Lateral Error From Camera Geometry (Section 3.5):** We added the camera intrinsic/extrinsic parameters and the pinhole perspective projection relation $\Delta X(Z) = (\Delta u \cdot Z)/f_x$ to translate the 95th-percentile `20-pixel` image error into physical lateral meters across near-field ($3\text{–}5\text{ m}$, $\approx 0.09\text{–}0.16\text{ m}$ lateral error) and far-field ($15\text{–}20\text{ m}$, $\approx 0.47\text{–}0.63\text{ m}$) lookahead distances, connecting perception error directly to closed-loop cross-track accuracy.
> 3. **End-to-End Tail Latency & Deadline Compliance (Section 3.5 & Table 3):** We confirmed that Table 3 measures the complete perception-to-action ROS loop and added median, 95th-percentile, and 99th-percentile execution times alongside the rate of frames exceeding the `100 ms` (`10 Hz`) step budget.