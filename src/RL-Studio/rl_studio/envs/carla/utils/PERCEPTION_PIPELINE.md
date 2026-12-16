# YOLOP Perception Pipeline: Geometric & Morphological Processing

This document explains the multi-stage perception pipeline used in `perceptions_benchmark_automatic.py` to transform raw YOLOP neural network outputs into stable, physically accurate driving paths for Carla.

## Overview
Neural networks like YOLOP are excellent at pixel-level classification (identifying paint vs. asphalt) but lack an inherent understanding of road geometry, continuity, and vehicle physics. Our pipeline bridges this gap using a series of geometric and morphological filters.

---

## Step-by-Step Process

### 1. Neural Network Inference (YOLOP)
*   **Action**: RGB images from the front dashcam are passed through the YOLOP encoder-decoder.
*   **Output**: Two binary masks: **Lane Lines** and **Drivable Area**.
*   **Why**: This provides the raw "perceptual" data. However, these masks are often noisy, disconnected, or include irrelevant lines (like off-ramps).

### 2. Junction Severing (The "Cutter")
*   **Action**: The system detects "junctions" (forks or intersections) where multiple line segments meet. It then "drills" circular holes (erasing pixels) at these points.
*   **Why**: **Safety and Directional Integrity.** If a "Forward" lane line and an "Exit" lane line are connected in the mask, a simple path-finder might merge them into a single diagonal line. This would steer the car into a median or wall. By physically severing junctions, we ensure the agent only sees distinct, non-overlapping path options.

### 3. Morphological Smoothing
*   **Action**: A **Morphological Close** operation (using a 9x9 Ellipse kernel) is applied to the binary masks.
*   **Why**: This "melts" jagged, stair-stepped edges caused by low-resolution inference and fills tiny internal holes. Smooth masks are essential for stable skeletonization and prevents "spurs" (fake branches) from being detected as line segments.

### 4. Skeletonization
*   **Action**: Thick blobs of paint are reduced to 1-pixel-wide lines using the Medial Axis Transform (Skeletonization).
*   **Why**: Mathematical precision. It is much easier to calculate curvature, slope, and RANSAC fitting on a 1-pixel-wide geometric representation than on a thick, inconsistent blob of pixels.

### 5. Dashed Line Joining (The "Stitcher")
*   **Action**: For every disconnected segment (dash), the system projects a "search vector" based on the local slope at the segment's tip. If the vector intersects another segment, a bridge is drawn.
*   **Why**: **Temporal Stability.** RL agents (like SAC or DDPG) struggle with "flickering" inputs. A dashed line appears to move as the car drives, which can cause the agent to vibrate its steering. Stitching them into solid lines provides a constant, predictable target.

### 6. RANSAC-Based Polynomial Fitting
*   **Action**: We fit a 2nd-degree polynomial ($x = Ay^2 + By + C$) to the best-matching left and right line candidates.
*   **Why**: **Outlier Rejection.** Standard Least Squares fitting is easily "pulled away" by noisy pixels (reflections, shadows). **RANSAC** (Random Sample Consensus) iteratively ignores pixels that don't fit the dominant geometric model, resulting in a clean curve even in noisy environments.

### 7. Tangent & Anchor Enforcement
*   **Action**: We enforce two physical constraints during fitting:
    1.  **Tangent Constraint**: The slope at the bottom of the image ($y=height$) must be nearly vertical ($dx/dy \approx 0$).
    2.  **Virtual Anchors**: Fixed points at the bottom of the frame prevent the "base" of the line from swinging horizontally.
*   **Why**: **Vehicle Physics.** The camera is rigidly mounted to the car. In a real vehicle, the road immediately in front of the hood doesn't jump left and right. Enforcing these constraints prevents "fishtailing" in the agent's perception and leads to smoother control.

### 8. Drivable Area Fallback
*   **Action**: If lane lines are missing (e.g., in a tunnel or a worn-out road), the system extracts the boundaries of the **Drivable Area** mask and treats them as virtual lane lines.
*   **Why**: **Fail-Safe Redundancy.** It ensures the car always has a "limit" to stay within, even when explicit lane markings are absent.

---

## Summary for Colleagues
In short: we don't just "look" at the lines; we **reconstruct the road geometry**. We cut intersections to avoid wrong turns, stitch dashes to avoid flickering, and apply physical constraints to match how a real car moves.
