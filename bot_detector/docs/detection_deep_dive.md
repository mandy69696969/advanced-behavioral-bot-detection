# Bot Detection: Deep-Dive Logic & Performance Benchmarks

This document provides a detailed breakdown of the behavioral detection engine, the specific signals used, and the current performance metrics (Version 2.0).

## 1. Multi-Layer Cascade Ensemble
Our detection follows a "Defense-in-Depth" strategy across four distinct layers.

| Layer | Type | Responsibility | Latency |
| :--- | :--- | :--- | :--- |
| **Layer 1: Rules** | Heuristics | Fast-path blocking of naive scripts (e.g. fixed 60fps timing). | < 1ms |
| **Layer 2: XGBoost** | ML (Kinematic) | Analyzing velocity, acceleration, and jerk distributions. | ~5ms |
| **Layer 3: Transformer** | ML (Sequence) | Capturing deep temporal dependencies and long-term intent. | ~150ms |
| **Layer 4: Fingerprint** | Security | Analyzing device headers and hardware consistency. | < 5ms |

## 2. Detection Performance (v2.1 - Real Data Augmented)
The system was trained on **10,030 sessions**, including **augmented real human trajectories from the Balabit Mouse Dynamics Challenge**.

### Kinematic Model (XGBoost)
- **AUC (Area Under Curve)**: **0.9476**
- **Precision**: **0.9900** (Zero false positives in human-baseline validation)
- **Recall**: **0.7971**
- **F1 Score**: **0.8831**

### Sequence Model (Transformer)
- **Val AUC**: **0.9012** (Validated against empirical human segments)
- **Best Epoch**: 7/10
- **Sequence Length**: 256 events per window.

### High-Signal Features (Top 15 - Real Data Weighted)
1. **Click Rate**: 39.29%
2. **Total Duration (ms)**: 15.33%
3. **Std Segment Duration**: 3.94%
4. **Velocity Max (Seg Std)**: 3.92%
5. **dt Max (Seg Mean)**: 3.82%
6. **Velocity P75 (Seg Std)**: 2.75%
7. **X-Range (Seg Std)**: 2.62%
8. **Velocity Min (Seg Std)**: 2.60%
9. **dt Std (Seg Mean)**: 2.55%
10. **Angular Velocity Mean (Seg Std)**: 2.48%
11. **n_segments**: 2.42%
12. **dt Mean (Seg Std)**: 2.22%
13. **Straightness/Curvature**: 2.15%
14. **Angular Velocity Std**: 1.85%
15. **Velocity Kurtosis**: 1.73%

## 4. Catching Advanced Bot Archetypes

### Naive Bots (Linear)
- **Captured by**: Layer 1 (Rules).
- **Signal**: Standard Deviation of `dt` (inter-event time) == 0.

### Bézier/Cubic Bots (Smooth)
- **Captured by**: Layer 2 (XGBoost) via **Curvature** and **Straightness Index**.
- **Signal**: Paradoxically low `avg_curvature` variation. Biological movement has "jitter" that Bézier curves lack.

### Jittered Bots (Noisy)
- **Captured by**: Layer 3 (Transformer).
- **Signal**: Entropy and Jerk distribution. High-frequency noise added to bot paths differs from the "physiological tremor" (min-jerk principle) found in humans.

## 5. System Latency
Performance measured on a standard CPU environment:
- **Feature Extraction**: ~80ms
- **Inference (XGBoost)**: < 1ms
- **Inference (Transformer)**: ~140ms
- **Total E2E API Latency**: **~230ms** (well under the 500ms real-time SLA).
