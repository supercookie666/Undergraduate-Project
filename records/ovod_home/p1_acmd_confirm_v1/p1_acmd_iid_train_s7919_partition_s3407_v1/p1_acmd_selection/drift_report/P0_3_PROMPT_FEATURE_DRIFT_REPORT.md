# P0-3 Prompt-Aligned Feature Drift

**Evidence label:** descriptive mechanism screening, one training seed. This stage does not establish causality.

## What was measured

For a deterministic 2,000-image GT-free OV-COCO validation subset, the frozen zero-shot teacher selected its top-300 semantic positions by maximum All-65 pre-sigmoid prompt logit. Every student was compared at exactly the same image, feature-pyramid scale, and spatial position. The representation is `head.cv3 -> head.cv4.norm -> L2 normalize`, immediately before text similarity. Drift is `1 - cosine(student, teacher)`.

Top-K sensitivity is reported for K=50, 100, and 300. Image bootstrap intervals describe evaluation-subset uncertainty only; they are not uncertainty across training seeds.

## Compact checkpoint table (Top-300 overall)

| Checkpoint | Trajectory | Step | Drift | 95% image-bootstrap CI | Base AP50 | Novel AP50 | Base adaptation | Novel forgetting |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| iid_r01 | iid | 1 | 0.0783 | [0.0773, 0.0793] | — | — | — | — |
| iid_r02 | iid | 2 | 0.1002 | [0.0991, 0.1013] | — | — | — | — |
| iid_r03 | iid | 3 | 0.1126 | [0.1115, 0.1137] | — | — | — | — |
| iid_r04 | iid | 4 | 0.1266 | [0.1255, 0.1278] | — | — | — | — |
| iid_r05 | iid | 5 | 0.1400 | [0.1388, 0.1412] | — | — | — | — |
| iid_r06 | iid | 6 | 0.1519 | [0.1506, 0.1532] | — | — | — | — |
| iid_r07 | iid | 7 | 0.1612 | [0.1598, 0.1625] | — | — | — | — |
| iid_r08 | iid | 8 | 0.1730 | [0.1715, 0.1743] | — | — | — | — |
| iid_r09 | iid | 9 | 0.1829 | [0.1815, 0.1843] | — | — | — | — |
| iid_r10 | iid | 10 | 0.1920 | [0.1906, 0.1935] | — | — | — | — |

## Interpretation boundary

The reused zero-shot reference is Base AP50=0.5660, Novel AP50=0.6586.
P0-3 answers whether prompt-aligned visual features drift along the saved trajectories. It does not test whether drift causes Novel forgetting, whether one module causes drift, or whether FL heterogeneity is causal. Confounder-aware within-path and matched-adaptation association belongs to P0-4.

Generated figures: `p0_3_drift_trajectories.png`, `p0_3_scale_trajectories.png`
