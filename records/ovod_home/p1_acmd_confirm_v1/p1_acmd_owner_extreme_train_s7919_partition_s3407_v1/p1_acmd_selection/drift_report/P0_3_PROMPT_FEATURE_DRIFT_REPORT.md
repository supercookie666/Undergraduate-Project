# P0-3 Prompt-Aligned Feature Drift

**Evidence label:** descriptive mechanism screening, one training seed. This stage does not establish causality.

## What was measured

For a deterministic 2,000-image GT-free OV-COCO validation subset, the frozen zero-shot teacher selected its top-300 semantic positions by maximum All-65 pre-sigmoid prompt logit. Every student was compared at exactly the same image, feature-pyramid scale, and spatial position. The representation is `head.cv3 -> head.cv4.norm -> L2 normalize`, immediately before text similarity. Drift is `1 - cosine(student, teacher)`.

Top-K sensitivity is reported for K=50, 100, and 300. Image bootstrap intervals describe evaluation-subset uncertainty only; they are not uncertainty across training seeds.

## Compact checkpoint table (Top-300 overall)

| Checkpoint | Trajectory | Step | Drift | 95% image-bootstrap CI | Base AP50 | Novel AP50 | Base adaptation | Novel forgetting |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| extreme_r02 | extreme | 2 | 0.0942 | [0.0931, 0.0952] | — | — | — | — |
| extreme_r03 | extreme | 3 | 0.1113 | [0.1102, 0.1124] | — | — | — | — |
| extreme_r04 | extreme | 4 | 0.1249 | [0.1237, 0.1260] | — | — | — | — |
| extreme_r05 | extreme | 5 | 0.1379 | [0.1367, 0.1391] | — | — | — | — |
| extreme_r06 | extreme | 6 | 0.1498 | [0.1485, 0.1510] | — | — | — | — |
| extreme_r07 | extreme | 7 | 0.1615 | [0.1601, 0.1627] | — | — | — | — |
| extreme_r08 | extreme | 8 | 0.1705 | [0.1692, 0.1719] | — | — | — | — |
| extreme_r09 | extreme | 9 | 0.1845 | [0.1832, 0.1859] | — | — | — | — |
| extreme_r10 | extreme | 10 | 0.1929 | [0.1915, 0.1943] | — | — | — | — |
| extreme_r11 | extreme | 11 | 0.2018 | [0.2004, 0.2032] | — | — | — | — |

## Interpretation boundary

The reused zero-shot reference is Base AP50=0.5660, Novel AP50=0.6586.
P0-3 answers whether prompt-aligned visual features drift along the saved trajectories. It does not test whether drift causes Novel forgetting, whether one module causes drift, or whether FL heterogeneity is causal. Confounder-aware within-path and matched-adaptation association belongs to P0-4.

Generated figures: `p0_3_drift_trajectories.png`, `p0_3_scale_trajectories.png`
