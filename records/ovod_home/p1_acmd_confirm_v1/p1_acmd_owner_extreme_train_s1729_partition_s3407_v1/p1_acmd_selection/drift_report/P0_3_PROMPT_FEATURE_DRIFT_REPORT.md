# P0-3 Prompt-Aligned Feature Drift

**Evidence label:** descriptive mechanism screening, one training seed. This stage does not establish causality.

## What was measured

For a deterministic 2,000-image GT-free OV-COCO validation subset, the frozen zero-shot teacher selected its top-300 semantic positions by maximum All-65 pre-sigmoid prompt logit. Every student was compared at exactly the same image, feature-pyramid scale, and spatial position. The representation is `head.cv3 -> head.cv4.norm -> L2 normalize`, immediately before text similarity. Drift is `1 - cosine(student, teacher)`.

Top-K sensitivity is reported for K=50, 100, and 300. Image bootstrap intervals describe evaluation-subset uncertainty only; they are not uncertainty across training seeds.

## Compact checkpoint table (Top-300 overall)

| Checkpoint | Trajectory | Step | Drift | 95% image-bootstrap CI | Base AP50 | Novel AP50 | Base adaptation | Novel forgetting |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| extreme_r02 | extreme | 2 | 0.0954 | [0.0944, 0.0964] | — | — | — | — |
| extreme_r03 | extreme | 3 | 0.1115 | [0.1105, 0.1125] | — | — | — | — |
| extreme_r04 | extreme | 4 | 0.1256 | [0.1245, 0.1266] | — | — | — | — |
| extreme_r05 | extreme | 5 | 0.1384 | [0.1372, 0.1395] | — | — | — | — |
| extreme_r06 | extreme | 6 | 0.1513 | [0.1501, 0.1525] | — | — | — | — |
| extreme_r07 | extreme | 7 | 0.1626 | [0.1613, 0.1638] | — | — | — | — |
| extreme_r08 | extreme | 8 | 0.1720 | [0.1706, 0.1733] | — | — | — | — |
| extreme_r09 | extreme | 9 | 0.1830 | [0.1816, 0.1843] | — | — | — | — |
| extreme_r10 | extreme | 10 | 0.1927 | [0.1913, 0.1941] | — | — | — | — |
| extreme_r11 | extreme | 11 | 0.2032 | [0.2018, 0.2046] | — | — | — | — |
| extreme_r12 | extreme | 12 | 0.2119 | [0.2104, 0.2134] | — | — | — | — |

## Interpretation boundary

The reused zero-shot reference is Base AP50=0.5660, Novel AP50=0.6586.
P0-3 answers whether prompt-aligned visual features drift along the saved trajectories. It does not test whether drift causes Novel forgetting, whether one module causes drift, or whether FL heterogeneity is causal. Confounder-aware within-path and matched-adaptation association belongs to P0-4.

Generated figures: `p0_3_drift_trajectories.png`, `p0_3_scale_trajectories.png`
