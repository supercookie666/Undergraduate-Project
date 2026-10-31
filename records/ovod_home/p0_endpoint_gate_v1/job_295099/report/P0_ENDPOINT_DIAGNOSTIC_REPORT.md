# P0 Endpoint Forgetting Decomposition

**Internal screening decision: `GO-MIXED`**

Formal All-65 AP was reused only after checkpoint/annotation/inference-manifest SHA audit. No training and no formal AP rerun occurred.

## Novel endpoint summary

| Endpoint | Raw R50 | Ranked@300 R50 | NMS spatial R50 | NMS correct-label R50 | Own top-1 | Fixed top-1 | Fixed survival |
|---|---:|---:|---:|---:|---:|---:|---:|
| zero_shot | 0.9553 | 0.8878 | 0.9358 | 0.8736 | 0.8111 | 0.8111 | 1.0000 |
| central | 0.9443 | 0.7145 | 0.7966 | 0.5323 | 0.4405 | 0.4322 | 0.8357 |
| fl_iid | 0.9520 | 0.8258 | 0.8896 | 0.7294 | 0.6183 | 0.6151 | 0.8899 |
| dirichlet_severe | 0.9518 | 0.8223 | 0.8819 | 0.7466 | 0.6416 | 0.6475 | 0.8924 |
| owner_extreme | 0.9502 | 0.8265 | 0.8773 | 0.7597 | 0.6479 | 0.6527 | 0.8867 |

## Statistical interpretation

Paired image bootstrap intervals quantify evaluation-set uncertainty only. Checkpoints within one training path are not treated as independent replicates.

- **central:** fixed-cohort semantic top-1 drop 0.3794 (95% CI 0.3605, 0.3984); raw-R50 drop 0.0109 (95% CI 0.0050, 0.0174).
- **fl_iid:** fixed-cohort semantic top-1 drop 0.2036 (95% CI 0.1880, 0.2196); raw-R50 drop 0.0033 (95% CI -0.0011, 0.0078).
- **dirichlet_severe:** fixed-cohort semantic top-1 drop 0.1687 (95% CI 0.1522, 0.1854); raw-R50 drop 0.0035 (95% CI -0.0006, 0.0077).
- **owner_extreme:** fixed-cohort semantic top-1 drop 0.1680 (95% CI 0.1512, 0.1848); raw-R50 drop 0.0050 (95% CI 0.0004, 0.0096).

## Scope

This is a single-seed endpoint diagnostic. It screens the next mechanism experiment; it is not final causal evidence and does not authorize a full training run by itself.
