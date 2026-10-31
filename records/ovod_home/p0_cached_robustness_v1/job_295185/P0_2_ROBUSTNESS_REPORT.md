# P0-2 Cached Robustness Validation

**Screening decision: `GO-SEMANTIC-RANKING`**

This stage reused P0-1 compact caches only. No model inference, training, checkpoint selection, or /work write occurred.

## Novel pipeline

| Endpoint | Raw R50 | Rank@100 | Rank@300 | Rank@1000 | NMS spatial | NMS correct |
|---|---:|---:|---:|---:|---:|---:|
| zero_shot | 0.9553 | 0.7462 | 0.8878 | 0.9446 | 0.9358 | 0.8736 |
| central | 0.9443 | 0.4544 | 0.7145 | 0.8854 | 0.7966 | 0.5323 |
| fl_iid | 0.9520 | 0.5847 | 0.8258 | 0.9332 | 0.8896 | 0.7294 |
| dirichlet_severe | 0.9518 | 0.5932 | 0.8223 | 0.9304 | 0.8819 | 0.7466 |
| owner_extreme | 0.9502 | 0.6021 | 0.8265 | 0.9299 | 0.8773 | 0.7597 |

## Cross-class robustness

| Endpoint | Classes with Top-1 decline | Classes with cosine-margin decline | Macro Top-1 loss [95% CI] | Macro cosine-margin loss [95% CI] |
|---|---:|---:|---:|---:|
| central | 17/17 | 17/17 | 0.3817 [0.3613, 0.4022] | 0.0821 [0.0788, 0.0852] |
| fl_iid | 17/17 | 17/17 | 0.2062 [0.1878, 0.2252] | 0.0438 [0.0410, 0.0466] |
| dirichlet_severe | 17/17 | 17/17 | 0.1683 [0.1500, 0.1887] | 0.0367 [0.0342, 0.0393] |
| owner_extreme | 17/17 | 17/17 | 0.1778 [0.1574, 0.1979] | 0.0344 [0.0316, 0.0372] |

## Interpretation guardrails

- Localization is triggered only by per-model raw box geometry; fixed-anchor survival is anchor migration diagnostics only.
- Rank and normalized cosine-margin changes distinguish discrimination drift from a sigmoid calibration shift.
- Paired bootstrap resamples images, not boxes or checkpoints. It measures evaluation-set uncertainty only.
- Per-class macro and leave-one-class-out results test whether frequent classes dominate the conclusion.
- Absolute fixed-anchor endpoint means are survivor-conditioned and descriptive only; all semantic decisions use same-GT paired losses on each endpoint's fixed-common cohort.
- ECE/NLL are marked unavailable because the cache lacks full top-class confidence and stores independent sigmoid scores; correct probability alone is not a valid multiclass calibration estimate.
- Object-size tables are paired descriptive point estimates with support flags only; P0-2 does not apply a size-specific gate without stratified confidence intervals.
- P0-2 is still single-seed endpoint screening, not a final causal or reproducibility claim.
- The four adapted endpoints are consistency paths sharing one evaluation set, not four independent replications.

## Gate counts

- Semantic paths: 4
- Ranking paths: 4
- Localization paths: 0
