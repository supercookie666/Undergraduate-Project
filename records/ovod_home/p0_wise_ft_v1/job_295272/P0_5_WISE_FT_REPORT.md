# P0-5 WiSE-FT Diagnostic

## 判定：INCONCLUSIVE

The two endpoint paths or matched-Base comparisons disagree; no expensive controller should be trained from this single-seed screen.

本階段固定 Central-final 與 FL-IID-r12 endpoint，只改變權重插值 alpha；結果是單一 seed 的描述性 intervention screening，不是因果證明。

## WiSE points

| Path | alpha | Base AP50 | Novel AP50 | H-AP50 | Base adaptation | Novel forgetting | Drift K300 | ES dominated |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| central | 0.00 | 0.5660 | 0.6586 | 0.6088 | 0.0000 | 0.0000 | 0.0000 | NO |
| central | 0.25 | 0.6144 | 0.6463 | 0.6299 | 0.0484 | 0.0123 | 0.0374 | NO |
| central | 0.50 | 0.6454 | 0.5992 | 0.6214 | 0.0794 | 0.0594 | 0.1057 | NO |
| central | 0.75 | 0.6588 | 0.5029 | 0.5704 | 0.0928 | 0.1557 | 0.1799 | NO |
| central | 1.00 | 0.6590 | 0.3630 | 0.4681 | 0.0930 | 0.2956 | 0.2551 | NO |
| iid | 0.00 | 0.5660 | 0.6586 | 0.6088 | 0.0000 | 0.0000 | 0.0000 | NO |
| iid | 0.25 | 0.5995 | 0.6508 | 0.6241 | 0.0335 | 0.0078 | 0.0204 | NO |
| iid | 0.50 | 0.6174 | 0.6247 | 0.6210 | 0.0514 | 0.0338 | 0.0691 | YES |
| iid | 0.75 | 0.6225 | 0.5831 | 0.6021 | 0.0565 | 0.0755 | 0.1346 | YES |
| iid | 1.00 | 0.6148 | 0.5156 | 0.5608 | 0.0488 | 0.1430 | 0.2101 | YES |

## Interpolation association

| Path | K | rho(alpha, drift) | rho(alpha, forgetting) | rho(drift, forgetting) | drift edges | joint edges |
|---|---:|---:|---:|---:|---:|---:|
| central | 50 | 1.0000 | 1.0000 | 1.0000 | 4/4 | 4/4 |
| central | 100 | 1.0000 | 1.0000 | 1.0000 | 4/4 | 4/4 |
| central | 300 | 1.0000 | 1.0000 | 1.0000 | 4/4 | 4/4 |
| iid | 50 | 1.0000 | 1.0000 | 1.0000 | 4/4 | 4/4 |
| iid | 100 | 1.0000 | 1.0000 | 1.0000 | 4/4 | 4/4 |
| iid | 300 | 1.0000 | 1.0000 | 1.0000 | 4/4 | 4/4 |

## Gate boundary

- GO additionally requires an interior point on both paths that retains at least 80% endpoint Base adaptation, reduces endpoint forgetting by at least 30%, and improves Novel AP50 by at least 0.005 over early stopping at matched Base adaptation (caliper 0.002) with lower drift.
- A WiSE point that merely moves toward zero-shot but is dominated by an existing early checkpoint is not a successful semantic-retention intervention.
- Alpha was fixed before evaluation; Novel AP50 was not used to add or retune interpolation points.

Generated figure: `p0_5_wise_curves.png`
