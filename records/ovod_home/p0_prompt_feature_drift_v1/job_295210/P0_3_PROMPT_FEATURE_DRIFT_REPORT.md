# P0-3 Prompt-Aligned Feature Drift

**Evidence label:** descriptive mechanism screening, one training seed. This stage does not establish causality.

## What was measured

For a deterministic 2,000-image GT-free OV-COCO validation subset, the frozen zero-shot teacher selected its top-300 semantic positions by maximum All-65 pre-sigmoid prompt logit. Every student was compared at exactly the same image, feature-pyramid scale, and spatial position. The representation is `head.cv3 -> head.cv4.norm -> L2 normalize`, immediately before text similarity. Drift is `1 - cosine(student, teacher)`.

Top-K sensitivity is reported for K=50, 100, and 300. Image bootstrap intervals describe evaluation-subset uncertainty only; they are not uncertainty across training seeds.

## Compact checkpoint table (Top-300 overall)

| Checkpoint | Trajectory | Step | Drift | 95% image-bootstrap CI | Base AP50 | Novel AP50 | Base adaptation | Novel forgetting |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| central_epoch0 | central | 0 | 0.1739 | [0.1723, 0.1754] | — | — | — | — |
| central_epoch3 | central | 3 | 0.2227 | [0.2211, 0.2241] | — | — | — | — |
| central_epoch6 | central | 6 | 0.2396 | [0.2380, 0.2411] | — | — | — | — |
| central_epoch9 | central | 9 | 0.2510 | [0.2493, 0.2525] | — | — | — | — |
| central_final | central | 12 | 0.2551 | [0.2534, 0.2567] | 0.6590 | 0.3630 | 0.0930 | 0.2956 |
| iid_r01 | iid | 1 | 0.0768 | [0.0759, 0.0778] | 0.6176 | 0.6423 | 0.0516 | 0.0163 |
| iid_r02 | iid | 2 | 0.0966 | [0.0956, 0.0976] | 0.6271 | 0.6345 | 0.0611 | 0.0240 |
| iid_r03 | iid | 3 | 0.1136 | [0.1124, 0.1147] | 0.6306 | 0.6252 | 0.0646 | 0.0334 |
| iid_r04 | iid | 4 | 0.1258 | [0.1246, 0.1269] | 0.6325 | 0.6130 | 0.0665 | 0.0456 |
| iid_r05 | iid | 5 | 0.1394 | [0.1382, 0.1406] | 0.6304 | 0.6069 | 0.0644 | 0.0517 |
| iid_r06 | iid | 6 | 0.1512 | [0.1499, 0.1524] | 0.6320 | 0.5876 | 0.0660 | 0.0709 |
| iid_r07 | iid | 7 | 0.1599 | [0.1586, 0.1612] | 0.6272 | 0.5751 | 0.0612 | 0.0834 |
| iid_r08 | iid | 8 | 0.1721 | [0.1707, 0.1734] | 0.6255 | 0.5694 | 0.0595 | 0.0892 |
| iid_r09 | iid | 9 | 0.1823 | [0.1809, 0.1836] | 0.6229 | 0.5483 | 0.0569 | 0.1103 |
| iid_r10 | iid | 10 | 0.1911 | [0.1896, 0.1925] | 0.6186 | 0.5320 | 0.0526 | 0.1266 |
| iid_r11 | iid | 11 | 0.2008 | [0.1992, 0.2022] | 0.6162 | 0.5192 | 0.0502 | 0.1393 |
| iid_r12 | iid | 12 | 0.2101 | [0.2085, 0.2115] | 0.6148 | 0.5156 | 0.0488 | 0.1430 |
| severe_r01 | severe | 1 | 0.0791 | [0.0781, 0.0801] | 0.6043 | 0.6480 | 0.0383 | 0.0106 |
| severe_r02 | severe | 2 | 0.0960 | [0.0950, 0.0970] | 0.6150 | 0.6401 | 0.0490 | 0.0184 |
| severe_r03 | severe | 3 | 0.1106 | [0.1096, 0.1116] | 0.6189 | 0.6307 | 0.0529 | 0.0279 |
| severe_r04 | severe | 4 | 0.1247 | [0.1236, 0.1258] | 0.6195 | 0.6156 | 0.0536 | 0.0429 |
| severe_r05 | severe | 5 | 0.1360 | [0.1349, 0.1372] | 0.6181 | 0.6058 | 0.0521 | 0.0527 |
| severe_r06 | severe | 6 | 0.1481 | [0.1470, 0.1493] | 0.6171 | 0.5978 | 0.0511 | 0.0607 |
| severe_r07 | severe | 7 | 0.1595 | [0.1583, 0.1607] | 0.6157 | 0.5864 | 0.0497 | 0.0721 |
| severe_r08 | severe | 8 | 0.1715 | [0.1702, 0.1727] | 0.6137 | 0.5721 | 0.0477 | 0.0865 |
| severe_r09 | severe | 9 | 0.1806 | [0.1792, 0.1819] | 0.6113 | 0.5563 | 0.0454 | 0.1023 |
| severe_r10 | severe | 10 | 0.1891 | [0.1878, 0.1904] | 0.6076 | 0.5502 | 0.0416 | 0.1084 |
| severe_r11 | severe | 11 | 0.1992 | [0.1978, 0.2006] | 0.6066 | 0.5252 | 0.0406 | 0.1334 |
| severe_r12 | severe | 12 | 0.2086 | [0.2071, 0.2099] | 0.6037 | 0.5157 | 0.0377 | 0.1429 |
| extreme_r01 | extreme | 1 | 0.0752 | [0.0743, 0.0762] | 0.5920 | 0.6490 | 0.0260 | 0.0096 |
| extreme_r02 | extreme | 2 | 0.0945 | [0.0935, 0.0955] | 0.6002 | 0.6341 | 0.0342 | 0.0245 |
| extreme_r03 | extreme | 3 | 0.1110 | [0.1099, 0.1120] | 0.6029 | 0.6270 | 0.0369 | 0.0315 |
| extreme_r04 | extreme | 4 | 0.1257 | [0.1246, 0.1269] | 0.6033 | 0.6186 | 0.0373 | 0.0399 |
| extreme_r05 | extreme | 5 | 0.1393 | [0.1381, 0.1405] | 0.6043 | 0.6040 | 0.0383 | 0.0546 |
| extreme_r06 | extreme | 6 | 0.1498 | [0.1486, 0.1510] | 0.6054 | 0.5900 | 0.0394 | 0.0685 |
| extreme_r07 | extreme | 7 | 0.1611 | [0.1598, 0.1623] | 0.6078 | 0.5801 | 0.0418 | 0.0784 |
| extreme_r08 | extreme | 8 | 0.1751 | [0.1737, 0.1764] | 0.6042 | 0.5595 | 0.0383 | 0.0991 |
| extreme_r09 | extreme | 9 | 0.1859 | [0.1846, 0.1872] | 0.6017 | 0.5517 | 0.0357 | 0.1069 |
| extreme_r10 | extreme | 10 | 0.1934 | [0.1920, 0.1948] | 0.6015 | 0.5418 | 0.0355 | 0.1167 |
| extreme_r11 | extreme | 11 | 0.2052 | [0.2038, 0.2066] | 0.6005 | 0.5251 | 0.0345 | 0.1334 |
| extreme_r12 | extreme | 12 | 0.2124 | [0.2109, 0.2137] | 0.5961 | 0.5192 | 0.0301 | 0.1394 |

## Interpretation boundary

The reused zero-shot reference is Base AP50=0.5660, Novel AP50=0.6586.
P0-3 answers whether prompt-aligned visual features drift along the saved trajectories. It does not test whether drift causes Novel forgetting, whether one module causes drift, or whether FL heterogeneity is causal. Confounder-aware within-path and matched-adaptation association belongs to P0-4.

Generated figures: `p0_3_drift_trajectories.png`, `p0_3_scale_trajectories.png`
