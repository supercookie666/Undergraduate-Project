# C2B YOLOv9 Nano4 Results Summary

- Run tag: `nano4_h200_50e_b192_8gpu`
- Run root: `${YOLOV9_REPO}/fed_c2b_runs/nano4_h200_50e_b192_8gpu`
- Source/client validation: City val
- Target evaluation: BDD val
- Rounds: size=5, random=6, balanced=6
- Large model files excluded (`.pt`, `.pth`, `.onnx`, `.engine`, `.sif`).

## BDD Global-Round Metrics

| experiment | global_round | precision | recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| balanced | 1 | 0.6000 | 0.3850 | 0.4080 | 0.2350 |
| balanced | 2 | 0.5800 | 0.3930 | 0.4030 | 0.2320 |
| balanced | 3 | 0.5720 | 0.4110 | 0.4050 | 0.2330 |
| balanced | 4 | 0.5770 | 0.4100 | 0.4020 | 0.2310 |
| balanced | 5 | 0.5690 | 0.4080 | 0.3970 | 0.2280 |
| balanced | 6 | 0.5710 | 0.4200 | 0.3940 | 0.2260 |
| random | 1 | 0.5920 | 0.3910 | 0.4080 | 0.2360 |
| random | 2 | 0.5900 | 0.3940 | 0.4100 | 0.2380 |
| random | 3 | 0.5860 | 0.3930 | 0.4080 | 0.2360 |
| random | 4 | 0.5850 | 0.3910 | 0.4030 | 0.2320 |
| random | 5 | 0.5740 | 0.4060 | 0.3960 | 0.2280 |
| random | 6 | 0.5710 | 0.4020 | 0.3910 | 0.2250 |
| size | 1 | 0.5830 | 0.4150 | 0.4130 | 0.2390 |
| size | 2 | 0.6060 | 0.3910 | 0.4120 | 0.2410 |
| size | 3 | 0.5960 | 0.3910 | 0.4070 | 0.2370 |
| size | 4 | 0.5760 | 0.4130 | 0.4020 | 0.2340 |
| size | 5 | 0.5680 | 0.4120 | 0.3980 | 0.2310 |

## CSV Files

- `csv/client_epoch_metrics_long.csv`: all epochs for every client-round.
- `csv/client_round_final_metrics.csv`: final epoch per client-round.
- `csv/client_round_best_metrics.csv`: best epoch per client-round by City-val mAP50-95.
- `csv/bdd_global_round_metrics.csv`: BDD all-class metric per global round.
- `csv/bdd_global_round_per_class_metrics.csv`: BDD per-class metric per global round.
- `csv/missing_client_results.csv`: should be empty unless a client result is missing.

## Visual Outputs

`figures/<experiment>/bdd_eval/global_round_N/` contains confusion matrix, PR/P/R/F1 curves, and validation batch preview images.
