# C2B YOLOv9 FedAvg Benchmark Report

Generated: 2026-06-04 22:26:20

## Experiment setup

- Source: Cityscapes trainval, target/eval: BDD100K val
- Model/framework: YOLOv9 detection + FedAvg
- Clients: 3, local epochs per client: 10, communication rounds: 6
- Dominant rule: small if small_ratio >= 0.30, otherwise argmax(medium, large); bbox size thresholds are 32^2 and 96^2 pixels.
- Note: BDD eval reports 73043 instances after YOLO duplicate-label filtering; raw BDD labels scanned here contain 73046 objects.

## Dataset size skew overview

| dataset | measure | bucket | count | percent |
| --- | --- | --- | --- | --- |
| city_trainval | image_level_dominant | small | 699 | 23.57% |
| city_trainval | image_level_dominant | medium | 1555 | 52.45% |
| city_trainval | image_level_dominant | large | 711 | 23.98% |
| city_trainval | image_level_dominant | no_object | 0 | 0.00% |
| city_trainval | object_bbox_size | small | 11434 | 21.79% |
| city_trainval | object_bbox_size | medium | 25571 | 48.74% |
| city_trainval | object_bbox_size | large | 15464 | 29.47% |
| bdd_val | image_level_dominant | small | 3536 | 67.25% |
| bdd_val | image_level_dominant | medium | 1251 | 23.79% |
| bdd_val | image_level_dominant | large | 446 | 8.48% |
| bdd_val | image_level_dominant | no_object | 25 | 0.48% |
| bdd_val | object_bbox_size | small | 32382 | 44.33% |
| bdd_val | object_bbox_size | medium | 27779 | 38.03% |
| bdd_val | object_bbox_size | large | 12882 | 17.64% |

## Client split summary

| exp | client | images | small | medium | large | no_obj |
| --- | --- | --- | --- | --- | --- | --- |
| size | client0 | 699 | 699 (100.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| size | client1 | 1555 | 0 (0.00%) | 1555 (100.00%) | 0 (0.00%) | 0 (0.00%) |
| size | client2 | 711 | 0 (0.00%) | 0 (0.00%) | 711 (100.00%) | 0 (0.00%) |
| random | client0 | 434 | 90 (20.74%) | 234 (53.92%) | 110 (25.35%) | 0 (0.00%) |
| random | client1 | 1211 | 306 (25.27%) | 617 (50.95%) | 288 (23.78%) | 0 (0.00%) |
| random | client2 | 1320 | 303 (22.95%) | 704 (53.33%) | 313 (23.71%) | 0 (0.00%) |
| balanced | client0 | 989 | 233 (23.56%) | 519 (52.48%) | 237 (23.96%) | 0 (0.00%) |
| balanced | client1 | 988 | 233 (23.58%) | 518 (52.43%) | 237 (23.99%) | 0 (0.00%) |
| balanced | client2 | 988 | 233 (23.58%) | 518 (52.43%) | 237 (23.99%) | 0 (0.00%) |

## Final BDD scores, global round 6

| experiment | P | R | mAP50 | mAP50-95 | instances |
| --- | --- | --- | --- | --- | --- |
| size | 0.5800 | 0.4050 | 0.4000 | 0.2320 | 73043 |
| random | 0.5580 | 0.3840 | 0.3960 | 0.2270 | 73043 |
| balanced | 0.5800 | 0.3760 | 0.3880 | 0.2240 | 73043 |

## Short interpretation

- Size-FL is the best of the three in this run: mAP50=0.4000 and mAP50-95=0.2320 on BDD.
- Random-FL is very close: mAP50=0.3960 and mAP50-95=0.2250. The margin is small, so one seed is not enough to claim a strong win.
- Balanced-FL is slightly lower: mAP50=0.3880 and mAP50-95=0.2240.
- This ordering is plausible because BDD val is much more small-dominant at image level than Cityscapes, while Size-FL explicitly isolates small/medium/large-heavy clients.
- The train class has only 8 BDD instances, so its per-class score is unstable and should not drive conclusions.

## Suggested next steps

- Run at least 3 seeds for each split and report mean/std.
- Compare current FedAvg with sample-count-weighted FedAvg, especially because Size-FL clients have 699/1555/711 images.
- Add a centralized City source-only baseline and a non-FL YOLOv9 baseline evaluated on BDD.
- If BDD is meant to be a held-out target test set, avoid using BDD val for per-client model selection and keep it final-eval only.
- Inspect duplicate labels and optionally clean them once, so raw dataset stats and YOLO eval instance counts match exactly.

## Files in this package

- `data/*.csv`: split stats, object-size skew, final BDD metrics, and client training results.
- `plots/bdd_eval/*`: final BDD eval curves/confusion matrices/sample predictions.
- `plots/client_training/*`: small training result plots copied from client runs when available.
- Large model files (`.pt`, `.pth`, `.onnx`, `.engine`) and W&B run folders are intentionally excluded.
