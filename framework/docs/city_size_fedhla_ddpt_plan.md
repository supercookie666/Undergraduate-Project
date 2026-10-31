# City size-skew YOLOE + DDPT + FedHLA plan

## Goal

Professor's question:

> Cityscapes YOLOE text-prompt training improves BDD car mAP50 from about 60.66 to 66.02. If Cityscapes is split into three size-skew clients (small / medium / large dominant), can federated training further improve over 66.02?

## Experiment design

- Source: Cityscapes VOC, car-only
- Clients:
  - `city_small`: small-object dominant images
  - `city_medium`: medium-object dominant images
  - `city_large`: large-object dominant images
- Target: BDD100K val, car-only
- Object-size rule:
  - small: bbox area `< 32^2`
  - medium: `32^2 <= area < 96^2`
  - large: `area >= 96^2`
  - image dominant: small if small ratio `>= 0.30`, otherwise argmax of medium/large
- Model: YOLOE `yoloe-v8l-seg-det.pt`
- Client training: YOLOE text-prompt PE linear probing, no LoRA
- Server aggregation: FedHLA, adapted from `fl_yolo_slurm-da`
- Client-side stabilization: DDPT-style dynamic `close_mosaic` using previous-round d_BN records

## Head-mismatch fix

The previous multi-source experiment aggregated 1-class client checkpoints into a 512-shape YOLOE text-prompt template, producing:

```text
[WARN] Skipped 6 incompatible keys while loading aggregated state.
model.22.cv3.* shape (1, ...) != (512, ...)
```

This version avoids that by creating a round-0 prompt-initialized checkpoint:

```text
PROMPT_INIT_WEIGHTS=${WORK_ROOT}/yoloe_city_size_car_fedhla/_shared/yoloe_v8l_car_prompt_init.pt
```

All clients and server rounds start from this car-prompt checkpoint, so the class/prompt head shape is consistent. `server_aggregate.py` also has a full-checkpoint shape fallback that saves with a client-compatible template if another mismatch appears.

## Commands

Prepare dataset:

```bash
cd ${YOLOE_FRAMEWORK_ROOT}
sbatch src/prepare_city_size_car.slurm
```

Run FedHLA + DDPT:

```bash
cd ${YOLOE_FRAMEWORK_ROOT}
EXP_ID=yoloe_city_size_car_fedhla_ddpt_30e_v1 sbatch src/run_city_size_car_fedhla_ddpt.slurm
```

Optional post-run diagnostics:

```bash
cd ${YOLOE_FRAMEWORK_ROOT}
EXP_ID=yoloe_city_size_car_fedhla_ddpt_30e_v1 sbatch src/eval_city_size_car_diagnostics.slurm
```

Expected main outputs:

```text
${WORK_ROOT}/yoloe_city_size_car/summary.json
${WORK_ROOT}/yoloe_city_size_car_fedhla/yoloe_city_size_car_fedhla_ddpt_30e_v1/
${WORK_ROOT}/yoloe_city_size_car_fedhla/yoloe_city_size_car_fedhla_ddpt_30e_v1/bdd_eval/diagnostic_bdd_summary.csv
```
