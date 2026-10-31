# YOLOE multi-source car-only federated PE linear probing

## Research protocol

- Client 1: Cityscapes
- Client 2: KITTI
- Client 3: Sim10K
- Unseen target: BDD100K validation
- Evaluation category: car
- Equal client size: 2,372 training and 500 local-validation images
- Seed: 114160
- BDD labels/images are not used for training or model selection

Car-only is intentional. Sim10K supplies car annotations; forcing an eight-class
label space would incorrectly treat unannotated objects as background. This
first experiment isolates domain skew from label-space and quantity skew.

## Model and federated settings

- Initial model: `yoloe-v8l-seg-det.pt`
- Text PE recipe
- No LoRA
- Official YOLOE PE linear probing: only the final prompt/class projection
  convs are trainable
- FedAvg with uniform client weights
- 30 local epochs, 6 rounds
- Image size 640, batch 32 per client
- AdamW, learning rate 0.001
- Three clients train concurrently on three H200 GPUs

## W&B

- Project: `yoloe_fl_multisource_car_pe`
- Group: experiment ID
- Client runs: `<EXP_ID>_city_rN`, `<EXP_ID>_kitti_rN`, `<EXP_ID>_sim10k_rN`
- Separate aggregation and BDD evaluation runs
- Full model checkpoints are not uploaded to W&B

## Sim10K placement

The preparation job is intentionally offline and never downloads data. Put
either the extracted Sim10K dataset or both official archives below:

```text
${WORK_ROOT}/sim10k/
  repro_10k_images.tar.gz
  repro_10k_annotations.tar.gz
```

Archive extensions may also be `.tgz`, and the files may be placed one level
below `sim10k/`. If the dataset is already extracted, the job searches below
`SIM10K_ROOT` for `JPEGImages/` and `Annotations/`. It then converts all three
clients to a consistent car-only YOLO representation and uses symlinks for
images.

## Submit

```bash
cd ${YOLOE_FRAMEWORK_ROOT}
PREP_JOB=$(sbatch --parsable src/prepare_multisource_car.slurm)
EXP_ID=yoloe_ms_car_pe_v1 \
sbatch --dependency=afterok:${PREP_JOB} src/run_multisource_car_pe.slurm
```

If your downloaded Sim10K is elsewhere under your own `/work`, override its
root without editing the scripts:

```bash
cd ${YOLOE_FRAMEWORK_ROOT}
PREP_JOB=$(sbatch --parsable \
  --export=ALL,SIM10K_ROOT=${WORK_ROOT}/your_sim10k_path \
  src/prepare_multisource_car.slurm)
EXP_ID=yoloe_ms_car_pe_v1 \
sbatch --dependency=afterok:${PREP_JOB} src/run_multisource_car_pe.slurm
```

Outputs are stored under:

```text
${WORK_ROOT}/yoloe_ms_car_pe_fl/<EXP_ID>/
```

The final comparison is:

```text
bdd_eval/zero_shot_car/summary.json
bdd_eval/global_round_6_bdd_car/summary.json
```
