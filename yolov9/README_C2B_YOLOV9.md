# C2B YOLOv9 FedAvg Benchmark

This setup prepares three Cityscapes-to-BDD federated detection experiments:

- `random`: Cityscapes trainval images shuffled into 3 clients.
- `size`: client0 small-heavy, client1 medium-heavy, client2 large-heavy.
- `balanced`: each dominant-size bucket is evenly split across 3 clients.

Dominant-size rule:

- bbox area `< 32^2`: small
- `32^2 <= area < 96^2`: medium
- `area >= 96^2`: large
- image dominant: small if `small_ratio >= 0.30`, otherwise medium/large argmax.

Generated data stays under `${WORK_ROOT}/c2b_yolov9_feddata` and uses symlinks to the original images.

Run preparation:

```bash
cd ${YOLOV9_REPO}
${CONDA_ROOT}/envs/yolov9/bin/python scripts/prepare_c2b_partitions.py --overwrite
```

Submit all three experiments:

```bash
cd ${YOLOV9_REPO}
sbatch scripts/run_c2b_fedavg.slurm
```

The Slurm script defaults to:

```bash
SIF=${HOME_ROOT}/yolo9t2_ngc2306_20241226.sif
USE_SIF=1
WANDB_PROJECT=c2b_yolov9_fedavg
```

Run only one experiment:

```bash
EXPERIMENTS=random sbatch scripts/run_c2b_fedavg.slurm
EXPERIMENTS=size sbatch scripts/run_c2b_fedavg.slurm
EXPERIMENTS=balanced sbatch scripts/run_c2b_fedavg.slurm
```

Local outputs are separated under `fed_c2b_runs/<experiment>/`.
W&B logging is best-effort and grouped by experiment under project `c2b_yolov9_fedavg`.

The SIF currently needs `${HOME_ROOT}/sif_pydeps` on `PYTHONPATH` because
its bundled OpenCV was built against NumPy 1.x while the image contains NumPy 2.x.
The Slurm script exports this automatically.
