# Stanford Cars Model-189 / FL-OVOD

This directory contains the new Stanford Cars experiment.  It is independent
of the previous `OVOD` experiment.  Images and labels stay in
`${DATA_ROOT}/stanford_car_model189`; only compact reports,
curves, and the selected final checkpoint are written below `results/` in
`$HOME`.

## Protocol

* **E0**: the original unfused `yoloe-v8l-seg-det.pt` is evaluated with the
  189 Model vocabulary, COCO-80 vocabulary, and miniLVIS vocabulary.
* **E1 (H1+H2)**: the same checkpoint is centrally fine-tuned on Model-189 for
  20 epochs with 4 GPUs, global batch 64, then evaluated on all three sets.
* **E3 (H3 method baseline)**: four IID client views, one GPU/client, one local
  epoch per round, 20 rounds, sample-weighted strict FedAvg, followed by the
  same three evaluations each round.  A single W&B run contains all rounds.

All evaluation calls set the text vocabulary at runtime and keep `fuse=False`;
no fixed-class head is exported or rebuilt.  Client weights and temporary
prediction JSONs are removed after each successful round.  The persistent FL
record is `results/fl_iid/fl_metrics.jsonl` plus the W&B run.

## Submission order

Run from `${YOLOE_FRAMEWORK_ROOT}/stanford_car` on a login node:

```bash
PREP_JOB=$(sbatch --parsable jobs/00_prepare_model189.slurm)
echo "PREP_JOB=${PREP_JOB}"

E0E1_JOB=$(sbatch --parsable --dependency=afterok:${PREP_JOB} jobs/run_e0_e1_model189.slurm)
echo "E0E1_JOB=${E0E1_JOB}"

E3_JOB=$(sbatch --parsable --dependency=afterok:${E0E1_JOB} jobs/run_e3_fl_iid_model189.slurm)
echo "E3_JOB=${E3_JOB}"
```

The dependency chain prevents training from starting before preparation and
prevents FL from starting before the central E0/E1 baseline exists.  Slurm
does the computation on allocated nodes; the login node only submits jobs.
