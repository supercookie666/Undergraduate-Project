# YOLOE OV-COCO Prompt-Retention Feasibility Suite

This directory implements the first feasibility stage of **Preserving
Open-Vocabulary Generalization under Heterogeneous Federated Fine-Tuning**.
YOLOE is used as a representative text-prompt OVOD model; only Text Prompt
mode is used.

## Fixed remote paths

- Code: `${YOLOE_FRAMEWORK_ROOT}/OVOD`
- THU-MIG YOLOE: `${YOLOE_REPO}`
- Raw COCO (note `datasets`, plural): `${DATA_ROOT}/coco`
- Prepared OV-COCO: `${DATA_ROOT}/ovcoco_yoloe`
- Central/zero-shot outputs: `${OVOD_CENTRAL_RESULTS}`
- Compact FL outputs: `${OVOD_FL_RESULTS}`
  (global checkpoints, metrics, curves, manifests, and logs are retained;
  redundant client checkpoints and merged prediction JSON are removed only
  after each round is durably complete)
- FL W&B layout: exactly four projects:
  `ovod_fl_ovcoco_iid`, `ovod_fl_ovcoco_noniid_mild`,
  `ovod_fl_ovcoco_noniid_medium`, and `ovod_fl_ovcoco_noniid_severe`.
  Each project contains `round_NNNN_client_0..3` runs grouped by round plus one
  global FedAvg run for aggregation and Base/Novel/All curves. The Ultralytics
  callback is disabled only for clients so output paths can never become
  accidental W&B project names; verified CSV curves are uploaded explicitly.
- Starting checkpoint: `${YOLOE_REPO}/yoloe-v8l-seg-det.pt`

Every job uses Slurm account `${SLURM_ACCOUNT}`.  The assistant writes and uploads
scripts, but the user submits every job.

The active run tag is `v2`.  The failed pre-inference `exp01 ... v1` directory
is retained as failure provenance and is never reused or overwritten.

## What `00_prepare` does

The installed data is standard COCO 2017, not an already processed OV-COCO
tree.  The preparation job therefore:

1. derives the six standard `ovd_ins_{train,val}2017_{b,t,all}.json` files
   using the official OVR-CNN/RegionCLIP 48 Base / 17 Novel class lists;
2. constructs the centralized Base-train/Base-val YOLO layout;
3. partitions Base train images atomically into four clients;
4. creates the raw MobileCLIP embedding caches required by YOLOE
   `RandomLoadText`;
5. blocks training unless all integrity and distribution audits pass.

The `yoloe` environment does not include `pycocotools`.  Preparation verifies
the SHA256 of a pinned CPython 3.10 Linux wheel bundled under `vendor/`, then
installs it offline into `${WORK_ROOT}/ovod_python_deps`.  Login-node
package installation and compute-node network access are not required.
The six split JSONs are resumable only when their report, raw-input hashes,
output hashes, class lists, and expected counts all validate.  Non-positive
COCO boxes are excluded from the Base training universe and recorded in the
partition audit, matching the declared `w > 0, h > 0` filter contract.

An image is the indivisible unit: all eligible Base boxes in that image stay
with one client.  No "primary class" is assigned.  Novel/All/validation
annotations and image pixels are never read by the partition algorithm.

| Condition | Method | Dirichlet alpha |
|---|---|---:|
| `iid` | exact-capacity second-order multilabel stratification | — |
| `noniid_mild` | constrained multilabel Dirichlet | 10 |
| `noniid_medium` | constrained multilabel Dirichlet | 1 |
| `noniid_severe` | constrained multilabel Dirichlet | 0.1 |

All four clients differ by at most one image.  Audit output includes achieved
presence severity, target total variation, client/global JSD, category
coverage, instance distributions, co-occurrence distributions, assignment
hashes, and zero-overlap/complete-union checks.  A failed strict audit exits
nonzero and must not be bypassed for a reported experiment.

## Experiments

| Job | Purpose | Compute |
|---|---|---|
| `exp01` | original pretrain, generalized All-65 zero-shot Base/Novel/All | 1 node, 4 GPUs |
| `exp02` | centralized Base fine-tune, then generalized evaluation | 1 node, 4-GPU DDP |
| `exp03` | H0 A(3 words) -> B(5 words) -> A integrity test | 1 node, 1 GPU |
| `exp04` | four-client FedAvg, IID | 1 node, 4 GPUs |
| `exp05` | four-client FedAvg, mild Non-IID | 1 node, 4 GPUs |
| `exp06` | four-client FedAvg, medium Non-IID | 1 node, 4 GPUs |
| `exp07` | four-client FedAvg, severe Non-IID | 1 node, 4 GPUs |

The feasibility budget is 12 centralized epochs and 12 FL rounds x 1 local
epoch.  Central batch 64 (16/GPU) and FL client batch 16 give the same
four-GPU batch scale and the same 12 global-equivalent passes over the Base
training union.  AdamW uses `lr=2e-4`, constant across these short runs, with
identical augmentation settings.  The fixed **last** checkpoint is evaluated;
Novel AP is never used for early stopping or checkpoint selection.

FL uses 100% participation.  Four client processes run concurrently, each
with one GPU.  FedAvg is sample-count weighted and refuses any model key,
shape, dtype, non-finite tensor, non-floating-state, or prompt-head mismatch.
After every round the pending global checkpoint must pass the unfused head
guard, then one All-65 prediction set is evaluated on four GPU shards.  Base,
Novel, and All metrics from that same prediction set are logged on the W&B
server curve.

## Promptability safeguards

- Training uses `ultralytics.models.yolo.yoloe.train.YOLOETrainer` and raw
  MobileCLIP text features.
- `train_pe.py`, `train_pe_all.py`, `YOLOEPETrainer`, head fusion, export,
  `set_vocab`, and prompt-free LRPC are not used.
- Every checkpoint must have exact `YOLOEDetect`, `is_fused=False`, live
  `reprta`, no `lrpc`, and 512 output channels in every `cv3` branch.
- H0 uses the same in-memory checkpoint/head for 3 -> 5 -> 3 disjoint text
  vocabularies and calls `predict(fuse=False)` every time.  It verifies head
  identity, state/checkpoint SHA stability, vocabulary names, and A round-trip
  reproducibility.
- Primary evaluation prompts all 65 classes once.  The resulting COCO
  prediction JSON is reused for Base, Novel, and All `catIds`; separate
  Base-only/Novel-only prompt runs are not used as primary metrics.

The official trainer's final standalone validation may fuse a temporary
in-memory copy of `best.pt`; it does not write that copy back.  The saved
`last.pt`/`best.pt` are reloaded and must pass the structural guard.  All
research evaluation avoids `model.val()` and uses no-fuse prediction directly.

## Submit commands

First ensure W&B is authenticated in the existing `yoloe` Conda environment.
Do not put an API key in any job file.

```bash
cd ${YOLOE_FRAMEWORK_ROOT}/OVOD
source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate yoloe
wandb login
```

Submit preparation first.  The following commands create dependencies but do
not require jobs to be submitted all at once:

```bash
cd ${YOLOE_FRAMEWORK_ROOT}/OVOD

PREP_JOB=$(sbatch --parsable jobs/00_prepare_ovcoco.slurm)
echo "PREP_JOB=${PREP_JOB}"

ZS_JOB=$(sbatch --parsable --dependency=afterok:${PREP_JOB} jobs/exp01_zeroshot_ovcoco.slurm)
CENTRAL_JOB=$(sbatch --parsable --dependency=afterok:${PREP_JOB} jobs/exp02_central_base_finetune.slurm)
echo "ZS_JOB=${ZS_JOB} CENTRAL_JOB=${CENTRAL_JOB}"

H0_JOB=$(sbatch --parsable --dependency=afterok:${CENTRAL_JOB} jobs/exp03_h0_promptability.slurm)
IID_JOB=$(sbatch --parsable --dependency=afterok:${PREP_JOB} jobs/exp04_fl_iid.slurm)
MILD_JOB=$(sbatch --parsable --dependency=afterok:${PREP_JOB} jobs/exp05_fl_noniid_mild.slurm)
MEDIUM_JOB=$(sbatch --parsable --dependency=afterok:${PREP_JOB} jobs/exp06_fl_noniid_medium.slurm)
SEVERE_JOB=$(sbatch --parsable --dependency=afterok:${PREP_JOB} jobs/exp07_fl_noniid_severe.slurm)
echo "H0=${H0_JOB} IID=${IID_JOB} MILD=${MILD_JOB} MEDIUM=${MEDIUM_JOB} SEVERE=${SEVERE_JOB}"
```

For the lowest-risk first pass, submit only `00_prepare`, inspect its
`index.json`, then submit `exp01` and `exp02`.  FL jobs are independent after
preparation and may be submitted later.

To resume a previously inspected interrupted FL run without changing its
protocol:

```bash
RESUME=1 sbatch jobs/exp04_fl_iid.slurm
```

Do not use `RESUME=1` to change epochs, paths, partitions, or hyperparameters;
the orchestrator hashes the immutable protocol and will reject a mismatch.

## Reading feasibility results

The standard OV-COCO metric is AP50; AP@[.50:.95] is also recorded.  For the
single-seed feasibility stage:

- H1 adaptation: centralized/FL Base AP50 increases from `exp01`, with a
  nonzero checkpoint delta.
- H2 Novel forgetting: Novel AP50 falls from `exp01` after Base fine-tuning.
- H3 heterogeneity effect: compare `exp05`/`06`/`07` against **FL-IID
  (`exp04`)**, not against the centralized run, at matched rounds/exposure.
- H0 promptability is structural; a PASS does not imply high Novel AP.

The evaluator also records the Base/Novel harmonic mean as a first trade-off
summary.  A later proposed method should be judged by Pareto improvement over
FedAvg: more Base adaptation at equal Novel retention, more Novel retention at
equal Base AP, or a statistically significant harmonic-mean/frontier gain.
Formal claims should use paired end-to-end seeds 3407, 3408, and 3409 and
report mean plus standard deviation; this first run is only a feasibility
decision.

If preparation or a job fails, keep its logs/artifacts and report the job ID.
Do not delete or weaken failed audit outputs before diagnosis.
