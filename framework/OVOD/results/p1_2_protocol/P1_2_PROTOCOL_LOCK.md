# P1-2 minimal multi-seed discrimination protocol

## Purpose

Test whether locked ACMD-80 provides adaptive value beyond two simpler rules: always use FL round 2, and choose the earliest round retaining 80% of peak Base adaptation. This is a minimal screening experiment, not yet publication-level significance.

## Locked runs

- Training RNG seeds: `1729`, `7919`.
- Conditions for each seed: fixed-partition IID and fixed-partition owner-Extreme; four trajectories total.
- Seed `3407` remains exploratory and is not pooled into the confirmatory screen.
- Both data partitions remain the exact audited seed-3407 manifests. Only training/data-loader randomness changes.
- Model, prompt-preserving Text Prompt training, FedAvg, 4 clients, full participation, 12 rounds, 1 local epoch, batch 16/client, image size 640, AdamW, LR 0.0002, weight decay 0.025, and evaluation protocol remain unchanged.

## Locked selector

Use the P1-1 ACMD-80 rule without modification: retain rounds with at least 80% of the trajectory's peak Base adaptation, then select the smallest K=300 drift confidence upper bound. Deterministic tie-breaking remains unchanged. Selector input excludes all Novel fields.

Leakage control is process-separated and fail-closed: a trusted evaluator first emits a physically Novel-free Base projection; eligibility and the drift inventory are built from that projection; the legacy drift output is reduced to a physically Novel-free drift projection; the selector freezes an authenticated checkpoint ID using only those two projections. A separate reveal process may read Novel metrics only after the selection file and SHA256 have been durably written.

## Baselines and outcomes

Compare within every seed-condition block against:

1. fixed round 2;
2. Base-only earliest round satisfying the same 80% adaptation requirement.

Primary paired effects are `delta H-AP50` and `delta Novel AP50`. Practical win requires both to be at least `+0.005`; non-inferiority requires both to be at least `-0.002`.

## GO / pivot gate

GO requires:

- all 4 blocks retain at least 80% of peak Base adaptation;
- ACMD differs from each simple baseline in at least 2 of 4 blocks;
- versus each baseline, at least 3 of 4 effects are positive and all 4 are non-inferior;
- mean delta H-AP50 and mean delta Novel AP50 are each at least `+0.005`;
- each training seed contains at least one practical win.

If ACMD equals fixed round 2 or Base-only earliest in at least 3 of 4 blocks, pivot to Base-only/fixed early stopping: semantic drift has not demonstrated operational selection value. With only four blocks, even four same-direction effects do not establish conventional statistical significance; a GO only authorizes a larger confirmatory study.

## Compute, W&B, and storage

- One Slurm array submission creates four tasks; each task uses one node, four GPUs, and one GPU per client.
- One W&B project contains exactly four global/server runs. Separate client-round W&B runs are disabled; their curves remain embedded in the corresponding server run.
- Datasets under `/work` are read-only. Each task builds a verified node-local image/label symlink view so Ultralytics label caches are also written only to compute-node temporary storage. Compact results go under `${OVOD_FL_RESULTS}`; all other transient artifacts use compute-node temporary storage.
- No Central, Severe, Mild/Medium, WiSE, new partition, or zero-shot rerun is included.
