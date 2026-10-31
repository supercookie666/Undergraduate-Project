# Copyright (c) OpenMMLab. All rights reserved.
"""Central full-fine-tuning baseline for Stanford Cars Model-189.

This is the method-free SL-Ground baseline.  It preserves the upstream
20-epoch optimization recipe while restricting in-training validation to
Stanford Cars.  COCO and miniLVIS are evaluated from fixed checkpoints by the
Slurm job at epochs 0, 5, 10, 15, and 20.
"""

import os

_base_ = "./swin-t_clip-large_no_text_sa_o365e20_stanfordcar_model20e.py"

# The inherited Nano4 config uses MultiSourceValLoop.  For this baseline,
# Cars is evaluated every two epochs during training; the two expensive
# retention datasets are evaluated separately at fixed checkpoints.
val_cfg = dict(_delete_=True, type="ValLoop")
train_cfg = dict(max_epochs=20, val_interval=2)

# Fail immediately if a numerical error reaches the total loss.  This is
# intentionally checked every iteration: a previous AMP run produced -Inf
# GIoU losses from its first logged iteration and otherwise kept consuming GPU
# time while GradScaler skipped every optimizer update.
custom_hooks = [dict(type="CheckInvalidLossHook", interval=1)]

# Preserve exactly the checkpoints needed for the fixed evaluation schedule.
# MMEngine stores the validation-selected best checkpoint separately.
default_hooks = dict(
    checkpoint=dict(
        type="CheckpointHook",
        interval=5,
        by_epoch=True,
        max_keep_ckpts=4,
        save_best="coco/bbox_mAP",
        rule="greater",
        save_last=True,
        # Optimizer moments would make every checkpoint roughly three times
        # larger.  These fixed snapshots are used for evaluation, not resume.
        save_optimizer=False,
    ),
    logger=dict(type="LoggerHook", interval=50),
)

wandb_run_id = os.environ.get(
    "SLGROUND_WANDB_RUN_ID", "slg-central-fullft-model189-20e"
)
wandb_run_name = os.environ.get(
    "SLGROUND_WANDB_RUN_NAME", "Central_FullFT_Model189_20e"
)

vis_backends = [
    dict(type="LocalVisBackend"),
    dict(
        type="WandbVisBackend",
        init_kwargs=dict(
            project="slground_stanford_central",
            id=wandb_run_id,
            name=wandb_run_name,
            resume="allow",
            group="central_fullft_model189",
            job_type="train",
            # Keep experiment annotations under one non-MMEngine key.  The
            # backend subsequently uploads the complete MMEngine config; flat
            # keys such as ``model`` would collide with that full config.
            config=dict(
                experiment_metadata=dict(
                    framework="SL-Ground",
                    method="Central-FullFT",
                    model_name="GroundingDINOIndependentNoTextSelfAttention",
                    backbone="Swin-T",
                    text_encoder="CLIP-ViT-L-14-frozen",
                    pretraining_dataset="Objects365",
                    pretraining_epoch=20,
                    adaptation_dataset="Stanford-Cars-Model189",
                    adaptation_epochs=20,
                    precision="FP32",
                    amp=False,
                    batch_size=8,
                    base_learning_rate=1e-4,
                    backbone_lr_multiplier=0.1,
                    language_model_lr_multiplier=0.1,
                    warmup_iterations=30,
                    lr_decay_epoch=15,
                    lr_decay_gamma=0.1,
                    cars_validation_interval=2,
                    retention_eval_epochs=[0, 5, 10, 15, 20],
                    retention_datasets=["COCO-val2017", "miniLVIS"],
                    seed=3407,
                ),
            ),
        ),
    ),
]

visualizer = dict(
    type="DetLocalVisualizer",
    vis_backends=vis_backends,
    name="visualizer",
)

randomness = dict(seed=3407, deterministic=False)
