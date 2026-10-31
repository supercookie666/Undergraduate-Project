# Copyright (c) OpenMMLab. All rights reserved.
"""Central OSP-GC-v2 adaptation on Stanford Cars Model-189 for 20 epochs."""

import os

_base_ = './central_fullft_o365e20_model189_20e.py'

model = dict(
    type='GroundingDINOIndependentNoTextSelfAttentionOSP',
    osp_cfg=dict(
        semantic_batch=2,
        max_points=1024,
        # Give Cars a low-constraint warm start, then reach the preservation
        # target over roughly the first four epochs (~1000 steps/epoch).
        target_ratio_start=0.02,
        target_ratio=0.20,
        ratio_ramp_steps=4000,
        ema_decay=0.95,
        lambda_min=0.01,
        # Raw OSP is initially ~1e-8, so the coefficient legitimately exceeds
        # 1e8. ratio_ceiling, rather than this guard, limits its contribution.
        lambda_max=1.0e12,
        ratio_ceiling=0.35,
        epsilon=1.0e-12,
        expected_num_classes=189,
        freeze_language_model=True,
        freeze_text_projection=True,
        # Keep task heads trainable: freezing them was the main reason the
        # cancelled v1 run learned Cars far more slowly than Full-FT.
        freeze_regression_head=False,
        freeze_classification_calibration=False,
    ),
)

# Cars is the only in-training validation dataset and therefore the only
# source used to select the best checkpoint.  One point per epoch produces the
# requested Cars AP/AP50 trend without consulting retention test datasets.
train_cfg = dict(max_epochs=20, val_interval=1)
val_cfg = dict(_delete_=True, type='ValLoop')

custom_hooks = [dict(type='CheckInvalidLossHook', interval=1)]

# Keep only the final checkpoint and MMEngine's separately named Cars-best
# checkpoint.  Optimizer moments and training-only teacher state are omitted.
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=20,
        by_epoch=True,
        max_keep_ckpts=1,
        save_best='coco/bbox_mAP',
        rule='greater',
        save_last=True,
        save_optimizer=False,
    ),
    logger=dict(type='LoggerHook', interval=50),
)

wandb_run_id = os.environ.get('SLGROUND_WANDB_RUN_ID',
                              'slg-central-osp-gcv2-model189-20e')
wandb_run_name = os.environ.get('SLGROUND_WANDB_RUN_NAME',
                                'Central_OSP_GCv2_Model189_20e')

vis_backends = [
    dict(type='LocalVisBackend'),
    dict(
        type='WandbVisBackend',
        init_kwargs=dict(
            project='slground_stanford_central_osp',
            id=wandb_run_id,
            name=wandb_run_name,
            resume='allow',
            group='central_osp_gcv2_model189',
            job_type='train',
            config=dict(
                experiment_metadata=dict(
                    framework='SL-Ground',
                    method='Central-OSP-GC-v2',
                    model_name=(
                        'GroundingDINOIndependentNoTextSelfAttentionOSP'),
                    backbone='Swin-T',
                    text_encoder='CLIP-ViT-L-14-frozen-during-adaptation',
                    pretraining_dataset='Objects365',
                    pretraining_epoch=20,
                    adaptation_dataset='Stanford-Cars-Model189',
                    adaptation_epochs=20,
                    precision='FP32',
                    amp=False,
                    batch_size=8,
                    base_learning_rate=1e-4,
                    semantic_batch=2,
                    max_semantic_points=1024,
                    osp_target_ratio_start=0.02,
                    osp_target_ratio=0.20,
                    osp_ratio_ramp_steps=4000,
                    osp_ema_decay=0.95,
                    osp_ratio_ceiling=0.35,
                    frozen_components=['CLIP language model',
                                       'text feature projection'],
                    trainable_components=['visual backbone', 'encoder',
                                          'decoder', 'regression head',
                                          'classification calibration'],
                    cars_validation_interval=1,
                    checkpoint_selection='Cars validation AP only',
                    retention_evaluation=('final epoch and Cars-best epoch'),
                    retention_datasets=['COCO-val2017', 'miniLVIS'],
                    retention_data_used_for_training=False,
                    seed=3407,
                ), ),
        ),
    ),
]

visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer',
)

randomness = dict(seed=3407, deterministic=False)
