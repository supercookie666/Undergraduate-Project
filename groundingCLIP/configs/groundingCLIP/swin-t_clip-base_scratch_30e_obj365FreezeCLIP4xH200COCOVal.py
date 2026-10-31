# GroundingCLIP with Frozen CLIP-large for Objects365 Dataset (Full 365 Classes)
# ===========================================================================
# This configuration trains with FROZEN CLIP text encoder on Objects365:
# - CLIP-large (openai/clip-vit-large-patch14): 768-dim text embeddings (FROZEN)
# - Swin-Tiny backbone: ImageNet pretrained weights
# - GroundingDINO detector components: Trained from scratch
# - Sentence-level CLIP processing (independent class encoding)
# - GroundingDINOIndependent detector with direct class scores [B, Q, C]
#
# Uses SHARED TEXT MODE: All 365 classes processed together
# ===========================================================================

_base_ = './swin-t_clip-base_scratch_1x_cocoFreezeCLIP.py'

# Remove pretrained checkpoint loading
load_from = None

# Dataset configuration for Objects365 v1
dataset_type = 'Objects365V1Dataset'
data_root = 'data/objects365v1/'
backend_args = None
lang_model_name = 'openai/clip-vit-base-patch32'
# Training schedule - 30 epochs for Objects365 (larger dataset)
max_epochs = 30
train_cfg = dict(max_epochs=max_epochs, val_interval=1)

model = dict(
    type='GroundingDINOIndependent',  # Use independent processing detector
    # CLIP Text Encoder (replaces BERT)
    language_model=dict(
        _delete_=True,  # Remove all inherited BERT parameters
        type='CLIPTextModelIndependent',
        name=lang_model_name,
        max_tokens=77,  # CLIP has fixed max of 77 tokens
        pad_to_max=False,  # No padding needed (each class processed independently)
        prompt_template='{}',  # Recommended for CLIP
        num_layers_of_embedded=1,  # Number of text embedding layers
        use_checkpoint=False,  # Gradient checkpointing (set True to save memory)
        freeze=True,
    ),
    # encoder=dict(
    #     num_cp=0,  # Disable fairscale checkpointing for encoder
    # ),
    encoder=dict(
        num_cp=6,
        use_native_cp=True,
    ),
    # Note: decoder doesn't use num_cp (no checkpoint_wrapper in GroundingDinoTransformerDecoder)
    bbox_head=dict(
        num_classes=365,
    )
)

# Learning rate schedule
param_scheduler = [
    dict(type='LinearLR', start_factor=0.1, by_epoch=False, begin=0, end=1000),
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[19,26],  # Decay at 83% of training
        gamma=0.1)
]

# Data augmentation pipeline (no RandomLoadText - uses shared text mode)
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='RandomChoice',
        transforms=[
            [
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                            (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                            (736, 1333), (768, 1333), (800, 1333)],
                    keep_ratio=True)
            ],
            [
                dict(
                    type='RandomChoiceResize',
                    scales=[(400, 1333), (500, 1333), (600, 1333)],
                    keep_ratio=True),
                dict(
                    type='RandomCrop',
                    crop_type='absolute_range',
                    crop_size=(384, 600),
                    allow_negative_crop=True),
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                            (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                            (736, 1333), (768, 1333), (800, 1333)],
                    keep_ratio=True)
            ]
        ]),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'flip', 'flip_direction', 'text',
                   'custom_entities'))
]

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'text', 'custom_entities'))
]

# Train dataloader for Objects365 (full 365 classes, shared text mode)
train_dataloader = dict(
    _delete_=True,
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='objects365_train.json',
        data_prefix=dict(img='train/'),
        filter_cfg=dict(filter_empty_gt=True, min_size=32),
        pipeline=train_pipeline,
        return_classes=True,
        backend_args=backend_args))

# Validation dataloader - COCO val2017
val_dataloader = dict(
    _delete_=True,
    batch_size=1,
    num_workers=1,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='CocoDataset',
        data_root='data/coco/',
        ann_file='annotations/instances_val2017.json',
        data_prefix=dict(img='val2017/'),
        test_mode=True,
        pipeline=test_pipeline,
        return_classes=True,
        backend_args=backend_args))

test_dataloader = val_dataloader

# Evaluator - COCO val2017
val_evaluator = dict(
    type='CocoMetric',
    ann_file='data/coco/annotations/instances_val2017.json',
    metric='bbox',
    format_only=False,
    backend_args=backend_args)
test_evaluator = val_evaluator


# Optimizer configuration
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=0.0003,
        weight_decay=0.0001
    ),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'backbone': dict(lr_mult=0.1),
            'language_model': dict(lr_mult=0.0),
        }
    )
)

# Checkpoint 保存全部
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        max_keep_ckpts=-1,
        save_best='coco/bbox_mAP'
    )
)

# Weights & Biases logging configuration
vis_backends = [
    dict(type='LocalVisBackend'),
    dict(
        type='WandbVisBackend',
        init_kwargs=dict(
            project='groundingclip',
            name='swin-t_clip-base_scratch_30ep_obj365v1_FreezeCLIP_365cls_4xH200_valcoco',
            config=dict(
                architecture='GroundingCLIP',
                backbone='swin-tiny',
                language_model='clip-base-patch32',
                text_encoder_dim=512,
                processing='sentence-level-independent',
                pretrained_backbone=True,
                pretrained_grounding_dino=False,
                training_mode='scratch-freeze-clip',
                dataset='objects365v1',
                num_classes=365,
                batch_size=4,
                max_epochs=30,
                lr_decay_milestones=[19,26],
                clip_frozen=True,
            )
        )
    )
]

visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer')

# Recommended training command:
# python tools/train.py configs/groundingCLIP/swin-t_clip-large_scratch_30e_obj365FreezeCLIP.py \
#     --work-dir work_dirs/groundingclip_obj365_freezeclip \
#     --amp
