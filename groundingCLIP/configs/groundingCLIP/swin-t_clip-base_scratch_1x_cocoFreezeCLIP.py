# GroundingCLIP with CLIP-large Configuration (Hybrid Training)
# ===========================================================================
# This configuration trains with pretrained encoders but scratch detector:
# - CLIP-large (openai/clip-vit-large-patch14): 768-dim text embeddings (pretrained)
# - Swin-Tiny backbone: ImageNet pretrained weights
# - GroundingDINO detector components: Trained from scratch
# - Sentence-level CLIP processing (independent class encoding)
# - GroundingDINOIndependent detector with direct class scores [B, Q, C]
#
# Pretrained Components:
# ✅ Swin-Tiny backbone: ImageNet-1K pretrained (224x224)
# ✅ CLIP-large text encoder: HuggingFace pretrained
# ❌ Neck, Encoder, Decoder, Head: Random initialization
#
# Advantages over full scratch training:
# - Faster convergence (ImageNet visual features accelerate learning)
# - Better final quality (+3-5% mAP improvement expected)
# - Reduced training time (meaningful results by epoch 12-15)
# - Same CLIP integration quality as full scratch
#
# Use this config when:
# - You have sufficient GPU memory (24GB+ recommended)
# - Want balance between transfer learning and architectural flexibility
# - Quality and training efficiency are both important
# ===========================================================================

_base_ = './swin-t_clip-large_1x_coco.py'

# Remove pretrained checkpoint loading
load_from = None

# Add Swin-Tiny ImageNet pretrained weights
pretrained = 'https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth'

# Extend training schedule for training from scratch (even longer for CLIP-large)
max_epochs = 24  # 2x longer than finetuning
train_cfg = dict(max_epochs=24)  # Merges with inherited train_cfg


# CLIP model configuration
lang_model_name = 'openai/clip-vit-base-patch32'

model = dict(
    type='GroundingDINOIndependent',  # Use independent processing detector

    # CLIP Text Encoder (replaces BERT)
    language_model=dict(
        _delete_=True,  # Remove all inherited BERT parameters
        type='CLIPTextModelIndependent',
        name=lang_model_name,
        max_tokens=77,  # CLIP has fixed max of 77 tokens
        pad_to_max=False,  # No padding needed (each class processed independently)
        prompt_template='a photo of a {}',  # Recommended for CLIP
        num_layers_of_embedded=1,  # Number of text embedding layers
        use_checkpoint=False,  # Gradient checkpointing (set True to save memory)
        freeze=True,
    )
)

# Learning rate schedule (matching successful cat config)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=30),
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[20],  # Decay at 83% of training
        gamma=0.1)
]

# Stronger data augmentation for training from scratch
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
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
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'flip', 'flip_direction', 'text',
                   'custom_entities'))
]

# Update train_dataloader with new pipeline
train_dataloader = dict(
    dataset=dict(
        pipeline=train_pipeline,
        return_classes=True  # Required for GroundingCLIP text prompts
    ))

# Memory optimization for CLIP-large training from scratch
model = dict(
    backbone=dict(
        convert_weights=True,  # Enable loading ImageNet pretrained weights
        init_cfg=dict(type='Pretrained', checkpoint=pretrained)
    ),
    language_model=dict(
        use_checkpoint=True,  # Essential for training from scratch with CLIP-large
    ),
    # Use defaults: log_scale='auto' (div sqrt(d)), bias=True (Focal Loss init)
    # This is consistent with working GroundingDINO-style configuration
    bbox_head=dict(
        # contrastive_cfg uses module defaults: auto + bias=True
    )
)

# Optimizer configuration (matching successful cat config)
# lr=0.00005 with backbone=0.1x, language_model=0.1x
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=0.0001,  # Same as GroundingDINO scratch config
        weight_decay=0.0001
    ),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'backbone': dict(lr_mult=0.1),        # 0.000005 effective
            'language_model': dict(lr_mult=0.1),  # 0.000005 effective (slow adaptation)
        }
    )
)

# ============================================================================
# BATCH SIZE OPTIMIZATION FOR RTX 4090
# ============================================================================
# Optimize for single GPU (RTX 4090 24GB)
# - Default: batch_size=2, VRAM=10GB (41% utilization)
# - Optimized: batch_size=4, VRAM=~20GB (82% utilization)
# - Benefit: 2x faster training per epoch

train_dataloader = dict(
    batch_size=4,  # Optimized for RTX 4090 (2x from default)
    num_workers=4,  # Adequate workers for data loading
    persistent_workers=True,  # Keep workers alive between epochs
    pin_memory=True,  # Faster CPU->GPU transfer
)

# IMPORTANT: Auto-scale LR must stay DISABLED for scratch training
# With batch_size=4, auto-scale would compute: lr = 0.0002 × (4/32) = 0.000025
# This is 8x smaller than our intended 0.0002 and would prevent convergence
# We use explicit component-specific LRs instead (see optim_wrapper above)
# auto_scale_lr = dict(
#     enable=True,
#     base_batch_size=32  # Original multi-GPU setup: 16 GPUs × 2 samples
# )

# If OOM occurs, try these fallback settings:
# train_dataloader = dict(
#     batch_size=3,  # Reduce from 4 to 3
#     num_workers=2,
#     persistent_workers=False  # Disable to save memory
# )

# Training expectations (with batch_size=4 on RTX 4090):
# - Convergence: Moderate (meaningful results by epoch 12-15)
# - Final mAP: Better than full scratch, comparable to finetuning
# - Training time: ~2 days for 24 epochs (vs 4 days with batch_size=2)
# - GPU utilization: ~82% VRAM (20GB / 24GB)
# - Throughput: 2x faster than default batch_size=2
# - Benefits: Good quality with pretrained visual/text encoders + efficient training

# Weights & Biases logging configuration
vis_backends = [
    dict(type='LocalVisBackend'),
    dict(
        type='WandbVisBackend',
        init_kwargs=dict(
            project='groundingclip',
            name='swin-t_clip-large_scratch_24ep_coco_FrozenCLIP_server',
            config=dict(
                architecture='GroundingCLIP',
                backbone='swin-tiny',
                language_model='clip-large-patch14',
                text_encoder_dim=768,
                processing='sentence-level-independent',
                pretrained_backbone=True,  # ImageNet pretrained
                pretrained_grounding_dino=False,
                training_mode='hybrid-scratch',  # Pretrained encoders, scratch detector
                dataset='coco',
                num_classes=80,
                batch_size=4,  # Single RTX 4090 optimized
                # FIXED for scratch training
                base_learning_rate=0.0002,  # 2x finetuning LR
                backbone_lr=0.0001,  # 0.5x multiplier
                clip_lr=0.0,  # Frozen
                cls_head_lr=0.0004,  # 2.0x multiplier (critical for scratch)
                contrastive_bias=False,  # Disabled hardcoded -4.6 bias
                contrastive_log_scale=0.0,  # Disabled 1/16 gradient scaling
                warmup_iterations=2000,  # 4x longer (vs 500)
                effective_batch_size=4,
                max_epochs=24,
                lr_decay_milestones=[20, 23],  # Delayed for more learning time
                prompt_template='a photo of a {}',
                gradient_checkpointing=True,
                fixes_applied='bias_init+component_lr+extended_warmup',
            )
        )
    )
]

visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer')

# Recommended training command (Multi-GPU strongly recommended):
# bash tools/dist_train.sh configs/groundingCLIP/swin-t_clip-large_scratch_1x_coco.py 8 \
#     --work-dir work_dirs/groundingclip_large_scratch \
#     --amp  # Enable AMP to reduce memory usage

# Single GPU (not recommended due to slow speed):
# python tools/train.py configs/groundingCLIP/swin-t_clip-large_scratch_1x_coco.py \
#     --work-dir work_dirs/groundingclip_large_scratch \
#     --amp \
#     --cfg-options train_dataloader.batch_size=1

# W&B logging: Modify vis_backends to customize project/run names
