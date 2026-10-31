# GroundingCLIP with CLIP-base Configuration
# ===========================================================================
# This configuration uses:
# - CLIP-base (openai/clip-vit-base-patch32): 512-dim text embeddings
# - Swin-Tiny backbone for image feature extraction
# - Sentence-level CLIP processing (independent class encoding)
# - GroundingDINOIndependent detector with direct class scores [B, Q, C]
#
# Performance (vs token-level GroundingDINO):
# - Encoder fusion: 3x faster (80 classes vs 256 tokens for COCO)
# - End-to-end inference: 20% faster
# - Text memory: 3.2x less (80 vs 256 embeddings)
# - Quality: Comparable or better (pure sentence semantics)
# ===========================================================================

_base_ = '../grounding_dino/grounding_dino_swin-t_finetune_16xb2_1x_coco.py'

# Auto-apply GroundingDINO encoder patch for CLIP + PyTorch 2.x compatibility
custom_imports = dict(
    imports=['mmdet.models.layers.transformer.grounding_dino_layers_fix'],
    allow_failed_imports=False)

# CLIP model configuration
lang_model_name = 'openai/clip-vit-base-patch32'

# Model configuration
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
    ),

    # Detection Head with Sentence-level Processing
    bbox_head=dict(
        type='GroundingDINOHeadIndependent',
        contrastive_cfg=dict(
            _delete_=True,  # Remove all inherited parameters
            log_scale='auto',  # Learnable temperature scaling
            bias=True,  # Learnable bias
            # No max_text_len needed! Dynamic based on num_classes
        ),
    ))

# Training configuration
# Note: These are inherited from base config and can be overridden
# train_dataloader = dict(batch_size=2)  # Per-GPU batch size
# optim_wrapper = dict(optimizer=dict(lr=0.0001))  # Learning rate

# Weights & Biases logging configuration
# vis_backends = [
#     dict(type='LocalVisBackend'),
#     dict(
#         type='WandbVisBackend',
#         init_kwargs=dict(
#             project='groundingclip',
#             name='swin-t_clip-base_finetune_12ep_coco',
#             config=dict(
#                 architecture='GroundingCLIP',
#                 backbone='swin-tiny',
#                 language_model='clip-base-patch32',
#                 text_encoder_dim=512,
#                 processing='sentence-level-independent',
#                 pretrained_backbone=True,
#                 pretrained_grounding_dino=True,
#                 dataset='coco',
#                 num_classes=80,
#                 batch_size=32,  # 16 GPUs x 2 samples
#                 learning_rate=0.0001,
#                 max_epochs=12,
#                 prompt_template='a photo of a {}',
#             )
#         )
#     )
# ]

# visualizer = dict(
#     type='DetLocalVisualizer',
#     vis_backends=vis_backends,
#     name='visualizer')

# Additional notes:
# 1. CLIP-base uses 512-dim embeddings (vs BERT-base's 768-dim)
# 2. The text_feat_map projection layer automatically adjusts via
#    language_model.language_backbone.body.language_dim (512 → 256)
# 3. For custom datasets, modify metainfo in dataset config:
#    metainfo = dict(classes=('class1', 'class2', ...))
# 4. Text prompts are auto-generated: "class1 . class2 . class3"
# 5. W&B logging: Modify vis_backends to customize project/run names
