# GroundingCLIP with CLIP-large Configuration
# ===========================================================================
# This configuration uses:
# - CLIP-large (openai/clip-vit-large-patch14): 768-dim text embeddings
# - Swin-Tiny backbone for image feature extraction
# - Sentence-level CLIP processing (independent class encoding)
# - GroundingDINOIndependent detector with direct class scores [B, Q, C]
#
# Advantages over CLIP-base:
# - Better text understanding (768-dim vs 512-dim)
# - Higher quality embeddings from larger CLIP model
# - Improved zero-shot and few-shot performance
#
# Trade-offs:
# - Slower inference (~20% slower than CLIP-base)
# - Higher memory usage (~40% more than CLIP-base)
# - More CLIP parameters (428M vs 63M)
# ===========================================================================

_base_ = './swin-t_clip-base_1x_coco.py'

# Override with CLIP-large model
lang_model_name = 'openai/clip-vit-large-patch14'

model = dict(
    language_model=dict(
        name=lang_model_name,  # Use CLIP-large
        use_checkpoint=True,  # Enable gradient checkpointing to save memory
        # Other parameters inherited from base config
    ))

# Memory optimization recommendations for CLIP-large:
# 1. Enable gradient checkpointing (already set above)
# 2. Reduce batch size if OOM:
#    train_dataloader = dict(batch_size=1)
# 3. Use mixed precision (AMP):
#    python tools/train.py <config> --amp
# 4. Disable persistent workers to save memory:
#    train_dataloader = dict(persistent_workers=False)

# Weights & Biases logging configuration
# vis_backends = [
#     dict(type='LocalVisBackend'),
#     dict(
#         type='WandbVisBackend',
#         init_kwargs=dict(
#             project='groundingclip',
#             name='swin-t_clip-large_finetune_12ep_coco',
#             config=dict(
#                 architecture='GroundingCLIP',
#                 backbone='swin-tiny',
#                 language_model='clip-large-patch14',
#                 text_encoder_dim=768,
#                 processing='sentence-level-independent',
#                 pretrained_backbone=True,
#                 pretrained_grounding_dino=True,
#                 dataset='coco',
#                 num_classes=80,
#                 batch_size=32,  # 16 GPUs x 2 samples
#                 learning_rate=0.0001,
#                 max_epochs=12,
#                 prompt_template='a photo of a {}',
#                 gradient_checkpointing=True,
#             )
#         )
#     )
# ]

# visualizer = dict(
#     type='DetLocalVisualizer',
#     vis_backends=vis_backends,
#     name='visualizer')

# Performance expectations (vs CLIP-base):
# - Quality: +2-3% mAP improvement on COCO
# - Speed: ~20% slower inference
# - Memory: ~40% more GPU memory required
# - Best for: Research, offline processing, quality-critical applications
# - W&B logging: Modify vis_backends to customize project/run names
