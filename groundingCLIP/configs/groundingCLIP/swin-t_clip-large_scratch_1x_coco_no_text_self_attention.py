# GroundingCLIP without inter-class text self-attention

_base_ = './swin-t_clip-large_scratch_1x_coco.py'

model = dict(type='GroundingDINOIndependentNoTextSelfAttention')

vis_backends = [
    dict(type='LocalVisBackend'),
    dict(
        type='WandbVisBackend',
        init_kwargs=dict(
            project='groundingclip',
            name='swin-t_clip-large_scratch_24ep_coco_no_text_self_attention',
            config=dict(
                architecture='GroundingCLIP-NoTextSelfAttention',
                backbone='swin-tiny',
                language_model='clip-large-patch14',
                text_encoder_dim=768,
                processing='sentence-level-independent-no-text-self-attention',
                pretrained_backbone=True,
                pretrained_grounding_dino=False,
                dataset='coco',
                num_classes=80,
                batch_size=4,
                max_epochs=24,
            ))),
]

visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer')
