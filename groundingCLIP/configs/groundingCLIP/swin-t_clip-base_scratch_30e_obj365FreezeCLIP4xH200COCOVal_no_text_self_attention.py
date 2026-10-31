# Copyright (c) OpenMMLab. All rights reserved.
"""Objects365 v1 GroundingCLIP config without text self-attention."""

_base_ = "./swin-t_clip-base_scratch_30e_obj365FreezeCLIP4xH200COCOVal.py"

model = dict(
    type="GroundingDINOIndependentNoTextSelfAttention",
)

vis_backends = [
    dict(type="LocalVisBackend"),
    dict(
        type="WandbVisBackend",
        init_kwargs=dict(
            project="groundingclip",
            name=(
                "swin-t_clip-base_scratch_30ep_obj365v1_FreezeCLIP_"
                "365cls_4xH200_valcoco_no_text_self_attention"
            ),
            config=dict(
                architecture="GroundingCLIP-NoTextSelfAttention",
                model_type="GroundingDINOIndependentNoTextSelfAttention",
                backbone="swin-tiny",
                language_model="clip-base-patch32",
                text_encoder_dim=512,
                processing=(
                    "sentence-level-independent-no-text-self-attention"
                ),
                pretrained_backbone=True,
                pretrained_grounding_dino=False,
                training_mode="scratch-freeze-clip-no-text-self-attention",
                dataset="objects365v1",
                validation_dataset="coco-val2017",
                num_classes=365,
                batch_size=4,
                max_epochs=30,
                lr_decay_milestones=[19, 26],
                clip_frozen=True,
                prompt_template="{}",
            ),
        ),
    ),
]

visualizer = dict(
    type="DetLocalVisualizer",
    vis_backends=vis_backends,
    name="visualizer",
)

# Recommended training command:
# python tools/train.py <this config> \
#     --work-dir work_dirs/groundingclip_obj365_no_text_sa \
#     --amp
