# Copyright (c) OpenMMLab. All rights reserved.
"""Nano4 central baseline: SL-Ground O365-e20 to Stanford Cars Model-189."""
import os as _research_os  # Publication: configurable private paths.

_base_ = (
    "../groundingCLIP/"
    "swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model.py"
)

checkpoint_path = (
    _research_os.path.expandvars('${SLGROUND_RUNTIME}/checkpoints/groundingCLIP_NoTextSA_o365v1_epoch_20.pth')
)
stanford_root = _research_os.path.expandvars('${DATA_ROOT}/stanford_car_model189/')
coco_root = _research_os.path.expandvars('${DATA_ROOT}/coco/')
minilvis_root = _research_os.path.expandvars('${DATA_ROOT}/minilvis/')
minilvis_ann = "annotations/lvis_v1_minival_inserted_image_name.json"

load_from = checkpoint_path

train_dataloader = dict(
    batch_size=8,
    num_workers=4,
    dataset=dict(
        data_root=stanford_root,
        ann_file="annotations/train.json",
        data_prefix=dict(img="images/train/"),
    ),
)

val_dataloader = dict(
    batch_size=8,
    num_workers=4,
    dataset=dict(
        data_root=stanford_root,
        ann_file="annotations/val.json",
        data_prefix=dict(img="images/train/"),
    ),
)
test_dataloader = val_dataloader

val_evaluator = dict(
    ann_file=stanford_root + "annotations/val.json",
)
test_evaluator = val_evaluator

test_pipeline = [
    dict(
        type="LoadImageFromFile",
        backend_args=None,
        imdecode_backend="pillow",
    ),
    dict(type="FixScaleResize", scale=(800, 1333), keep_ratio=True),
    dict(type="LoadAnnotations", with_bbox=True),
    dict(
        type="PackDetInputs",
        meta_keys=(
            "img_id",
            "img_path",
            "ori_shape",
            "img_shape",
            "scale_factor",
            "text",
            "custom_entities",
        ),
    ),
]

val_cfg = dict(
    _delete_=True,
    type="MultiSourceValLoop",
    extra_evals=[
        dict(
            prefix="coco_val2017",
            dataloader=dict(
                batch_size=8,
                num_workers=4,
                persistent_workers=True,
                drop_last=False,
                sampler=dict(type="DefaultSampler", shuffle=False),
                dataset=dict(
                    type="CocoDataset",
                    data_root=coco_root,
                    ann_file="annotations/instances_val2017.json",
                    data_prefix=dict(img="val2017/"),
                    test_mode=True,
                    pipeline=test_pipeline,
                    return_classes=True,
                    backend_args=None,
                ),
            ),
            evaluator=dict(
                type="CocoMetric",
                ann_file=coco_root + "annotations/instances_val2017.json",
                metric="bbox",
                classwise=False,
                format_only=False,
                backend_args=None,
            ),
        ),
        dict(
            prefix="minilvis",
            dataloader=dict(
                batch_size=1,
                num_workers=2,
                persistent_workers=True,
                drop_last=False,
                sampler=dict(type="DefaultSampler", shuffle=False),
                dataset=dict(
                    type="LVISV1Dataset",
                    data_root=minilvis_root,
                    ann_file=minilvis_ann,
                    data_prefix=dict(img=""),
                    test_mode=True,
                    pipeline=test_pipeline,
                    return_classes=True,
                    backend_args=None,
                ),
            ),
            evaluator=dict(
                type="LVISFixedAPMetric",
                ann_file=minilvis_root + minilvis_ann,
            ),
        ),
    ],
)

vis_backends = [
    dict(type="LocalVisBackend"),
    dict(
        type="WandbVisBackend",
        init_kwargs=dict(
            project="slground_stanford_central",
            name="slground_notextsa_o365e20_model189_20e",
            group="central_fullft_model189",
            job_type="train",
            config=dict(
                framework="SL-Ground",
                model="GroundingDINOIndependentNoTextSelfAttention",
                backbone="Swin-T",
                text_encoder="CLIP-ViT-L-14-frozen",
                pretraining_dataset="Objects365",
                pretraining_epoch=20,
                adaptation_dataset="Stanford-Cars-Model189",
                adaptation_epochs=20,
                validation_interval=2,
                retention_datasets=["COCO-val2017", "miniLVIS"],
            ),
        ),
    ),
]

visualizer = dict(
    type="DetLocalVisualizer",
    vis_backends=vis_backends,
    name="visualizer",
)
