# GroundingCLIP (No Text Self-Attention) for Stanford Cars Model Dataset
# ===========================================================================
# COCO-pretrained no-text-self-attention detector transfer on Stanford Cars
# (189 car models).  Inherits the no_text_sa COCO base and overrides dataset,
# schedule, and checkpoint loading.
# ===========================================================================

import json
import os.path as osp

_base_ = './swin-t_clip-large_scratch_1x_coco_no_text_self_attention.py'

data_root = 'data/StanfordCar/'
train_ann_file = 'annotations/train189Modellabel.json'
val_ann_file = 'annotations/val189Modellabel.json'


def _load_metainfo(data_root, ann_file):
    ann_path = osp.join(data_root, ann_file)
    with open(ann_path, 'r') as f:
        categories = sorted(json.load(f)['categories'], key=lambda x: x['id'])
    classes = tuple(cat['name'] for cat in categories)
    palette = [
        (int(i * 255 / max(len(classes), 1)),
         int((1 - i / max(len(classes), 1)) * 255),
         int(127 + i * 128 / max(len(classes), 1)))
        for i in range(len(classes))
    ]
    return dict(classes=classes, palette=palette)


metainfo = _load_metainfo(data_root, val_ann_file)
num_classes = len(metainfo['classes'])

model = dict(
    bbox_head=dict(num_classes=num_classes),
    language_model=dict(prompt_template='a photo of a {}'))

train_dataloader = dict(
    batch_size=8,
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file=train_ann_file,
        data_prefix=dict(img='images/cars_trainval/')))

val_dataloader = dict(
    batch_size=8,
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    dataset=dict(
        metainfo=metainfo,
        data_root=data_root,
        ann_file=val_ann_file,
        data_prefix=dict(img='images/cars_trainval/')))

test_dataloader = val_dataloader

val_evaluator = dict(
    ann_file=data_root + val_ann_file,
    classwise=True)
test_evaluator = val_evaluator

max_epochs = 20
train_cfg = dict(max_epochs=max_epochs, val_interval=2)

param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=30),
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[15],
        gamma=0.1)
]

optim_wrapper = dict(
    optimizer=dict(lr=0.0001),
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'backbone': dict(lr_mult=0.1),
            'language_model': dict(lr_mult=0.1),
        }))

default_hooks = dict(
    checkpoint=dict(interval=2, max_keep_ckpts=2, save_best='coco/bbox_mAP'),
    logger=dict(type='LoggerHook', interval=50),
    visualization=dict(type='DetVisualizationHook', draw=True))

# Load the no-text-self-attention COCO checkpoint
load_from = ('work_dirs/swin-t_clip-large_scratch_1x_coco_no_text_self_attention'
             '/epoch_6.pth')

# Weights & Biases logging
vis_backends = [
    dict(type='LocalVisBackend'),
    dict(
        type='WandbVisBackend',
        init_kwargs=dict(
            project='groundingclip-stanfordcar',
            name='groundingclip-large-no-text-sa-coco-pretrain-model-20e',
            config=dict(
                architecture='GroundingCLIP-NoTextSelfAttention',
                model_type='GroundingDINOIndependentNoTextSelfAttention',
                backbone='swin-tiny',
                language_model='clip-large-patch14',
                text_encoder_dim=768,
                processing='sentence-level-independent-no-text-self-attention',
                pretrained_backbone=True,
                pretrained_language_model=True,
                training_mode='coco-no-text-sa-pretrain-transfer',
                dataset='stanford-car-model',
                num_classes=num_classes,
                batch_size=8,
                base_learning_rate=0.0001,
                backbone_lr_mult=0.1,
                language_model_lr_mult=0.1,
                max_epochs=max_epochs,
                lr_decay_milestones=[15],
                warmup_iterations=30,
                gradient_checkpointing=True,
                prompt_template='a photo of a {}',
                pretrained_checkpoint=load_from,
            )))
]

visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer')
