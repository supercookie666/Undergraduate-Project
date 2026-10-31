import json
import os.path as osp

_base_ = './swin-t_clip-large_scratch_30e_obj365FreezeCLIP4xH200COCOVal_no_text_self_attention.py'

load_from = None
data_root = 'data/StanfordCar/'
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
    backbone=dict(init_cfg=None),
    language_model=dict(
        prompt_template='{}',
    ),
    bbox_head=dict(num_classes=num_classes),
)

val_dataloader = dict(
    _delete_=True,
    batch_size=8,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        ann_file=val_ann_file,
        data_prefix=dict(img='images/cars_trainval/'),
        metainfo=metainfo,
        test_mode=True,
        pipeline=_base_.test_pipeline,
        return_classes=True,
        backend_args=None,
    ))
test_dataloader = val_dataloader

val_evaluator = dict(
    type='CocoMetric',
    ann_file=osp.join(data_root, val_ann_file),
    metric='bbox',
    classwise=True,
    format_only=False,
    backend_args=None)
test_evaluator = val_evaluator

default_hooks = dict(visualization=dict(draw=False))
vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(type='DetLocalVisualizer', vis_backends=vis_backends, name='visualizer')
