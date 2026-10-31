# GroundingCLIP Zero-shot Evaluation on Mini-LVIS Dataset
# ===========================================================================
# This configuration evaluates GroundingCLIP on LVIS v1 minival set.
# Uses chunked inference to handle all LVIS categories.
#
# Based on:
# - GroundingCLIP pretrained on Objects365
# - Zero-shot transfer to LVIS (no LVIS training)
# ===========================================================================

_base_ = '../swin-t_clip-large_scratch_30e_obj365FreezeCLIP4xH200COCOVal_no_text_self_attention.py'
#_base_ = '../swin-t_clip-large_no_text_sa_obj365-pretrain_50e_stanfordcar_model_lr1e-5_no_decay_multiVal.py'
#_base_ = '../swin-t_clip-large_scratch_30e_obj365.py'

model = dict(test_cfg=dict(
    max_per_img=300,
    chunked_size=40,
))

dataset_type = 'LVISV1Dataset'
data_root = 'data/coco/'

val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        type=dataset_type,
        ann_file='annotations/lvis_v1_minival_inserted_image_name.json',
        data_prefix=dict(img='')))
test_dataloader = val_dataloader

# numpy < 1.24.0
val_evaluator = dict(
    _delete_=True,
    type='LVISFixedAPMetric',
    ann_file=data_root +
    'annotations/lvis_v1_minival_inserted_image_name.json')
test_evaluator = val_evaluator

# Disable inherited wandb logging
vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer')
