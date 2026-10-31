"""Zero-shot COCO evaluation for the public O365 NoTextSA epoch-20 model."""
import os as _research_os  # Publication: configurable private paths.

_base_ = (
    "../groundingCLIP/"
    "swin-t_clip-large_scratch_30e_obj365FreezeCLIP4xH200COCOVal_"
    "no_text_self_attention.py"
)

# tools/test.py supplies the checkpoint explicitly.  Keeping this unset avoids
# accidentally evaluating a path inherited from another experiment.
load_from = None

# The inherited O365 training config already evaluates COCO val2017 with text
# prompts.  Only pin the Nano4 dataset path and disable online logging.
coco_root = _research_os.path.expandvars('${DATA_ROOT}/coco/')

val_dataloader = dict(
    dataset=dict(
        data_root=coco_root,
        ann_file="annotations/instances_val2017.json",
        data_prefix=dict(img="val2017/"),
    )
)
test_dataloader = val_dataloader

val_evaluator = dict(
    ann_file=coco_root + "annotations/instances_val2017.json",
)
test_evaluator = val_evaluator

vis_backends = [dict(type="LocalVisBackend")]
visualizer = dict(
    type="DetLocalVisualizer",
    vis_backends=vis_backends,
    name="visualizer",
)
