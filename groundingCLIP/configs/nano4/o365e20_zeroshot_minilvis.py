"""Zero-shot miniLVIS evaluation for the public O365 NoTextSA epoch-20 model."""
import os as _research_os  # Publication: configurable private paths.

_base_ = (
    "../groundingCLIP/lvis/"
    "grounding_clip_swin-t_pretrain_zeroshot_mini-lvis.py"
)

load_from = None

# Image file names in this annotation already start with ``val2017/``.
minilvis_root = _research_os.path.expandvars('${DATA_ROOT}/minilvis/')
minilvis_ann = "annotations/lvis_v1_minival_inserted_image_name.json"

val_dataloader = dict(
    dataset=dict(
        data_root=minilvis_root,
        ann_file=minilvis_ann,
        data_prefix=dict(img=""),
    )
)
test_dataloader = val_dataloader

val_evaluator = dict(
    ann_file=minilvis_root + minilvis_ann,
)
test_evaluator = val_evaluator

vis_backends = [dict(type="LocalVisBackend")]
visualizer = dict(
    type="DetLocalVisualizer",
    vis_backends=vis_backends,
    name="visualizer",
)
