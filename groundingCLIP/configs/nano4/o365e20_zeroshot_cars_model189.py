"""Zero-shot Stanford Cars Model-189 evaluation for O365 NoTextSA epoch 20."""
import os as _research_os  # Publication: configurable private paths.

_base_ = (
    "../groundingCLIP/"
    "swin-t_clip-large_zeroshot_stanfordcar_model_eval_no_text_sa.py"
)

load_from = None

cars_root = _research_os.path.expandvars('${DATA_ROOT}/stanford_car_model189/')
cars_ann = "annotations/val.json"

val_dataloader = dict(
    dataset=dict(
        data_root=cars_root,
        ann_file=cars_ann,
        data_prefix=dict(img="images/train/"),
    )
)
test_dataloader = val_dataloader

val_evaluator = dict(
    ann_file=cars_root + cars_ann,
)
test_evaluator = val_evaluator

vis_backends = [dict(type="LocalVisBackend")]
visualizer = dict(
    type="DetLocalVisualizer",
    vis_backends=vis_backends,
    name="visualizer",
)
