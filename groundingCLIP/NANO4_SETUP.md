# Nano4 SL-Ground layout

- Source: `${GROUNDINGCLIP_REPO}`
- Environment: `${SLGROUND_RUNTIME}/env`
- Checkpoints: `${SLGROUND_RUNTIME}/checkpoints`
- Training outputs: `${SLGROUND_RUNTIME}/work_dirs`
- Dataset: `${DATA_ROOT}/stanford_car_model189`

The central baseline uses SL-Ground NoTextSA with Swin-T, frozen CLIP
ViT-L/14, the Objects365 epoch-20 checkpoint, Stanford Cars Model-189 and
20 adaptation epochs. COCO val2017 and miniLVIS are evaluated every two
epochs through `MultiSourceValLoop`.

The checkpoint server documented by the upstream repository was unavailable
during setup. Place the classmate-provided checkpoint at:

`${SLGROUND_RUNTIME}/checkpoints/groundingCLIP_NoTextSA_o365v1_epoch_20.pth`
