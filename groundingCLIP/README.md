# GroundingCLIP

Research fork of MMDetection v3.3.0 for GroundingCLIP experiments on
Stanford Cars, COCO, LVIS, and Objects365.

## 1. Repo Purpose

This repo focuses on replacing the original GroundingDINO BERT text encoder
with CLIP text encoders and training/evaluating open-vocabulary detectors.

Main custom code lives in:

```text
mmdet/models/language_models/clip_text_independent.py
mmdet/models/detectors/grounding_dino_independent.py
configs/groundingCLIP/
tools/dataset_converters/
```

## 2. Folder Structure

```text
.
├── configs/
│   ├── groundingCLIP/                  # Main GroundingCLIP train/eval configs
│   ├── grounding_dino/                # Older / comparison configs
│   └── _base_/datasets/               # Shared dataset definitions
├── mmdet/
│   └── models/
│       ├── detectors/                 # Detector implementations
│       └── language_models/           # CLIP / BERT text encoders
├── tools/
│   ├── train.py                       # Single-GPU training
│   ├── test.py                        # Evaluation
│   └── dataset_converters/            # StanfordCar / COCO / LVIS converters
├── data/
│   ├── StanfordCar/                   # Stanford Cars images + annotations
│   ├── coco/                          # COCO images + annotations
│   ├── lvis_v1/                       # Standard LVIS layout
│   └── objects365v1/                  # Objects365 v1 pretraining data
├── work_dirs_H200/                    # H200 / main experiment outputs
├── work_dirs/                         # Other local experiment outputs
├── setup.sh
├── setup_ngc_mmcv.sh
├── openmmlab.yml
└── requirements.txt
```

## 3. Verified Environment

### 3.1 TWCC / Container

Recommended TWCC base container for this repo:

```text
nvcr.io/nvidia/cuda:12.4.1-devel-ubuntu22.04
```

Reason:

- `setup_ngc_mmcv.sh` is the intended environment bootstrap script.
- The repo installs its own Conda env and exact PyTorch / MMCV version.
- This base image matches the CUDA 12.4 toolchain expected by the repo.

Compatible NVIDIA NGC PyTorch container reference:

```text
nvcr.io/nvidia/pytorch:24.05-py3
```

`24.05-py3` is based on CUDA `12.4.1`, so it is also compatible, but this
repo still uses its own Conda env to pin exact versions.

### 3.2 CUDA Version

- Recommended / target CUDA: `12.4`
- Verified runtime from training logs: `CUDA Runtime 12.4`
- Verified NVCC seen in logs: `13.0`

### 3.3 Actual Conda Environment Used

Primary environment pinned by `setup_ngc_mmcv.sh`:

- Python: `3.10`
- PyTorch: `2.4.1`
- TorchVision: `0.19.1`
- MMCV: `2.1.0` built from source
- MMEngine: `0.10.5`
- NumPy: `1.24.4`
- OpenCV: `4.8.1.78`
- Transformers: `4.40.0`
- default conda env name: `openmmlab`

Previously verified local experiment environment from historical logs:

- Python: `3.8.20`
- PyTorch: `2.4.1`
- TorchVision: `0.20.0`
- MMEngine: `0.10.5`
- MMCV: `2.1.0`

Notes:

- For new setup, treat `setup_ngc_mmcv.sh` as the source of truth.
- The H200 / CUDA 12.4 path intentionally pins `numpy==1.24.4`,
  `opencv-python==4.8.1.78`, `transformers==4.40.0`, and
  `mmengine==0.10.5`. Keep `requirements/runtime.txt` aligned with those
  versions.
- `openmmlab.yml` and some old logs reflect older local environments.
- Historical logs in this repo confirm older experiments also ran under
  `Python 3.8.20 + PyTorch 2.4.1 + CUDA 12.4`.

## 4. Installation

### 4.1 Docker / TWCC Style

```bash
docker run --gpus all -it --rm --shm-size=16g \
  -v $(pwd):/workspace -w /workspace \
  nvcr.io/nvidia/cuda:12.4.1-devel-ubuntu22.04 \
  bash
```

Then inside the container:

```bash
bash setup_ngc_mmcv.sh
```

After installation:

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate openmmlab
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/nvjitlink/lib:/usr/local/cuda/lib64:$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
```

If you want to use a different Conda environment name, pass it as the first
argument:

```bash
bash setup_ngc_mmcv.sh groundingclip
```

Then activate it with:

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate groundingclip
```

The script creates a new Conda env. If you rerun it with an existing name,
remove the old env first or pass a fresh name:

```bash
conda env remove -n openmmlab
bash setup_ngc_mmcv.sh
```

### 4.2 Manual Conda Install

`setup_ngc_mmcv.sh` is the recommended path.

If you need to reproduce it manually, use the same version set:

```bash
conda create -n openmmlab python=3.10 -y
conda activate openmmlab

conda install numpy=1.24 -y
pip install torch==2.4.1 torchvision==0.19.1 \
  --index-url https://download.pytorch.org/whl/cu124

pip install "mmengine==0.10.5" ninja
pip install "setuptools<70" wheel

# Build MMCV 2.1.0 with ops enabled
git clone -b v2.1.0 https://github.com/open-mmlab/mmcv.git /tmp/mmcv
cd /tmp/mmcv
MMCV_WITH_OPS=1 FORCE_CUDA=1 pip install -e . --no-build-isolation
cd -

pip install "numpy==1.24.4" --force-reinstall
pip install "opencv-python==4.8.1.78" --no-deps
pip install "numpy==1.24.4" --force-reinstall
pip install pycocotools terminaltables shapely "scipy>=1.10,<2.0"
pip install "transformers==4.40.0"
pip install nltk ftfy regex
pip install lvis --no-deps
pip install -r requirements.txt
pip install -e . --no-deps --no-build-isolation
```

If you do not want to use the default environment name, create a different one
manually and use that name consistently.

## 5. requirements.txt

This repo now provides:

```text
requirements.txt
requirements/runtime.txt
```

Install with:

```bash
pip install -r requirements.txt
```

Important:

- `torch`, `torchvision`, and `mmcv` should still be installed as shown above.
- `mmcv==2.1.0` is recommended to be built from source with ops enabled.
- For H200 / CUDA 12.4, `requirements/runtime.txt` is aligned to
  `setup_ngc_mmcv.sh`. If `pip` upgrades NumPy while installing OpenCV or MMCV
  related dependencies, pin it back:

```bash
pip install "opencv-python==4.8.1.78" --no-deps --force-reinstall
pip install "numpy==1.24.4" --force-reinstall
```

Use `pip check` as a warning signal, not as the only validation. Missing
dependencies and `torch` / `mmcv` / `mmengine` conflicts must be fixed. If a
package only tries to push NumPy to `2.x`, keep `numpy==1.24.4` for this repo
and validate with the smoke test below.

## 6. Minimal Smoke Test

Before starting a full 20 epoch run, verify the environment with a one epoch
FP32 cat-dataset smoke test. Do not add `--amp` for the first test; AMP has
been observed to finish while producing `loss_iou=-inf` and `grad_norm=nan`,
whereas FP32 is the safer baseline.

First check whether the small cat dataset is already present:

```bash
ls data/cat/annotations/trainval.json data/cat/annotations/test.json
find data/cat/images -maxdepth 1 -type f | wc -l
```

Then run:

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train.py \
  configs/groundingCLIP/swin-t_clip-large_1x_cat.py \
  --work-dir work_dirs/groundingclip_cat_smoke \
  --cfg-options \
  train_cfg.max_epochs=1 \
  train_cfg.val_interval=1 \
  train_dataloader.batch_size=1 \
  train_dataloader.num_workers=0 \
  train_dataloader.persistent_workers=False \
  val_dataloader.num_workers=0 \
  val_dataloader.persistent_workers=False \
  test_dataloader.num_workers=0 \
  test_dataloader.persistent_workers=False
```

## 7. Main Train / Test Commands

Use the No Text Self-Attention (NoTextSA) GroundingCLIP configs for current
experiments.  Older encoder text self-attention examples are not the
recommended route for this fork.

The NoTextSA variant removes inter-class text self-attention from the CLIP text
encoder and processes each category independently.

### 7.1 NoTextSA COCO Pretrain

Config:

```text
configs/groundingCLIP/swin-t_clip-large_scratch_1x_coco_no_text_self_attention.py
```

Download the published COCO checkpoint used by the current docs:

```bash
mkdir -p checkpoints
wget -O checkpoints/groundingCLIP_cliplarge_COCO_epoch_24.pth \
  http://140.123.102.234/groundingCLIP_weight/groundingCLIP_cliplarge_COCO_epoch_24.pth
```

Train:

```bash
python tools/train.py \
  configs/groundingCLIP/swin-t_clip-large_scratch_1x_coco_no_text_self_attention.py \
  --work-dir work_dirs/groundingCLIP_NoTextSA_coco
```

Test:

```bash
python tools/test.py \
  configs/groundingCLIP/swin-t_clip-large_scratch_1x_coco_no_text_self_attention.py \
  checkpoints/groundingCLIP_cliplarge_COCO_epoch_24.pth
```

### 7.2 NoTextSA Objects365 v1 Pretrain

Config:

```text
configs/groundingCLIP/swin-t_clip-large_scratch_30e_obj365FreezeCLIP4xH200COCOVal_no_text_self_attention.py
```

Download the published NoTextSA Objects365 v1 checkpoint:

```bash
mkdir -p checkpoints
wget -O checkpoints/groundingCLIP_NoTextSA_o365v1_epoch_20.pth \
  http://140.123.102.234/groundingCLIP_weight/groundingCLIP_NoTextSA_o365v1_epoch_20.pth
```

Train:

```bash
bash tools/dist_train.sh \
  configs/groundingCLIP/swin-t_clip-large_scratch_30e_obj365FreezeCLIP4xH200COCOVal_no_text_self_attention.py \
  4 \
  --work-dir work_dirs/groundingCLIP_NoTextSA_o365v1
```

### 7.3 NoTextSA StanfordCar Fine-Tune From COCO Pretrain

Use the NoTextSA StanfordCar configs and the matching published NoTextSA
StanfordCar checkpoints.

Brand:

```bash
python tools/train.py \
  configs/groundingCLIP/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_brand.py \
  --work-dir work_dirs/groundingCLIP_NoTextSA_stanfordcar_brand

python tools/test.py \
  configs/groundingCLIP/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_brand.py \
  checkpoints/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_brand_epoch_20.pth
```

Model:

```bash
python tools/train.py \
  configs/groundingCLIP/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model.py \
  --work-dir work_dirs/groundingCLIP_NoTextSA_stanfordcar_model

python tools/test.py \
  configs/groundingCLIP/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model.py \
  checkpoints/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_model_epoch_20.pth
```

Type:

```bash
python tools/train.py \
  configs/groundingCLIP/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_type.py \
  --work-dir work_dirs/groundingCLIP_NoTextSA_stanfordcar_type

python tools/test.py \
  configs/groundingCLIP/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_type.py \
  checkpoints/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_type_epoch_20.pth
```

Download the three published StanfordCar checkpoints:

```bash
mkdir -p checkpoints
wget -O checkpoints/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_brand_epoch_20.pth \
  http://140.123.102.234/groundingCLIP_weight/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_brand_epoch_20.pth
wget -O checkpoints/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_model_epoch_20.pth \
  http://140.123.102.234/groundingCLIP_weight/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_model_epoch_20.pth
wget -O checkpoints/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_type_epoch_20.pth \
  http://140.123.102.234/groundingCLIP_weight/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_type_epoch_20.pth
```

### 7.4 NoTextSA COCO Evaluation From StanfordCar Checkpoints

Evaluate StanfordCar-finetuned NoTextSA checkpoints on COCO val2017 with these
configs:

```bash
python tools/test.py \
  configs/groundingCLIP/swin-t_clip-large_no_text_sa_test_coco_from_stanfordcar_brand.py \
  checkpoints/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_brand_epoch_20.pth

python tools/test.py \
  configs/groundingCLIP/swin-t_clip-large_no_text_sa_test_coco_from_stanfordcar_model.py \
  checkpoints/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_model_epoch_20.pth

python tools/test.py \
  configs/groundingCLIP/swin-t_clip-large_no_text_sa_test_coco_from_stanfordcar_type.py \
  checkpoints/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_type_epoch_20.pth
```

### 7.5 NoTextSA StanfordCar Caption Neg10 Training

Use these caption-description configs for model-label StanfordCar training:

```text
configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_obj365-pretrain_20e_stanfordcar_model_clipdesc_neg10.py
configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model_clipdesc_neg10.py
configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model_clipdesc_neg10_multiVal.py
```

Single-validation training:

```bash
python tools/train.py \
  configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model_clipdesc_neg10.py \
  --work-dir work_dirs/stanfordcar_model_clipdesc_neg10_no_text_sa
```

Multi-validation training:

```bash
python tools/train.py \
  configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model_clipdesc_neg10_multiVal.py \
  --work-dir work_dirs/stanfordcar_model_clipdesc_neg10_no_text_sa_multiVal
```

Objects365-pretrained caption training:

```bash
python tools/train.py \
  configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_obj365-pretrain_20e_stanfordcar_model_clipdesc_neg10.py \
  --work-dir work_dirs/stanfordcar_model_clipdesc_neg10_no_text_sa_o365
```

## 8. Dataset Layout And Description

### 8.1 StanfordCar

Expected layout:

```text
data/StanfordCar/
├── images/
│   ├── cars_trainval/
│   └── cars_test/
└── annotations/
    ├── train.json
    ├── val.json
    ├── test.json
    ├── train189Modellabel.json
    ├── val189Modellabel.json
    ├── train29Brandlabel.json
    ├── val50Brandlabel.json
    ├── train14label.json
    ├── val14label.json
    ├── stanford_car_label_map_Model.json
    ├── stanford_car_label_brand.json
    └── stanford_car_label_map_type.json
```

Label meaning:

- `train.json`, `val.json`, `test.json`
  - Original 196-category Stanford Cars detection split.
  - Categories include `brand + model + body type + year`.
- `train189Modellabel.json`, `val189Modellabel.json`
  - Model-level labels.
  - Fine-tune config uses these for `model`.
- `train29Brandlabel.json`, `val50Brandlabel.json`
  - Brand-level labels.
  - The released brand fine-tune config trains on
    `train29Brandlabel.json` and evaluates on `val50Brandlabel.json`.
  - The filename indicates the training split is narrower than the full
    50-brand validation set.
- `train14label.json`, `val14label.json`
  - Type-level labels.
  - Types include `SUV`, `Sedan`, `Coupe`, `Hatchback`, `Convertible`,
    `Wagon`, `Van`, `CrewCab`, `ExtendedCab`, `RegularCab`, `SuperCab`,
    `Minivan`, `QuadCab`, `ClubCab`.

Train / val / test split usage:

- Full 196-class config:
  - train: `annotations/train.json`
  - val: `annotations/val.json`
  - test: `annotations/test.json`
- Model fine-tune:
  - train: `annotations/train189Modellabel.json`
  - val/test: `annotations/val189Modellabel.json`
- Brand fine-tune:
  - train: `annotations/train29Brandlabel.json`
  - val/test: `annotations/val50Brandlabel.json`
- Type fine-tune:
  - train: `annotations/train14label.json`
  - val/test: `annotations/val14label.json`

Open-vocabulary helper files generated by converter scripts:

- `train189Modellabel_seen.json`, `val189Modellabel_all.json`
- `train29Brandlabel_seen.json`, `val29Brandlabel_all.json`
- `train14label_seen_2.json`, `val14label_all_2.json`
- `train14label_type_OD.json`

Converter scripts:

```text
tools/dataset_converters/stanfordcar2ovd_model.py
tools/dataset_converters/stanfordcar2ovd_brand.py
tools/dataset_converters/stanfordcar2ovd_type.py
tools/dataset_converters/train14label_to_type_od.py
```

### 8.2 COCO

Expected layout:

```text
data/coco/
├── train2017/
├── val2017/
└── annotations/
    ├── instances_train2017.json
    ├── instances_val2017.json
    ├── instances_train2017_seen_2.json          # generated, optional
    ├── instances_val2017_all_2.json             # generated, optional
    ├── lvis_v1_train.json                       # official LVIS, optional
    ├── lvis_v1_val.json                         # official LVIS, optional
    ├── lvis_v1_minival_inserted_image_name.json # extra eval ann, optional
    └── lvis_od_val.json                         # extra eval ann, optional
```

COCO AP in this repo is evaluated on:

- image folder: `data/coco/val2017/`
- annotation file: `data/coco/annotations/instances_val2017.json`

It uses the validation / eval split, not hidden `test2017`.

COCO data policy in this repo:

- Original COCO images and original COCO JSON annotations are downloaded
  directly from the public COCO site.
- Standard COCO training / evaluation in this repo uses the original COCO
  files; it does not require modifying the original images or original JSON.
- Some OVD experiments generate extra derived annotation files such as
  `instances_train2017_seen_2.json` and `instances_val2017_all_2.json` via
  `tools/dataset_converters/coco2ovd.py`, but those are optional derived files,
  not replacements for the official COCO annotations.

### 8.3 LVIS

Standard LVIS layout used by this repo:

```text
data/coco/
├── train2017/                                  # shared COCO images
├── val2017/                                    # shared COCO images
└── annotations/
    ├── lvis_v1_train.json
    ├── lvis_v1_val.json
    ├── lvis_v1_train_od.json                   # generated, optional
    ├── lvis_v1_label_map.json                  # generated, optional
    ├── lvis_v1_train_od_norare.json            # generated, optional
    ├── lvis_v1_label_map_norare.json           # generated, optional
    ├── lvis_v1_minival_inserted_image_name.json
    └── lvis_od_val.json
```

Important:

- LVIS uses the same underlying images as COCO 2017.
- In this repo, LVIS-related GroundingDINO / GroundingCLIP configs typically
  point to `data/coco/` rather than a separate image directory.
- So in practice, you prepare COCO images first, then add LVIS annotation files
  under `data/coco/annotations/`.

Configs in this repo use either:

- `data/coco/annotations/lvis_v1_val.json`
- or the mini-LVIS eval file
  `data/coco/annotations/lvis_v1_minival_inserted_image_name.json`
- or the open-vocabulary validation file
  `data/coco/annotations/lvis_od_val.json`

LVIS data policy in this repo:

- `lvis_v1_train.json` and `lvis_v1_val.json` are official LVIS annotations and
  can be downloaded directly from the public internet.
- The repo does not require changing the official LVIS train / val images,
  because LVIS reuses COCO images.
- The repo does not overwrite the official `lvis_v1_train.json` or
  `lvis_v1_val.json`.
- Additional derived files such as `lvis_v1_train_od.json`,
  `lvis_v1_train_od_norare.json`, and `lvis_v1_label_map.json` are generated by
  repo scripts for ODVG / OVD experiments.
- `lvis_v1_minival_inserted_image_name.json` is not the standard official LVIS
  annotation package. This repo follows the MM-Grounding-DINO / GLIP practice
  and uses an extra minival annotation file for evaluation compatibility.
- `lvis_od_val.json` is also an extra evaluation annotation file used by some
  zero-shot open-vocabulary configs.

Why mini-LVIS is used:

- COCO train2017 and LVIS val overlap on many images.
- If you train on COCO train2017 and evaluate on full LVIS val, there is a data
  leakage risk.
- `lvis_v1_minival_inserted_image_name.json` is used in this repo specifically
  to avoid that issue in mini-LVIS evaluation settings.

## 9. Dataset Download Notes

### 9.1 Weights NAS Links

The following NAS links have been verified to allow direct `wget`:

```bash
wget http://140.123.102.234/groundingCLIP_weight/groundingCLIP_cliplarge_COCO_epoch_24.pth
wget http://140.123.102.234/groundingCLIP_weight/groundingCLIP_NoTextSA_o365v1_epoch_20.pth
wget http://140.123.102.234/groundingCLIP_weight/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_brand_epoch_20.pth
wget http://140.123.102.234/groundingCLIP_weight/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_model_epoch_20.pth
wget http://140.123.102.234/groundingCLIP_weight/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_type_epoch_20.pth
```

If you do not have VPN access, use the public gofile page for weights:

```text
https://gofile.me/7BB5u/eM32cAVxP
```

Notes:

- NAS URLs above are direct `wget` links and are the preferred method when VPN
  access is available.
- The gofile link is a browser-accessible download page for the same weight
  files when VPN is not available.

### 9.2 Dataset NAS Links

StanfordCar dataset NAS package:

```bash
wget http://140.123.102.234/StanfordCar.zip
```

This file has been verified to allow direct `wget`.

Recommended setup:

```bash
mkdir -p data
cd data
wget http://140.123.102.234/StanfordCar.zip
unzip StanfordCar.zip
cd ..
```

After extraction, the dataset should be available at:

```text
data/StanfordCar/
```

Users only need to download `StanfordCar.zip`, extract it under `data/`, and
the StanfordCar-related configs in this repo can use it directly.

If you do not have VPN access, use the public gofile page for StanfordCar:

```text
https://gofile.me/7BB5u/Pzh4qTiuj
```

Recommended access policy:

- With VPN: use the NAS direct link and `wget`
- Without VPN: open the gofile page above and download the dataset from the
  browser, then extract it under `data/`

### 9.3 COCO Preparation

COCO can be prepared directly from the public internet.

Recommended official files.

Verified accessible on `2026-04-18`:

```bash
mkdir -p data/coco
cd data/coco
wget http://images.cocodataset.org/zips/train2017.zip
wget http://images.cocodataset.org/zips/val2017.zip
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip train2017.zip
unzip val2017.zip
unzip annotations_trainval2017.zip
cd ../..
```

Expected final structure:

```text
data/coco/
├── train2017/
├── val2017/
└── annotations/
    ├── instances_train2017.json
    └── instances_val2017.json
```

Optional OVD conversion for experiments in this repo:

```bash
python tools/dataset_converters/coco2ovd.py data/coco/
```

This generates:

- `data/coco/annotations/instances_train2017_seen_2.json`
- `data/coco/annotations/instances_val2017_all_2.json`

COCO annotation format used by this repo:

- Standard COCO detection JSON
- bbox format: `[x, y, width, height]`
- category definitions come from `categories`
- no image files are modified by this repo

### 9.4 LVIS Preparation

LVIS can also be prepared directly from the public internet.

Step 1: make sure COCO images already exist under `data/coco/`.

All LVIS annotation files used by this repo should be placed in:

```text
data/coco/annotations/
```

Step 2: download official LVIS v1 annotation files.

Verified accessible on `2026-04-18`:

```bash
mkdir -p data/coco/annotations
cd data/coco/annotations
wget https://dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip
wget https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip
unzip lvis_v1_train.json.zip
unzip lvis_v1_val.json.zip
cd ../../..
```

These are official LVIS annotations. They do not require editing the COCO image
files.

After this step, the official LVIS annotation files must be located at:

- `data/coco/annotations/lvis_v1_train.json`
- `data/coco/annotations/lvis_v1_val.json`

Step 3: download extra eval annotation files used by this repo for LVIS /
mini-LVIS evaluation.

Verified accessible on `2026-04-18`:

```bash
cd data/coco/annotations
wget https://huggingface.co/GLIPModel/GLIP/resolve/main/lvis_v1_minival_inserted_image_name.json
wget https://huggingface.co/GLIPModel/GLIP/resolve/main/lvis_od_val.json
cd ../../..
```

Important distinction:

- `lvis_v1_train.json` / `lvis_v1_val.json`: official LVIS files
- `lvis_v1_minival_inserted_image_name.json`: extra minival eval file used by
  GLIP / MM-Grounding-DINO style evaluation
- `lvis_od_val.json`: extra open-vocabulary validation annotation file used by
  some zero-shot configs

After this step, the extra evaluation files must be located at:

- `data/coco/annotations/lvis_v1_minival_inserted_image_name.json`
- `data/coco/annotations/lvis_od_val.json`

Optional LVIS conversion commands used in this repo:

```bash
python tools/dataset_converters/lvis2odvg.py data/coco/annotations/lvis_v1_train.json
python tools/dataset_converters/lvis2ovd.py data/coco/
```

This may generate:

- `lvis_v1_train_od.json`
- `lvis_v1_label_map.json`
- `lvis_v1_train_od_norare.json`
- `lvis_v1_label_map_norare.json`

LVIS annotation format used by this repo:

- Official LVIS JSON is COCO-like and uses the same image ids / image metadata
  style as COCO
- bbox format is also `[x, y, width, height]`
- category metadata includes LVIS-specific fields such as frequency
- repo-generated ODVG / OVD files are derived files for specific experiments,
  not the original official annotation format

## 10. Annotation Format

### 10.1 Main GroundingCLIP Training Format

Main GroundingCLIP training uses standard COCO detection JSON:

```json
{
  "images": [
    {
      "id": 1,
      "file_name": "000001.jpg",
      "width": 1280,
      "height": 720
    }
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [100, 120, 320, 240],
      "area": 76800,
      "iscrowd": 0
    }
  ],
  "categories": [
    {
      "id": 1,
      "name": "car"
    }
  ]
}
```

Key points:

- bbox format is `[x, y, width, height]`
- `category_id` maps to `categories[].id`
- images are matched through `image_id`

### 10.2 OD / JSONL Format Used By Some OVD Tools

Some converter scripts also emit OD JSONL like:

```json
{
  "filename": "00001.jpg",
  "width": 600,
  "height": 400,
  "detection": {
    "instances": [
      {
        "bbox": [x_min, y_min, x_max, y_max],
        "label": 1
      }
    ]
  }
}
```

## 11. Published Checkpoints

### 11.1 NoTextSA Pretrained

1. Objects365 v1 pretrained
   - config:
     `configs/groundingCLIP/swin-t_clip-large_scratch_30e_obj365FreezeCLIP4xH200COCOVal_no_text_self_attention.py`
   - NAS:
     `http://140.123.102.234/groundingCLIP_weight/groundingCLIP_NoTextSA_o365v1_epoch_20.pth`

2. COCO pretrained
   - config:
     `configs/groundingCLIP/swin-t_clip-large_scratch_1x_coco_no_text_self_attention.py`
   - NAS:
     `http://140.123.102.234/groundingCLIP_weight/groundingCLIP_cliplarge_COCO_epoch_24.pth`

### 11.2 NoTextSA Fine-Tuned From COCO Pretrain

1. StanfordCar brand
   - config:
     `configs/groundingCLIP/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_brand.py`
   - NAS:
     `http://140.123.102.234/groundingCLIP_weight/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_brand_epoch_20.pth`

2. StanfordCar model
   - config:
     `configs/groundingCLIP/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model.py`
   - NAS:
     `http://140.123.102.234/groundingCLIP_weight/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_model_epoch_20.pth`

3. StanfordCar type
   - config:
     `configs/groundingCLIP/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_type.py`
   - NAS:
     `http://140.123.102.234/groundingCLIP_weight/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_type_epoch_20.pth`

### 11.3 NoTextSA COCO Evaluation Configs

Use these configs when evaluating a StanfordCar checkpoint on COCO:

```text
configs/groundingCLIP/swin-t_clip-large_no_text_sa_test_coco_from_stanfordcar_brand.py
configs/groundingCLIP/swin-t_clip-large_no_text_sa_test_coco_from_stanfordcar_model.py
configs/groundingCLIP/swin-t_clip-large_no_text_sa_test_coco_from_stanfordcar_type.py
```

### 11.4 NoTextSA Caption Neg10 Configs

```text
configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_obj365-pretrain_20e_stanfordcar_model_clipdesc_neg10.py
configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model_clipdesc_neg10.py
configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model_clipdesc_neg10_multiVal.py
```

## 12. Parameter Settings

### 12.1 NoTextSA COCO Pretrain

Config:

```text
configs/groundingCLIP/swin-t_clip-large_scratch_1x_coco_no_text_self_attention.py
```

Key settings:

- model type: `GroundingDINOIndependentNoTextSelfAttention`
- text encoder: `openai/clip-vit-large-patch14`
- text encoder dim: `768`
- text self-attention: disabled
- backbone: `Swin-T`
- epochs: `24`
- batch size: `4` per GPU
- learning rate: `1e-4`
- weight decay: `1e-4`
- image resize:
  random choice from short side `480` to `800`, long side `1333`
- random crop: `384 x 600`
- prompt template: `a photo of a {}`

Published checkpoint:

- `groundingCLIP_cliplarge_COCO_epoch_24.pth`

### 12.2 NoTextSA Objects365 v1 Pretrain

Config:

```text
configs/groundingCLIP/swin-t_clip-large_scratch_30e_obj365FreezeCLIP4xH200COCOVal_no_text_self_attention.py
```

Key settings:

- model type: `GroundingDINOIndependentNoTextSelfAttention`
- text encoder: `openai/clip-vit-large-patch14`
- text self-attention: disabled
- dataset: Objects365 v1
- validation dataset: COCO val2017
- num classes: `365`
- epochs: `30`
- batch size: `4` per GPU
- prompt template: `{}`

Published checkpoint:

- `groundingCLIP_NoTextSA_o365v1_epoch_20.pth`

### 12.3 NoTextSA StanfordCar Fine-Tune From COCO Pretrain

Configs:

```text
configs/groundingCLIP/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_brand.py
configs/groundingCLIP/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model.py
configs/groundingCLIP/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_type.py
```

Key settings:

- base checkpoint: COCO pretrained `epoch_24`
- model type: `GroundingDINOIndependentNoTextSelfAttention`
- text encoder: `openai/clip-vit-large-patch14`
- text self-attention: disabled
- epochs: `20`
- batch size: `8` per GPU
- learning rate: `1e-4`
- weight decay: `1e-4`
- lr milestones: `[15]`
- prompt template: `a photo of a {}`
- brand classes: `49`
- model classes: `189`
- type classes: `14`

Published checkpoint:

- `groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_brand_epoch_20.pth`
- `groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_model_epoch_20.pth`
- `groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_type_epoch_20.pth`

### 12.4 NoTextSA COCO Evaluation From StanfordCar Checkpoints

Configs:

```text
configs/groundingCLIP/swin-t_clip-large_no_text_sa_test_coco_from_stanfordcar_brand.py
configs/groundingCLIP/swin-t_clip-large_no_text_sa_test_coco_from_stanfordcar_model.py
configs/groundingCLIP/swin-t_clip-large_no_text_sa_test_coco_from_stanfordcar_type.py
```

Use the matching StanfordCar NoTextSA checkpoint as the second argument to
`tools/test.py`.

### 12.5 NoTextSA Caption Neg10 StanfordCar Model Training

Configs:

```text
configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_obj365-pretrain_20e_stanfordcar_model_clipdesc_neg10.py
configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model_clipdesc_neg10.py
configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model_clipdesc_neg10_multiVal.py
```

Key settings:

- model type: `GroundingDINOIndependentNoTextSelfAttention`
- text encoder: `openai/clip-vit-large-patch14`
- text self-attention: disabled
- wrapped dataset: `StanfordCarDescriptionDataset`
- description key: `clip_description`
- max text samples: `11` (`1` positive description + `10` negatives)
- train ann: `annotations/train189Modellabel.json`
- val ann: `annotations/val189Modellabel.json`

## 13. Evaluation Dataset Used For AP

### 13.1 COCO

For COCO AP in this repo, use:

```text
data/coco/val2017/
data/coco/annotations/instances_val2017.json
```

This is validation / eval, not hidden test.

### 13.2 LVIS

For full LVIS zero-shot AP in this repo, use:

```text
data/coco/annotations/lvis_od_val.json
```

or for mini-LVIS configs:

```text
data/coco/annotations/lvis_v1_minival_inserted_image_name.json
```

This is validation / eval, not hidden test server data.

### 13.3 Zero-Shot Inference Validation on mini-LVIS

After COCO images and mini-LVIS annotations are prepared, you can validate the
zero-shot transfer ability of the Objects365-pretrained NoTextSA GroundingCLIP
model on mini-LVIS directly.

Use this config:

```text
configs/groundingCLIP/lvis/grounding_clip_swin-t_pretrain_zeroshot_mini-lvis.py
```

This config inherits from:

```text
configs/groundingCLIP/swin-t_clip-large_scratch_30e_obj365FreezeCLIP4xH200COCOVal_no_text_self_attention.py
```

and evaluates with:

- images: `data/coco/`
- annotation:
  `data/coco/annotations/lvis_v1_minival_inserted_image_name.json`
- metric: `LVISFixedAPMetric`

Download the published NoTextSA Objects365-pretrained checkpoint:

```bash
mkdir -p checkpoints
wget -O checkpoints/groundingCLIP_NoTextSA_o365v1_epoch_20.pth \
  http://140.123.102.234/groundingCLIP_weight/groundingCLIP_NoTextSA_o365v1_epoch_20.pth
```

Run single-GPU zero-shot evaluation:

```bash
python tools/test.py \
  configs/groundingCLIP/lvis/grounding_clip_swin-t_pretrain_zeroshot_mini-lvis.py \
  checkpoints/groundingCLIP_NoTextSA_o365v1_epoch_20.pth \
  --work-dir work_dirs/zeroshot_mini_lvis_o365_pretrain
```

Run multi-GPU zero-shot evaluation:

```bash
bash tools/dist_test.sh \
  configs/groundingCLIP/lvis/grounding_clip_swin-t_pretrain_zeroshot_mini-lvis.py \
  checkpoints/groundingCLIP_NoTextSA_o365v1_epoch_20.pth 4 \
  --work-dir work_dirs/zeroshot_mini_lvis_o365_pretrain
```

What this validates:

- no LVIS fine-tuning is used
- class transfer comes from the pretrained NoTextSA GroundingCLIP + frozen
  CLIP text encoder
- evaluation is performed on mini-LVIS, which is the safer split when training
  involved COCO images

Where to read the result:

- terminal output will print the final LVIS AP metrics
- MMEngine also writes logs and metrics under
  `work_dirs/zeroshot_mini_lvis_o365_pretrain/`

If you want qualitative prediction images, `tools/test.py` also supports:

```bash
python tools/test.py \
  configs/groundingCLIP/lvis/grounding_clip_swin-t_pretrain_zeroshot_mini-lvis.py \
  checkpoints/groundingCLIP_NoTextSA_o365v1_epoch_20.pth \
  --work-dir work_dirs/zeroshot_mini_lvis_o365_pretrain_vis \
  --show-dir vis_results
```

## Paper Experiment Model Manifest

See the [paper experiment model manifest](docs/paper_experiment_model_manifest.md).
