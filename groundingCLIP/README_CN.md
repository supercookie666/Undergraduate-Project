# GroundingCLIP

This repository is a research fork of MMDetection focused on GroundingCLIP. If you are here to use GroundingCLIP, start with the quick guide below.

For config-level examples, see `configs/groundingCLIP/README.md`.

# GroundingCLIP 快速上手

這份文件是給第一次接觸 GroundingCLIP 的使用者看的。
目標不是說明所有實作細節，而是讓你可以用最短路徑完成：

- 建立環境
- 準備資料
- 開始訓練
- 測試模型
- 做單張圖片 inference

如果你只想看主要命令，請先讀
[`configs/groundingCLIP/README.md`](configs/groundingCLIP/README.md)。

## 1. 你需要先準備什麼

建議先確認以下條件：

- 有一個可用的 CUDA GPU 環境
- 可以使用 `conda`
- repo 已經 clone 到本機

如果要在 Docker 中使用，可以直接使用 repo 內的
`setup_ngc_mmcv.sh` 進行環境安裝。

## 2. 建立環境

### 2.1 Docker 方式

H200 / CUDA 12.4 建議使用 `setup_ngc_mmcv.sh`，預設建立的 Conda
環境名稱是 `openmmlab`。

```bash
docker run --gpus all -it --rm --shm-size=16g \
  -v $(pwd):/workspace -w /workspace \
  nvcr.io/nvidia/cuda:12.4.1-devel-ubuntu22.04 \
  bash
```

進入 container 後執行：

```bash
bash setup_ngc_mmcv.sh
```

安裝完成後進入環境：

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate openmmlab
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/nvjitlink/lib:/usr/local/cuda/lib64:$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
```

如果你想自訂環境名稱，把名稱當成第一個參數傳入，之後也要用同一個
名稱啟用：

```bash
bash setup_ngc_mmcv.sh groundingclip
source /opt/conda/etc/profile.d/conda.sh
conda activate groundingclip
```

`setup_ngc_mmcv.sh` 會建立新環境。如果重跑時同名環境已存在，
請先刪除舊環境或改用新的環境名稱：

```bash
conda env remove -n openmmlab
bash setup_ngc_mmcv.sh
```

### 2.2 Conda 方式

如果你不使用 Docker，但目標仍是 H200 / CUDA 12.4，仍建議以
`setup_ngc_mmcv.sh` 的版本組合為準。核心版本如下：

- Python `3.10`
- PyTorch `2.4.1`
- TorchVision `0.19.1`
- MMCV `2.1.0`，從 source build 並啟用 ops
- MMEngine `0.10.5`
- NumPy `1.24.4`
- OpenCV `4.8.1.78`
- Transformers `4.40.0`

手動安裝時，MMCV build 前先固定 `setuptools`，避免新版
`setuptools` 缺少 `pkg_resources` 導致 metadata 階段失敗：

```bash
pip install "mmengine==0.10.5" ninja
pip install "setuptools<70" wheel
```

MMCV / OpenCV 安裝過程中 `pip` 可能把 NumPy 升到 `2.x`。本 repo 在
H200 路徑建議固定回 `numpy==1.24.4`：

```bash
pip install "opencv-python==4.8.1.78" --no-deps --force-reinstall
pip install "numpy==1.24.4" --force-reinstall
```

`openmmlab.yml` 和部分舊 log 反映的是歷史環境。新安裝請優先相信
`setup_ngc_mmcv.sh` 與 `requirements/runtime.txt` 的 H200 pins。

## 3. 準備資料集

如果你是第一次嘗試 GroundingCLIP，建議先用 cat dataset。這份 repo
通常已經有 `data/cat`，可以先檢查：

```bash
ls data/cat/annotations/trainval.json data/cat/annotations/test.json
find data/cat/images -maxdepth 1 -type f | wc -l
```

如果資料不存在，再下載：

```bash
wget https://download.openmmlab.com/mmyolo/data/cat_dataset.zip
unzip cat_dataset.zip -d data/cat/
```

下載完成後，至少要有：

```text
data/cat/
├── annotations/
│   ├── trainval.json
│   └── test.json
└── images/
```

## 4. 如果你要換成自己的資料集

GroundingCLIP 最容易上手的方式，是把自己的資料整理成 COCO detection
格式。

建議結構：

```text
data/your_dataset/
├── images/
└── annotations/
    ├── train.json
    └── val.json
```

標註檔要包含：

- `images`
- `annotations`
- `categories`

其中 bbox 必須是 COCO 的 `[x, y, width, height]`。

最小範例如下：

```json
{
  "images": [
    {"id": 1, "file_name": "000001.jpg", "width": 1280, "height": 720}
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
    {"id": 1, "name": "cat"},
    {"id": 2, "name": "dog"}
  ]
}
```

如果你已經有 cat config，最簡單的方法是先複製
`configs/groundingCLIP/swin-t_clip-large_1x_cat.py`，再修改：

- `data_root`
- `class_name`
- `metainfo`
- `train_dataloader.dataset.ann_file`
- `val_dataloader.dataset.ann_file`
- `data_prefix`
- `model.bbox_head.num_classes`

## 5. 使用的 NoTextSA 設定檔

正式實驗請使用 no text self-attention 版本。舊的 encoder text
self-attention GroundingCLIP config 不再作為本文主線。

主要 NoTextSA pretrain configs：

```bash
configs/groundingCLIP/swin-t_clip-large_scratch_30e_obj365FreezeCLIP4xH200COCOVal_no_text_self_attention.py
configs/groundingCLIP/swin-t_clip-large_scratch_1x_coco_no_text_self_attention.py
```

StanfordCar checkpoint 在 COCO val2017 上評估時使用：

```bash
configs/groundingCLIP/swin-t_clip-large_no_text_sa_test_coco_from_stanfordcar_brand.py
configs/groundingCLIP/swin-t_clip-large_no_text_sa_test_coco_from_stanfordcar_model.py
configs/groundingCLIP/swin-t_clip-large_no_text_sa_test_coco_from_stanfordcar_type.py
```

StanfordCar model-label caption neg10 訓練使用：

```bash
configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_obj365-pretrain_20e_stanfordcar_model_clipdesc_neg10.py
configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model_clipdesc_neg10.py
configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model_clipdesc_neg10_multiVal.py
```

這些 NoTextSA config 代表：

- 使用 `openai/clip-vit-large-patch14`
- detector type 為 `GroundingDINOIndependentNoTextSelfAttention`
- CLIP text encoder 不做類別之間的 text self-attention
- 每個類別名稱或 description 會被獨立編碼

如果只想做最小環境 smoke test，仍可使用 cat dataset 的小 config：

```bash
configs/groundingCLIP/swin-t_clip-large_1x_cat.py
```

這只用來檢查環境、MMCV ops、資料路徑與 CLIP 權重下載是否正常；正式
GroundingCLIP 實驗請改用上面的 NoTextSA configs。

常用 NAS 權重：

```bash
wget http://140.123.102.234/groundingCLIP_weight/groundingCLIP_cliplarge_COCO_epoch_24.pth
wget http://140.123.102.234/groundingCLIP_weight/groundingCLIP_NoTextSA_o365v1_epoch_20.pth
wget http://140.123.102.234/groundingCLIP_weight/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_brand_epoch_20.pth
wget http://140.123.102.234/groundingCLIP_weight/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_model_epoch_20.pth
wget http://140.123.102.234/groundingCLIP_weight/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_type_epoch_20.pth
```

## 6. 開始訓練

### NoTextSA COCO pretrain

```bash
python tools/train.py \
  configs/groundingCLIP/swin-t_clip-large_scratch_1x_coco_no_text_self_attention.py \
  --work-dir work_dirs/groundingCLIP_NoTextSA_coco
```

### NoTextSA Objects365 v1 pretrain

```bash
bash tools/dist_train.sh \
  configs/groundingCLIP/swin-t_clip-large_scratch_30e_obj365FreezeCLIP4xH200COCOVal_no_text_self_attention.py \
  4 \
  --work-dir work_dirs/groundingCLIP_NoTextSA_o365v1
```

### NoTextSA caption neg10

```bash
python tools/train.py \
  configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model_clipdesc_neg10.py \
  --work-dir work_dirs/stanfordcar_model_clipdesc_neg10_no_text_sa

python tools/train.py \
  configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model_clipdesc_neg10_multiVal.py \
  --work-dir work_dirs/stanfordcar_model_clipdesc_neg10_no_text_sa_multiVal

python tools/train.py \
  configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_obj365-pretrain_20e_stanfordcar_model_clipdesc_neg10.py \
  --work-dir work_dirs/stanfordcar_model_clipdesc_neg10_no_text_sa_o365
```

### 最小 smoke test

第一次請先跑 1 epoch 的 FP32 smoke test，確認環境、MMCV ops、資料路徑
和 CLIP 權重下載都正常。第一次不要加 `--amp`；AMP 雖然可能跑完，但曾
觀察到 `loss_iou=-inf`、`grad_norm=nan`，請先確認 FP32 正常後再測 AMP。

這個 smoke test 使用 cat config，只是快速環境檢查；正式實驗請使用前面列出的
NoTextSA configs。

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

以下三個 cat dataset 命令也只作為 smoke test 範例。

### Cat smoke 單卡訓練

```bash
python tools/train.py \
  configs/groundingCLIP/swin-t_clip-large_1x_cat.py \
  --work-dir work_dirs/groundingclip_cat_1gpu
```

### Cat smoke 4 卡訓練

```bash
bash tools/dist_train.sh \
  configs/groundingCLIP/swin-t_clip-large_1x_cat.py \
  4 \
  --work-dir work_dirs/groundingclip_cat_4gpu
```

### Cat smoke 8 卡訓練

```bash
bash tools/dist_train.sh \
  configs/groundingCLIP/swin-t_clip-large_1x_cat.py \
  8 \
  --work-dir work_dirs/groundingclip_cat_8gpu
```

## 7. 測試模型

### NoTextSA StanfordCar checkpoint 轉測 COCO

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

### Cat smoke test checkpoint

```bash
python tools/test.py \
  configs/groundingCLIP/swin-t_clip-large_1x_cat.py \
  work_dirs/groundingclip_cat_1gpu/best_coco_bbox_mAP_epoch_16.pth
```

如果你的最佳 checkpoint 不是 `epoch_16`，或使用的是 4/8 卡的
`work-dir`，請改成實際輸出的檔名與路徑。

## 8. 做 inference

以下 inference 範例仍使用 cat smoke checkpoint，只用來檢查推論流程。正式
NoTextSA checkpoint 請把 `--config` 和 `--weights` 換成第 5 節列出的
NoTextSA config 與對應權重。

### 使用 GroundingCLIP 專用腳本

```bash
python tools/inference_groundingclip.py \
  data/cat/images/IMG_20211205_120756.jpg \
  --config configs/groundingCLIP/swin-t_clip-large_1x_cat.py \
  --weights work_dirs/groundingclip_cat_1gpu/best_coco_bbox_mAP_epoch_16.pth \
  --texts 'cat' \
  --device cuda:0 \
  --out-dir outputs/cat_infer
```

### 使用 `demo/image_demo.py`

```bash
python demo/image_demo.py \
  data/cat/images/IMG_20211205_120756.jpg \
  configs/groundingCLIP/swin-t_clip-large_1x_cat.py \
  --weights work_dirs/groundingclip_cat_1gpu/best_coco_bbox_mAP_epoch_16.pth \
  --texts 'cat .' \
  -c \
  --out-dir outputs/cat_demo
```

## 9. 第一次使用常見問題

### 權重下載失敗

- 請確認可以連到 OpenMMLab 與 Hugging Face
- 若在離線環境，請改成本地模型路徑

### 找不到資料集

請確認這些路徑存在：

- `data/cat/images/`
- `data/cat/annotations/trainval.json`
- `data/cat/annotations/test.json`

可用這兩個命令快速檢查：

```bash
ls data/cat/annotations/trainval.json data/cat/annotations/test.json
find data/cat/images -maxdepth 1 -type f | wc -l
```

### `pip check` 顯示版本不一致

先修會造成 import / build 失敗的問題，尤其是缺失依賴，以及
`torch`、`mmcv`、`mmengine` 的明確衝突。若訊息只是某個套件想把
NumPy 推到 `2.x`，這個 repo 的 H200 路徑仍建議固定
`numpy==1.24.4`，再用 smoke test 驗證。

### NumPy 被升到 2.x

重新固定 OpenCV 與 NumPy：

```bash
pip install "opencv-python==4.8.1.78" --no-deps --force-reinstall
pip install "numpy==1.24.4" --force-reinstall
```

### 新 shell 找不到 CUDA library

重新開 shell 後，`setup_ngc_mmcv.sh` 裡的 export 不會自動保留。
啟用環境後重新設定：

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate openmmlab
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/nvjitlink/lib:/usr/local/cuda/lib64:$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
```

### 找不到 checkpoint

請確認你使用的是實際訓練輸出的：

- `epoch_*.pth`
- `best_coco_bbox_mAP_epoch_*.pth`

### 記憶體不足

- 先改用單卡訓練
- 視需要調小 batch size

---

## Upstream Base

The following content is retained from the original MMDetection README for upstream reference.

<div align="center">
  <img src="resources/mmdet-logo.png" width="600"/>
  <div>&nbsp;</div>
  <div align="center">
    <b><font size="5">OpenMMLab website</font></b>
    <sup>
      <a href="https://openmmlab.com">
        <i><font size="4">HOT</font></i>
      </a>
    </sup>
    &nbsp;&nbsp;&nbsp;&nbsp;
    <b><font size="5">OpenMMLab platform</font></b>
    <sup>
      <a href="https://platform.openmmlab.com">
        <i><font size="4">TRY IT OUT</font></i>
      </a>
    </sup>
  </div>
  <div>&nbsp;</div>

[![PyPI](https://img.shields.io/pypi/v/mmdet)](https://pypi.org/project/mmdet)
[![docs](https://img.shields.io/badge/docs-latest-blue)](https://mmdetection.readthedocs.io/en/latest/)
[![badge](https://github.com/open-mmlab/mmdetection/workflows/build/badge.svg)](https://github.com/open-mmlab/mmdetection/actions)
[![codecov](https://codecov.io/gh/open-mmlab/mmdetection/branch/main/graph/badge.svg)](https://codecov.io/gh/open-mmlab/mmdetection)
[![license](https://img.shields.io/github/license/open-mmlab/mmdetection.svg)](https://github.com/open-mmlab/mmdetection/blob/main/LICENSE)
[![open issues](https://isitmaintained.com/badge/open/open-mmlab/mmdetection.svg)](https://github.com/open-mmlab/mmdetection/issues)
[![issue resolution](https://isitmaintained.com/badge/resolution/open-mmlab/mmdetection.svg)](https://github.com/open-mmlab/mmdetection/issues)
[![Open in OpenXLab](https://cdn-static.openxlab.org.cn/app-center/openxlab_demo.svg)](https://openxlab.org.cn/apps?search=mmdet)

[📘Documentation](https://mmdetection.readthedocs.io/en/latest/) |
[🛠️Installation](https://mmdetection.readthedocs.io/en/latest/get_started.html) |
[👀Model Zoo](https://mmdetection.readthedocs.io/en/latest/model_zoo.html) |
[🆕Update News](https://mmdetection.readthedocs.io/en/latest/notes/changelog.html) |
[🚀Ongoing Projects](https://github.com/open-mmlab/mmdetection/projects) |
[🤔Reporting Issues](https://github.com/open-mmlab/mmdetection/issues/new/choose)

</div>

<div align="center">

English | [简体中文](README_zh-CN.md)

</div>

<div align="center">
  <a href="https://openmmlab.medium.com/" style="text-decoration:none;">
    <img src="https://user-images.githubusercontent.com/25839884/219255827-67c1a27f-f8c5-46a9-811d-5e57448c61d1.png" width="3%" alt="" /></a>
  <img src="https://user-images.githubusercontent.com/25839884/218346358-56cc8e2f-a2b8-487f-9088-32480cceabcf.png" width="3%" alt="" />
  <a href="https://discord.com/channels/1037617289144569886/1046608014234370059" style="text-decoration:none;">
    <img src="https://user-images.githubusercontent.com/25839884/218347213-c080267f-cbb6-443e-8532-8e1ed9a58ea9.png" width="3%" alt="" /></a>
  <img src="https://user-images.githubusercontent.com/25839884/218346358-56cc8e2f-a2b8-487f-9088-32480cceabcf.png" width="3%" alt="" />
  <a href="https://twitter.com/OpenMMLab" style="text-decoration:none;">
    <img src="https://user-images.githubusercontent.com/25839884/218346637-d30c8a0f-3eba-4699-8131-512fb06d46db.png" width="3%" alt="" /></a>
  <img src="https://user-images.githubusercontent.com/25839884/218346358-56cc8e2f-a2b8-487f-9088-32480cceabcf.png" width="3%" alt="" />
  <a href="https://www.youtube.com/openmmlab" style="text-decoration:none;">
    <img src="https://user-images.githubusercontent.com/25839884/218346691-ceb2116a-465a-40af-8424-9f30d2348ca9.png" width="3%" alt="" /></a>
  <img src="https://user-images.githubusercontent.com/25839884/218346358-56cc8e2f-a2b8-487f-9088-32480cceabcf.png" width="3%" alt="" />
  <a href="https://space.bilibili.com/1293512903" style="text-decoration:none;">
    <img src="https://user-images.githubusercontent.com/25839884/219026751-d7d14cce-a7c9-4e82-9942-8375fca65b99.png" width="3%" alt="" /></a>
  <img src="https://user-images.githubusercontent.com/25839884/218346358-56cc8e2f-a2b8-487f-9088-32480cceabcf.png" width="3%" alt="" />
  <a href="https://www.zhihu.com/people/openmmlab" style="text-decoration:none;">
    <img src="https://user-images.githubusercontent.com/25839884/219026120-ba71e48b-6e94-4bd4-b4e9-b7d175b5e362.png" width="3%" alt="" /></a>
</div>

<div align="center">
<img src="https://github.com/open-mmlab/mmdetection/assets/17425982/6c29886f-ae7a-4a55-8be4-352ee85b7d3e"/>
</div>

## Introduction

MMDetection is an open source object detection toolbox based on PyTorch. It is
a part of the [OpenMMLab](https://openmmlab.com/) project.

The main branch works with **PyTorch 1.8+**.

<img src="https://user-images.githubusercontent.com/12907710/187674113-2074d658-f2fb-42d1-ac15-9c4a695e64d7.png"/>

<details open>
<summary>Major features</summary>

- **Modular Design**

  We decompose the detection framework into different components and one can easily construct a customized object detection framework by combining different modules.

- **Support of multiple tasks out of box**

  The toolbox directly supports multiple detection tasks such as **object detection**, **instance segmentation**, **panoptic segmentation**, and **semi-supervised object detection**.

- **High efficiency**

  All basic bbox and mask operations run on GPUs. The training speed is faster than or comparable to other codebases, including [Detectron2](https://github.com/facebookresearch/detectron2), [maskrcnn-benchmark](https://github.com/facebookresearch/maskrcnn-benchmark) and [SimpleDet](https://github.com/TuSimple/simpledet).

- **State of the art**

  The toolbox stems from the codebase developed by the *MMDet* team, who won [COCO Detection Challenge](http://cocodataset.org/#detection-leaderboard) in 2018, and we keep pushing it forward.
  The newly released [RTMDet](configs/rtmdet) also obtains new state-of-the-art results on real-time instance segmentation and rotated object detection tasks and the best parameter-accuracy trade-off on object detection.

</details>

Apart from MMDetection, we also released [MMEngine](https://github.com/open-mmlab/mmengine) for model training and [MMCV](https://github.com/open-mmlab/mmcv) for computer vision research, which are heavily depended on by this toolbox.

## What's New

💎 **We have released the pre-trained weights for MM-Grounding-DINO Swin-B and Swin-L, welcome to try and give feedback.**

### Highlight

**v3.3.0** was released in 5/1/2024:

**[MM-Grounding-DINO: An Open and Comprehensive Pipeline for Unified Object Grounding and Detection](https://arxiv.org/abs/2401.02361)**

Grounding DINO is a grounding pre-training model that unifies 2d open vocabulary object detection and phrase grounding, with wide applications. However, its training part has not been open sourced. Therefore, we propose MM-Grounding-DINO, which not only serves as an open source replication version of Grounding DINO, but also achieves significant performance improvement based on reconstructed data types, exploring different dataset combinations and initialization strategies. Moreover, we conduct evaluations from multiple dimensions, including OOD, REC, Phrase Grounding, OVD, and Fine-tune, to fully excavate the advantages and disadvantages of Grounding pre-training, hoping to provide inspiration for future work.

code: [mm_grounding_dino/README.md](configs/mm_grounding_dino/README.md)

<div align=center>
<img src="https://github.com/open-mmlab/mmdetection/assets/17425982/fb14d1ee-5469-44d2-b865-aac9850c429c"/>
</div>

We are excited to announce our latest work on real-time object recognition tasks, **RTMDet**, a family of fully convolutional single-stage detectors. RTMDet not only achieves the best parameter-accuracy trade-off on object detection from tiny to extra-large model sizes but also obtains new state-of-the-art performance on instance segmentation and rotated object detection tasks. Details can be found in the [technical report](https://arxiv.org/abs/2212.07784). Pre-trained models are [here](configs/rtmdet).

[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/rtmdet-an-empirical-study-of-designing-real/real-time-instance-segmentation-on-mscoco)](https://paperswithcode.com/sota/real-time-instance-segmentation-on-mscoco?p=rtmdet-an-empirical-study-of-designing-real)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/rtmdet-an-empirical-study-of-designing-real/object-detection-in-aerial-images-on-dota-1)](https://paperswithcode.com/sota/object-detection-in-aerial-images-on-dota-1?p=rtmdet-an-empirical-study-of-designing-real)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/rtmdet-an-empirical-study-of-designing-real/object-detection-in-aerial-images-on-hrsc2016)](https://paperswithcode.com/sota/object-detection-in-aerial-images-on-hrsc2016?p=rtmdet-an-empirical-study-of-designing-real)

| Task                     | Dataset | AP                                   | FPS(TRT FP16 BS1 3090) |
| ------------------------ | ------- | ------------------------------------ | ---------------------- |
| Object Detection         | COCO    | 52.8                                 | 322                    |
| Instance Segmentation    | COCO    | 44.6                                 | 188                    |
| Rotated Object Detection | DOTA    | 78.9(single-scale)/81.3(multi-scale) | 121                    |

<div align=center>
<img src="https://user-images.githubusercontent.com/12907710/208044554-1e8de6b5-48d8-44e4-a7b5-75076c7ebb71.png"/>
</div>

## Installation

Please refer to [Installation](https://mmdetection.readthedocs.io/en/latest/get_started.html) for installation instructions.

## Getting Started

Please see [Overview](https://mmdetection.readthedocs.io/en/latest/get_started.html) for the general introduction of MMDetection.

For detailed user guides and advanced guides, please refer to our [documentation](https://mmdetection.readthedocs.io/en/latest/):

- User Guides

  <details>

  - [Train & Test](https://mmdetection.readthedocs.io/en/latest/user_guides/index.html#train-test)
    - [Learn about Configs](https://mmdetection.readthedocs.io/en/latest/user_guides/config.html)
    - [Inference with existing models](https://mmdetection.readthedocs.io/en/latest/user_guides/inference.html)
    - [Dataset Prepare](https://mmdetection.readthedocs.io/en/latest/user_guides/dataset_prepare.html)
    - [Test existing models on standard datasets](https://mmdetection.readthedocs.io/en/latest/user_guides/test.html)
    - [Train predefined models on standard datasets](https://mmdetection.readthedocs.io/en/latest/user_guides/train.html)
    - [Train with customized datasets](https://mmdetection.readthedocs.io/en/latest/user_guides/train.html#train-with-customized-datasets)
    - [Train with customized models and standard datasets](https://mmdetection.readthedocs.io/en/latest/user_guides/new_model.html)
    - [Finetuning Models](https://mmdetection.readthedocs.io/en/latest/user_guides/finetune.html)
    - [Test Results Submission](https://mmdetection.readthedocs.io/en/latest/user_guides/test_results_submission.html)
    - [Weight initialization](https://mmdetection.readthedocs.io/en/latest/user_guides/init_cfg.html)
    - [Use a single stage detector as RPN](https://mmdetection.readthedocs.io/en/latest/user_guides/single_stage_as_rpn.html)
    - [Semi-supervised Object Detection](https://mmdetection.readthedocs.io/en/latest/user_guides/semi_det.html)
  - [Useful Tools](https://mmdetection.readthedocs.io/en/latest/user_guides/index.html#useful-tools)

  </details>

- Advanced Guides

  <details>

  - [Basic Concepts](https://mmdetection.readthedocs.io/en/latest/advanced_guides/index.html#basic-concepts)
  - [Component Customization](https://mmdetection.readthedocs.io/en/latest/advanced_guides/index.html#component-customization)
  - [How to](https://mmdetection.readthedocs.io/en/latest/advanced_guides/index.html#how-to)

  </details>

We also provide object detection colab tutorial [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](demo/MMDet_Tutorial.ipynb) and instance segmentation colab tutorial [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](demo/MMDet_InstanceSeg_Tutorial.ipynb).

To migrate from MMDetection 2.x, please refer to [migration](https://mmdetection.readthedocs.io/en/latest/migration.html).

## Overview of Benchmark and Model Zoo

Results and models are available in the [model zoo](docs/en/model_zoo.md).

<div align="center">
  <b>Architectures</b>
</div>
<table align="center">
  <tbody>
    <tr align="center" valign="bottom">
      <td>
        <b>Object Detection</b>
      </td>
      <td>
        <b>Instance Segmentation</b>
      </td>
      <td>
        <b>Panoptic Segmentation</b>
      </td>
      <td>
        <b>Other</b>
      </td>
    </tr>
    <tr valign="top">
      <td>
        <ul>
            <li><a href="configs/fast_rcnn">Fast R-CNN (ICCV'2015)</a></li>
            <li><a href="configs/faster_rcnn">Faster R-CNN (NeurIPS'2015)</a></li>
            <li><a href="configs/rpn">RPN (NeurIPS'2015)</a></li>
            <li><a href="configs/ssd">SSD (ECCV'2016)</a></li>
            <li><a href="configs/retinanet">RetinaNet (ICCV'2017)</a></li>
            <li><a href="configs/cascade_rcnn">Cascade R-CNN (CVPR'2018)</a></li>
            <li><a href="configs/yolo">YOLOv3 (ArXiv'2018)</a></li>
            <li><a href="configs/cornernet">CornerNet (ECCV'2018)</a></li>
            <li><a href="configs/grid_rcnn">Grid R-CNN (CVPR'2019)</a></li>
            <li><a href="configs/guided_anchoring">Guided Anchoring (CVPR'2019)</a></li>
            <li><a href="configs/fsaf">FSAF (CVPR'2019)</a></li>
            <li><a href="configs/centernet">CenterNet (CVPR'2019)</a></li>
            <li><a href="configs/libra_rcnn">Libra R-CNN (CVPR'2019)</a></li>
            <li><a href="configs/tridentnet">TridentNet (ICCV'2019)</a></li>
            <li><a href="configs/fcos">FCOS (ICCV'2019)</a></li>
            <li><a href="configs/reppoints">RepPoints (ICCV'2019)</a></li>
            <li><a href="configs/free_anchor">FreeAnchor (NeurIPS'2019)</a></li>
            <li><a href="configs/cascade_rpn">CascadeRPN (NeurIPS'2019)</a></li>
            <li><a href="configs/foveabox">Foveabox (TIP'2020)</a></li>
            <li><a href="configs/double_heads">Double-Head R-CNN (CVPR'2020)</a></li>
            <li><a href="configs/atss">ATSS (CVPR'2020)</a></li>
            <li><a href="configs/nas_fcos">NAS-FCOS (CVPR'2020)</a></li>
            <li><a href="configs/centripetalnet">CentripetalNet (CVPR'2020)</a></li>
            <li><a href="configs/autoassign">AutoAssign (ArXiv'2020)</a></li>
            <li><a href="configs/sabl">Side-Aware Boundary Localization (ECCV'2020)</a></li>
            <li><a href="configs/dynamic_rcnn">Dynamic R-CNN (ECCV'2020)</a></li>
            <li><a href="configs/detr">DETR (ECCV'2020)</a></li>
            <li><a href="configs/paa">PAA (ECCV'2020)</a></li>
            <li><a href="configs/vfnet">VarifocalNet (CVPR'2021)</a></li>
            <li><a href="configs/sparse_rcnn">Sparse R-CNN (CVPR'2021)</a></li>
            <li><a href="configs/yolof">YOLOF (CVPR'2021)</a></li>
            <li><a href="configs/yolox">YOLOX (CVPR'2021)</a></li>
            <li><a href="configs/deformable_detr">Deformable DETR (ICLR'2021)</a></li>
            <li><a href="configs/tood">TOOD (ICCV'2021)</a></li>
            <li><a href="configs/ddod">DDOD (ACM MM'2021)</a></li>
            <li><a href="configs/rtmdet">RTMDet (ArXiv'2022)</a></li>
            <li><a href="configs/conditional_detr">Conditional DETR (ICCV'2021)</a></li>
            <li><a href="configs/dab_detr">DAB-DETR (ICLR'2022)</a></li>
            <li><a href="configs/dino">DINO (ICLR'2023)</a></li>
            <li><a href="configs/glip">GLIP (CVPR'2022)</a></li>
            <li><a href="configs/ddq">DDQ (CVPR'2023)</a></li>
            <li><a href="projects/DiffusionDet">DiffusionDet (ArXiv'2023)</a></li>
            <li><a href="projects/EfficientDet">EfficientDet (CVPR'2020)</a></li>
            <li><a href="projects/ViTDet">ViTDet (ECCV'2022)</a></li>
            <li><a href="projects/Detic">Detic (ECCV'2022)</a></li>
            <li><a href="projects/CO-DETR">CO-DETR (ICCV'2023)</a></li>
      </ul>
      </td>
      <td>
        <ul>
          <li><a href="configs/mask_rcnn">Mask R-CNN (ICCV'2017)</a></li>
          <li><a href="configs/cascade_rcnn">Cascade Mask R-CNN (CVPR'2018)</a></li>
          <li><a href="configs/ms_rcnn">Mask Scoring R-CNN (CVPR'2019)</a></li>
          <li><a href="configs/htc">Hybrid Task Cascade (CVPR'2019)</a></li>
          <li><a href="configs/yolact">YOLACT (ICCV'2019)</a></li>
          <li><a href="configs/instaboost">InstaBoost (ICCV'2019)</a></li>
          <li><a href="configs/solo">SOLO (ECCV'2020)</a></li>
          <li><a href="configs/point_rend">PointRend (CVPR'2020)</a></li>
          <li><a href="configs/detectors">DetectoRS (ArXiv'2020)</a></li>
          <li><a href="configs/solov2">SOLOv2 (NeurIPS'2020)</a></li>
          <li><a href="configs/scnet">SCNet (AAAI'2021)</a></li>
          <li><a href="configs/queryinst">QueryInst (ICCV'2021)</a></li>
          <li><a href="configs/mask2former">Mask2Former (ArXiv'2021)</a></li>
          <li><a href="configs/condinst">CondInst (ECCV'2020)</a></li>
          <li><a href="projects/SparseInst">SparseInst (CVPR'2022)</a></li>
          <li><a href="configs/rtmdet">RTMDet (ArXiv'2022)</a></li>
          <li><a href="configs/boxinst">BoxInst (CVPR'2021)</a></li>
          <li><a href="projects/ConvNeXt-V2">ConvNeXt-V2 (Arxiv'2023)</a></li>
        </ul>
      </td>
      <td>
        <ul>
          <li><a href="configs/panoptic_fpn">Panoptic FPN (CVPR'2019)</a></li>
          <li><a href="configs/maskformer">MaskFormer (NeurIPS'2021)</a></li>
          <li><a href="configs/mask2former">Mask2Former (ArXiv'2021)</a></li>
          <li><a href="configs/XDecoder">XDecoder (CVPR'2023)</a></li>
        </ul>
      </td>
      <td>
        </ul>
          <li><b>Contrastive Learning</b></li>
        <ul>
        <ul>
          <li><a href="configs/selfsup_pretrain">SwAV (NeurIPS'2020)</a></li>
          <li><a href="configs/selfsup_pretrain">MoCo (CVPR'2020)</a></li>
          <li><a href="configs/selfsup_pretrain">MoCov2 (ArXiv'2020)</a></li>
        </ul>
        </ul>
        </ul>
          <li><b>Distillation</b></li>
        <ul>
        <ul>
          <li><a href="configs/ld">Localization Distillation (CVPR'2022)</a></li>
          <li><a href="configs/lad">Label Assignment Distillation (WACV'2022)</a></li>
        </ul>
        </ul>
          <li><b>Semi-Supervised Object Detection</b></li>
        <ul>
        <ul>
          <li><a href="configs/soft_teacher">Soft Teacher (ICCV'2021)</a></li>
        </ul>
        </ul>
      </ul>
      </td>
    </tr>
</td>
    </tr>
  </tbody>
</table>

<div align="center">
  <b>Components</b>
</div>
<table align="center">
  <tbody>
    <tr align="center" valign="bottom">
      <td>
        <b>Backbones</b>
      </td>
      <td>
        <b>Necks</b>
      </td>
      <td>
        <b>Loss</b>
      </td>
      <td>
        <b>Common</b>
      </td>
    </tr>
    <tr valign="top">
      <td>
      <ul>
        <li>VGG (ICLR'2015)</li>
        <li>ResNet (CVPR'2016)</li>
        <li>ResNeXt (CVPR'2017)</li>
        <li>MobileNetV2 (CVPR'2018)</li>
        <li><a href="configs/hrnet">HRNet (CVPR'2019)</a></li>
        <li><a href="configs/empirical_attention">Generalized Attention (ICCV'2019)</a></li>
        <li><a href="configs/gcnet">GCNet (ICCVW'2019)</a></li>
        <li><a href="configs/res2net">Res2Net (TPAMI'2020)</a></li>
        <li><a href="configs/regnet">RegNet (CVPR'2020)</a></li>
        <li><a href="configs/resnest">ResNeSt (ArXiv'2020)</a></li>
        <li><a href="configs/pvt">PVT (ICCV'2021)</a></li>
        <li><a href="configs/swin">Swin (CVPR'2021)</a></li>
        <li><a href="configs/pvt">PVTv2 (ArXiv'2021)</a></li>
        <li><a href="configs/resnet_strikes_back">ResNet strikes back (ArXiv'2021)</a></li>
        <li><a href="configs/efficientnet">EfficientNet (ArXiv'2021)</a></li>
        <li><a href="configs/convnext">ConvNeXt (CVPR'2022)</a></li>
        <li><a href="projects/ConvNeXt-V2">ConvNeXtv2 (ArXiv'2023)</a></li>
      </ul>
      </td>
      <td>
      <ul>
        <li><a href="configs/pafpn">PAFPN (CVPR'2018)</a></li>
        <li><a href="configs/nas_fpn">NAS-FPN (CVPR'2019)</a></li>
        <li><a href="configs/carafe">CARAFE (ICCV'2019)</a></li>
        <li><a href="configs/fpg">FPG (ArXiv'2020)</a></li>
        <li><a href="configs/groie">GRoIE (ICPR'2020)</a></li>
        <li><a href="configs/dyhead">DyHead (CVPR'2021)</a></li>
      </ul>
      </td>
      <td>
        <ul>
          <li><a href="configs/ghm">GHM (AAAI'2019)</a></li>
          <li><a href="configs/gfl">Generalized Focal Loss (NeurIPS'2020)</a></li>
          <li><a href="configs/seesaw_loss">Seasaw Loss (CVPR'2021)</a></li>
        </ul>
      </td>
      <td>
        <ul>
          <li><a href="configs/faster_rcnn/faster-rcnn_r50_fpn_ohem_1x_coco.py">OHEM (CVPR'2016)</a></li>
          <li><a href="configs/gn">Group Normalization (ECCV'2018)</a></li>
          <li><a href="configs/dcn">DCN (ICCV'2017)</a></li>
          <li><a href="configs/dcnv2">DCNv2 (CVPR'2019)</a></li>
          <li><a href="configs/gn+ws">Weight Standardization (ArXiv'2019)</a></li>
          <li><a href="configs/pisa">Prime Sample Attention (CVPR'2020)</a></li>
          <li><a href="configs/strong_baselines">Strong Baselines (CVPR'2021)</a></li>
          <li><a href="configs/resnet_strikes_back">Resnet strikes back (ArXiv'2021)</a></li>
        </ul>
      </td>
    </tr>
</td>
    </tr>
  </tbody>
</table>

Some other methods are also supported in [projects using MMDetection](./docs/en/notes/projects.md).

## FAQ

Please refer to [FAQ](docs/en/notes/faq.md) for frequently asked questions.

## Contributing

We appreciate all contributions to improve MMDetection. Ongoing projects can be found in out [GitHub Projects](https://github.com/open-mmlab/mmdetection/projects). Welcome community users to participate in these projects. Please refer to [CONTRIBUTING.md](.github/CONTRIBUTING.md) for the contributing guideline.

## Acknowledgement

MMDetection is an open source project that is contributed by researchers and engineers from various colleges and companies. We appreciate all the contributors who implement their methods or add new features, as well as users who give valuable feedbacks.
We wish that the toolbox and benchmark could serve the growing research community by providing a flexible toolkit to reimplement existing methods and develop their own new detectors.

## Citation

If you use this toolbox or benchmark in your research, please cite this project.

```
@article{mmdetection,
  title   = {{MMDetection}: Open MMLab Detection Toolbox and Benchmark},
  author  = {Chen, Kai and Wang, Jiaqi and Pang, Jiangmiao and Cao, Yuhang and
             Xiong, Yu and Li, Xiaoxiao and Sun, Shuyang and Feng, Wansen and
             Liu, Ziwei and Xu, Jiarui and Zhang, Zheng and Cheng, Dazhi and
             Zhu, Chenchen and Cheng, Tianheng and Zhao, Qijie and Li, Buyu and
             Lu, Xin and Zhu, Rui and Wu, Yue and Dai, Jifeng and Wang, Jingdong
             and Shi, Jianping and Ouyang, Wanli and Loy, Chen Change and Lin, Dahua},
  journal= {arXiv preprint arXiv:1906.07155},
  year={2019}
}
```

## License

This project is released under the [Apache 2.0 license](LICENSE).

## Projects in OpenMMLab

- [MMEngine](https://github.com/open-mmlab/mmengine): OpenMMLab foundational library for training deep learning models.
- [MMCV](https://github.com/open-mmlab/mmcv): OpenMMLab foundational library for computer vision.
- [MMPreTrain](https://github.com/open-mmlab/mmpretrain): OpenMMLab pre-training toolbox and benchmark.
- [MMagic](https://github.com/open-mmlab/mmagic): Open**MM**Lab **A**dvanced, **G**enerative and **I**ntelligent **C**reation toolbox.
- [MMDetection](https://github.com/open-mmlab/mmdetection): OpenMMLab detection toolbox and benchmark.
- [MMDetection3D](https://github.com/open-mmlab/mmdetection3d): OpenMMLab's next-generation platform for general 3D object detection.
- [MMRotate](https://github.com/open-mmlab/mmrotate): OpenMMLab rotated object detection toolbox and benchmark.
- [MMYOLO](https://github.com/open-mmlab/mmyolo): OpenMMLab YOLO series toolbox and benchmark.
- [MMSegmentation](https://github.com/open-mmlab/mmsegmentation): OpenMMLab semantic segmentation toolbox and benchmark.
- [MMOCR](https://github.com/open-mmlab/mmocr): OpenMMLab text detection, recognition, and understanding toolbox.
- [MMPose](https://github.com/open-mmlab/mmpose): OpenMMLab pose estimation toolbox and benchmark.
- [MMHuman3D](https://github.com/open-mmlab/mmhuman3d): OpenMMLab 3D human parametric model toolbox and benchmark.
- [MMSelfSup](https://github.com/open-mmlab/mmselfsup): OpenMMLab self-supervised learning toolbox and benchmark.
- [MMRazor](https://github.com/open-mmlab/mmrazor): OpenMMLab model compression toolbox and benchmark.
- [MMFewShot](https://github.com/open-mmlab/mmfewshot): OpenMMLab fewshot learning toolbox and benchmark.
- [MMAction2](https://github.com/open-mmlab/mmaction2): OpenMMLab's next-generation action understanding toolbox and benchmark.
- [MMTracking](https://github.com/open-mmlab/mmtracking): OpenMMLab video perception toolbox and benchmark.
- [MMFlow](https://github.com/open-mmlab/mmflow): OpenMMLab optical flow toolbox and benchmark.
- [MMEditing](https://github.com/open-mmlab/mmediting): OpenMMLab image and video editing toolbox.
- [MMGeneration](https://github.com/open-mmlab/mmgeneration): OpenMMLab image and video generative models toolbox.
- [MMDeploy](https://github.com/open-mmlab/mmdeploy): OpenMMLab model deployment framework.
- [MIM](https://github.com/open-mmlab/mim): MIM installs OpenMMLab packages.
- [MMEval](https://github.com/open-mmlab/mmeval): A unified evaluation library for multiple machine learning libraries.
- [Playground](https://github.com/open-mmlab/playground): A central hub for gathering and showcasing amazing projects built upon OpenMMLab.

## 論文實驗模型清單

詳見[論文實驗模型清單](docs/paper_experiment_model_manifest.md)。
