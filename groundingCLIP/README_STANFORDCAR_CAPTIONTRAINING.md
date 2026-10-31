# StanfordCar CLIP Description + Neg10 使用說明

這份文件說明如何在 Stanford Cars finetune GroundingCLIP 時，使用每張圖的
CLIP description 取代正類 class-name prompt，並搭配 10 個負類 description
做訓練。

對應的訓練 configs：

```text
configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_obj365-pretrain_20e_stanfordcar_model_clipdesc_neg10.py
configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model_clipdesc_neg10.py
configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model_clipdesc_neg10_multiVal.py
```

StanfordCar checkpoint 轉測 COCO 時使用的 NoTextSA evaluation configs：

```text
configs/groundingCLIP/swin-t_clip-large_no_text_sa_test_coco_from_stanfordcar_brand.py
configs/groundingCLIP/swin-t_clip-large_no_text_sa_test_coco_from_stanfordcar_model.py
configs/groundingCLIP/swin-t_clip-large_no_text_sa_test_coco_from_stanfordcar_type.py
```

## 1. 目的

一般 StanfordCar config 會直接使用類別名稱當 text prompt，例如
`Audi TT Coupe 2012`。這個版本改成使用每張圖自己的 description：

1. 每張訓練圖仍然保留原本的 ground-truth car class label。
2. 正類位置的文字會換成該圖 JSON 內的 `clip_description`。
3. 其他類別位置會各自從同類別 description pool 隨機抽一筆負類描述。
4. `RandomLoadText(max_num_samples=11)` 會抽出正類，再補足 10 個負類。
5. `gt_bboxes_labels` 會被 remap 到抽樣後的 11 個 text indices。

Stanford Cars 通常每張圖只有一個正類，因此每次訓練會看到：

```text
1 個正類 image description + 10 個負類 description
```

目前使用的 no text self-attention 版本是：

```text
configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_obj365-pretrain_20e_stanfordcar_model_clipdesc_neg10.py
configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model_clipdesc_neg10.py
configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model_clipdesc_neg10_multiVal.py
```

這些版本使用 CLIP-large、NoTextSA、model-label split
(`train189Modellabel.json` / `val189Modellabel.json`)，並維持 caption
neg10 訓練設定。不要使用舊的 encoder text self-attention caption config。

如果訓練中想在同一個 validation epoch 內同時評估 StanfordCar model、
StanfordCar type、StanfordCar brand 與 COCO val2017，可以使用 multiVal
版本：

```text
configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model_clipdesc_neg10_multiVal.py
```

## 2. Description JSON 格式

Description JSON 的 NAS 位置：

```text
http://140.123.102.234/car196_all_descriptions_clip77_clean.json
```

建議放到 StanfordCar annotation 目錄：

```bash
wget -O data/StanfordCar/annotations/car196_all_descriptions_clip77_clean.json \
  http://140.123.102.234/car196_all_descriptions_clip77_clean.json
```

JSON 檔必須是一個 list。每筆 record 至少要有：

- `file_name`：用來對應 COCO image record 的圖片檔名。
- `clip_description`：實際餵給 CLIP text encoder 的短描述。

範例：

```json
[
  {
    "file_name": "00001.jpg",
    "original_description": "The photo shows a white Audi TT S Line ...",
    "clip_description": "a white Audi TT S Line 2.0TDI Coupe, black roof, two doors, distinctive grille, single-unit headlights, single-unit taillights, small.",
    "original_token_count": 101,
    "clip_token_count": 37,
    "was_compressed": true
  }
]
```

Dataset wrapper 只會用到 `file_name` 與 `clip_description`。其他欄位只是
metadata，可以保留但不是必要欄位。

比對規則：

- wrapper 使用 `os.path.basename(img_path)` 比對，所以 `00001.jpg` 可以對應
  `data/StanfordCar/images/cars_trainval/00001.jpg`。
- 被 wrapped dataset 使用到的每張訓練圖都必須有一筆 description record。
- 缺少 `file_name` 或 `clip_description` 的 record 會被略過。
- 訓練圖找不到對應 description 時會直接 raise `KeyError`。

如果你的 JSON 欄位名稱不同，需要在 config 設定 `description_key` 與
`file_name_key`。

## 3. Dataset Wrapper 行為

新 wrapper 註冊名稱：

```python
type="StanfordCarDescriptionDataset"
```

實作位置：

```text
mmdet/datasets/stanfordcar_description_dataset.py
```

它會包住原本的 StanfordCar `CocoDataset`，並在 pipeline 執行前注入 `texts`
欄位。

### 3.1 建立每類 Description Pool

`full_init()` 時，wrapper 會掃過 wrapped dataset split，建立每個 local class
index 對應的 description pool：

```text
class_description_pool[class_id] = [
  clip_description_from_image_1,
  clip_description_from_image_2,
  ...
]
```

在目前訓練 config 中，wrapped split 由 `train_ann_file` 決定。196 類版本
使用 `annotations/train.json`；model-label caption 版本使用
`annotations/train189Modellabel.json`。負類 description 候選只會從該 train
split 建立。

如果某個類別在該 split 沒有任何 description，wrapper 會 fallback 到
`metainfo["classes"]` 裡的 class name。

### 3.2 每張圖注入 Text Candidates

每張訓練圖會產生一份長度等於類別數的 `texts`：

```python
texts = [
    ["negative description sampled from class 0"],
    ["positive description for this image"],
    ["negative description sampled from class 2"],
    ...
]
```

正類 class slot 會被換成該圖的 `clip_description`。其他 class slots 則各自
從同 class 的 train-split description pool 隨機抽一筆。

送進 `RandomLoadText` 前的格式是：

```text
texts: List[List[str]]
len(texts) = num_classes
```

例如 196 類版本是 `len(texts)=196`；model-label 版本是
`len(texts)=189`。

## 4. RandomLoadText 抽樣與 Label Remap

訓練 pipeline 必須包含：

```python
dict(
    type="RandomLoadText",
    max_num_samples=11,
    padding_to_max=True,
    padding_value="",
)
```

因為 Stanford Cars 的 `num_classes >= max_num_samples`，所以
`RandomLoadText` 會走 fixed-class negative sampling path。196 類版本是
`num_classes=196`；model-label 版本是 `num_classes=189`。

1. 從 `gt_bboxes_labels` 讀出正類 labels。
2. 抽負類 class ids，補到 `max_num_samples`。
3. 將正類與負類 class ids shuffle。
4. 將 `texts: List[List[str]]` 攤平成 `texts: List[str]`。
5. 將 `gt_bboxes_labels` 從原本 class id remap 成抽樣後 text index。
6. 產生 `text_masks`。

一般單物件 StanfordCar 圖片會變成：

```text
before RandomLoadText:
  gt_bboxes_labels = [original_class_id]
  texts length = num_classes

after RandomLoadText:
  gt_bboxes_labels = [new_index_between_0_and_10]
  texts length = 11
  text_masks = [True, True, ..., True]
```

抽樣後的順序是 random 的，所以正類 description 不保證在 index 0。模型靠
remap 後的 `gt_bboxes_labels` 判斷哪個 sampled text slot 是正類。

### 4.1 目前負語句挑選邏輯

目前的 caption JSON 與 sampling 流程是：

- `car196_all_descriptions_clip77_clean.json` 內有 8144 個 captions，每張圖
  1 個 caption。
- `StanfordCarDescriptionDataset` 會把這些 captions 依照類別建立 pool。
- 每個 sample 會建立 `num_classes` 個 text slots。以 model-label config
  為例，`num_classes=189`：
  - 正類 slot：放當前圖片的 caption。
  - 其他 188 類 slot：每類隨機抽 1 個 caption。
- `RandomLoadText(max_num_samples=11)` 再從這 189 個 slots 裡抽：
  - 1 個正語句。
  - 10 個負語句。

因此 neg10 設定不是從 8144 個 captions 裡直接抽 10 句，而是先由
`StanfordCarDescriptionDataset` 為每個類別準備 1 個候選 caption，再由
`RandomLoadText` 抽 class slots。

如果要使用所有 model-label 類別作為候選負語句，可以在 config 改成：

```python
max_num_samples = 189
```

這會變成大約：

```text
1 positive caption + 188 negative captions
```

但這仍然不是「8144 個 captions 全部都當負語句」。目前最多是「每個負類別
抽 1 個 caption」。

## 5. Config 必要設定

### 5.1 Data Paths

設定 StanfordCar root、annotation files 與 description JSON。196 類版本使用：

```python
data_root = "data/StanfordCar/"
train_ann_file = "annotations/train.json"
val_ann_file = "annotations/val.json"
test_ann_file = "annotations/test.json"
description_file = (
    "data/StanfordCar/annotations/"
    "car196_all_descriptions_clip77_clean.json"
)
```

model-label caption 版本使用：

```python
data_root = "data/StanfordCar/"
train_ann_file = "annotations/train189Modellabel.json"
val_ann_file = "annotations/val189Modellabel.json"
description_file = (
    "data/StanfordCar/annotations/"
    "car196_all_descriptions_clip77_clean.json"
)
```

### 5.2 Sampled Text 數量

每張圖抽 11 個 texts：

```python
max_num_samples = 11

model = dict(
    bbox_head=dict(num_classes=max_num_samples),
)
```

這個值要和 checkpoint head shape 對齊。neg10 訓練 config 使用的是
`num_classes=11`，不是資料集原始類別數 196 或 189。

### 5.3 CLIP Text Prompt Template

Description 本身已經是完整 prompt，不要再額外加 `a photo of a {}`：

```python
model = dict(
    language_model=dict(prompt_template="{}", freeze=True),
)
```

`prompt_template="{}"` 代表 CLIP text encoder 會直接 encode JSON 內的
`clip_description`。

### 5.4 Pretrain Checkpoint

`load_from` 要設定成你自己環境中的 NoTextSA pretrain checkpoint 路徑。
每個使用者的 `work_dirs_H200/`、NAS mount、或 checkpoint 下載位置都可能不同，
因此訓練前請先確認檔案實際位置。

目前文檔主線使用下列 NoTextSA / CLIP-large 權重：

```bash
mkdir -p checkpoints
wget -O checkpoints/groundingCLIP_cliplarge_COCO_epoch_24.pth \
  http://140.123.102.234/groundingCLIP_weight/groundingCLIP_cliplarge_COCO_epoch_24.pth
wget -O checkpoints/groundingCLIP_NoTextSA_o365v1_epoch_20.pth \
  http://140.123.102.234/groundingCLIP_weight/groundingCLIP_NoTextSA_o365v1_epoch_20.pth
wget -O checkpoints/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_brand_epoch_20.pth \
  http://140.123.102.234/groundingCLIP_weight/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_brand_epoch_20.pth
wget -O checkpoints/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_model_epoch_20.pth \
  http://140.123.102.234/groundingCLIP_weight/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_model_epoch_20.pth
wget -O checkpoints/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_type_epoch_20.pth \
  http://140.123.102.234/groundingCLIP_weight/groundingCLIP_NoTextSA_pretrainCOCO_stanfordcar_type_epoch_20.pth
```

對應的 NoTextSA pretrain configs 是：

```text
configs/groundingCLIP/swin-t_clip-large_scratch_1x_coco_no_text_self_attention.py
configs/groundingCLIP/swin-t_clip-large_scratch_30e_obj365FreezeCLIP4xH200COCOVal_no_text_self_attention.py
```

如果你的 checkpoint 放在其他地方，請直接修改 config：

```python
load_from = "/path/to/your/pretrain_checkpoint.pth"
```

或在執行訓練時用 `--cfg-options` 覆蓋：

```bash
python tools/train.py \
  configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model_clipdesc_neg10.py \
  --work-dir work_dirs_H200/stanfordcar_clipdesc_neg10 \
  --cfg-options load_from=/path/to/your/pretrain_checkpoint.pth
```

同時關掉 backbone 自己的 init config，改由 `load_from` 載入：

```python
model = dict(
    backbone=dict(init_cfg=None),
)
```

### 5.5 Train Dataloader

train dataset 需要用 `StanfordCarDescriptionDataset` 包住 `CocoDataset`：

```python
train_dataloader = dict(
    dataset=dict(
        type="StanfordCarDescriptionDataset",
        description_file=description_file,
        description_key="clip_description",
        dataset=dict(
            type="CocoDataset",
            data_root=data_root,
            ann_file=train_ann_file,
            data_prefix=dict(img="images/cars_trainval/"),
            metainfo=metainfo,
            filter_cfg=dict(filter_empty_gt=True, min_size=32),
            pipeline=train_pipeline,
        ),
    ),
)
```

wrapped dataset 的 `pipeline` 會被 wrapper 拿出來，等 `texts` 注入後才執行。
因此 `RandomLoadText` 要留在 `train_pipeline` 裡。

### 5.6 PackDetInputs Meta Keys

訓練 pipeline 的 `PackDetInputs` 必須保留 `texts` 與 `text_masks`：

```python
dict(
    type="PackDetInputs",
    meta_keys=(
        "img_id",
        "img_path",
        "ori_shape",
        "img_shape",
        "scale_factor",
        "flip",
        "flip_direction",
        "texts",
        "text_masks",
    ),
)
```

如果漏掉這兩個 key，抽樣後的 text prompts 不會被傳進 model。

## 6. Training

no text self-attention、CLIP-large、COCO pretrain 的 model-label caption
neg10 版本：

```bash
python tools/train.py \
  configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model_clipdesc_neg10.py \
  --work-dir work_dirs_H200/stanfordcar_model_clipdesc_neg10_no_text_sa
```

如果需要每次 validation 同時跑 StanfordCar type、brand 與 COCO val2017：

```bash
python tools/train.py \
  configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model_clipdesc_neg10_multiVal.py \
  --work-dir work_dirs_H200/stanfordcar_model_clipdesc_neg10_no_text_sa_multiVal
```

no text self-attention、CLIP-large、Objects365 pretrain 的 model-label
caption neg10 版本：

```bash
python tools/train.py \
  configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_obj365-pretrain_20e_stanfordcar_model_clipdesc_neg10.py \
  --work-dir work_dirs_H200/stanfordcar_model_clipdesc_neg10_no_text_sa_o365
```

## 7. Evaluation

訓練 config 內的一般 validation 會使用標準 `CocoDataset` 搭配
`return_classes=True`。val/test 不會使用每張圖的 description。

若要用 finetune 後 checkpoint 轉測 COCO val2017，使用：

```bash
python tools/test.py \
  configs/groundingCLIP/swin-t_clip-large_no_text_sa_test_coco_from_stanfordcar_model.py \
  work_dirs_H200/stanfordcar_model_clipdesc_neg10_no_text_sa/best_coco_bbox_mAP.pth
```

caption neg10 finetune config 仍然保留：

```python
max_num_samples = 11
model = dict(
    bbox_head=dict(num_classes=max_num_samples),
)
```

這是為了讓 neg10 finetune checkpoint 載入時，不會遇到 denoising label
embedding shape mismatch。實際 evaluation 時，NoTextSA GroundingCLIP 仍會從
test dataset runtime 提供的 class list 評估目標資料集類別。

### 7.1 Multi-Dataset Validation

新增的 multiVal config：

```text
configs/groundingCLIP/captions/swin-t_clip-large_no_text_sa_coco-pretrain_20e_stanfordcar_model_clipdesc_neg10_multiVal.py
```

這個 config 使用 `MultiSourceValLoop`。validation 時會先跑原本的
StanfordCar model validation，接著在同一個 val epoch 內跑額外的 evaluation
datasets。

要在其他 config 啟用同樣流程，加入：

```python
val_cfg = dict(
    type="MultiSourceValLoop",
    extra_evals=[
        dict(
            preset="stanfordcar_type_brand_coco",
            data_root=data_root,
            stanfordcar_pipeline=test_pipeline,
            coco_pipeline=coco_test_pipeline,
            backend_args=backend_args,
        ),
    ],
)
```

`stanfordcar_type_brand_coco` preset 會展開成：

- `stanfordcar_type`：`data/StanfordCar/annotations/val14label.json`
- `stanfordcar_brand`：`data/StanfordCar/annotations/val50Brandlabel.json`
- `coco_val2017`：`data/coco/annotations/instances_val2017.json`

可選 override：

- `batch_size`, `num_workers`
- `type_ann_file`, `brand_ann_file`
- `coco_data_root`, `coco_ann_file`

額外 metrics 會加 prefix，例如：

- `stanfordcar_type/coco/bbox_mAP`
- `stanfordcar_brand/coco/bbox_mAP`
- `coco_val2017/coco/bbox_mAP`

主 validation metric 保持原 key，所以
`default_hooks.checkpoint.save_best="coco/bbox_mAP"` 仍會追蹤主要的
StanfordCar model validation；若要改追蹤額外 dataset，才需要把 `save_best`
改成 prefixed metric key。

### 7.2 StanfordCar / COCO Evaluation

如果 checkpoint 是用 StanfordCar model-label 的 clip-description neg10 config
finetune 出來，也可以用下列 configs 做跨 label-space evaluation：

```text
configs/groundingCLIP/swin-t_clip-large_no_text_sa_test_coco_from_stanfordcar_brand.py
configs/groundingCLIP/swin-t_clip-large_no_text_sa_test_coco_from_stanfordcar_model.py
configs/groundingCLIP/swin-t_clip-large_no_text_sa_test_coco_from_stanfordcar_type.py
```

用途：

- `*_brand.py`：使用 brand-finetuned checkpoint 轉測 COCO `val2017`。
- `*_model.py`：使用 model-finetuned checkpoint 轉測 COCO `val2017`。
- `*_type.py`：使用 type-finetuned checkpoint 轉測 COCO `val2017`。

這三個 config 的 `load_from = None`，測試時請把 finetune 後的 checkpoint
當作 `tools/test.py` 的第二個參數傳入：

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

這些 evaluation configs 使用 NoTextSA detector，實際評估類別會由 eval
dataset 的 `return_classes=True` 在 runtime 提供。

## 8. 常見檢查項目

訓練前建議確認：

- 196 類版本需要 `data/StanfordCar/annotations/train.json`。
- model-label 版本需要 `data/StanfordCar/annotations/train189Modellabel.json`
  與 `data/StanfordCar/annotations/val189Modellabel.json`。
- zero-shot eval 需要 `data/StanfordCar/annotations/test.json`。
- `data/StanfordCar/annotations/car196_all_descriptions_clip77_clean.json` 存在。
- JSON records 的 `file_name` basename 能對上 COCO image filenames。
- `RandomLoadText(max_num_samples=11)` 在 `train_pipeline` 內。
- `PackDetInputs` 有包含 `texts` 與 `text_masks`。
- `model.bbox_head.num_classes` 等於 `max_num_samples`。
- `language_model.prompt_template` 是 `"{}"`。
