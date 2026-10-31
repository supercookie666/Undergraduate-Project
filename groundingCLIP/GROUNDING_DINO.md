# GroundingDINO Guide

這份文件整理本 repo 中 GroundingDINO 的常見使用方式，重點放在：

- 如何準備 config 與 checkpoint
- 如何做單張影像 inference
- 如何做整個資料集的 evaluation
- 如何從 pretrain checkpoint 開始 finetune
- GroundingDINO 常見的特殊參數與限制

StanfordCar 相關 config / weight 會放在本文中當作實際範例，但本文主體
不是只針對 StanfordCar。

## 1. GroundingDINO 在這個 Repo 的位置

主要檔案與目錄：

- Configs:
  [configs/grounding_dino](configs/grounding_dino)
- Model:
  [mmdet/models/detectors/grounding_dino.py](mmdet/models/detectors/grounding_dino.py)
- Inference demo:
  [demo/image_demo.py](demo/image_demo.py)
- Testing entry:
  [tools/test.py](tools/test.py)
- Training entry:
  [tools/train.py](tools/train.py)
- Distributed scripts:
  [tools/dist_train.sh](tools/dist_train.sh),
  [tools/dist_test.sh](tools/dist_test.sh)

## 2. Configs And Checkpoints

### 2.1 Repo 內常用的 GroundingDINO Config

| Purpose | Config |
| --- | --- |
| COCO scratch / pretrain baseline | [configs/grounding_dino/grounding_dino_swin-t_scratch_1x_coco.py](configs/grounding_dino/grounding_dino_swin-t_scratch_1x_coco.py) |
| StanfordCar brand finetune from COCO epoch 7 | [configs/grounding_dino/grounding_dino_swin-t_finetune_8xb8_20e_stanfordcarBrand_from_epoch7.py](configs/grounding_dino/grounding_dino_swin-t_finetune_8xb8_20e_stanfordcarBrand_from_epoch7.py) |
| StanfordCar type finetune from COCO epoch 7 | [configs/grounding_dino/grounding_dino_swin-t_finetune_8xb8_20e_stanfordcarType_from_epoch7.py](configs/grounding_dino/grounding_dino_swin-t_finetune_8xb8_20e_stanfordcarType_from_epoch7.py) |
| StanfordCar model finetune from COCO epoch 7 | [configs/grounding_dino/grounding_dino_swin-t_finetune_8xb8_20e_stanfordcarModel_from_epoch7.py](configs/grounding_dino/grounding_dino_swin-t_finetune_8xb8_20e_stanfordcarModel_from_epoch7.py) |

### 2.2 目前提供的 NAS Checkpoints

| Stage | Weight |
| --- | --- |
| COCO epoch 7 | `sftp://david@140.123.102.234/web/groundingDINO_weight/groundingDINO_COCO_epoch_7.pth` |
| StanfordCar brand epoch 20 | `sftp://david@140.123.102.234/web/groundingDINO_weight/groundingDINO_pretrainCOCO_stanfordcar_brand_epoch_20.pth` |
| StanfordCar type epoch 16 | `sftp://david@140.123.102.234/web/groundingDINO_weight/groundingDINO_pretrainCOCO_stanfordcar_type_epoch_16.pth` |
| StanfordCar model epoch 20 | `sftp://david@140.123.102.234/web/groundingDINO_weight/groundingDINO_pretrainCOCO_stanfordcar_model_epoch_20.pth` |

### 2.3 Checkpoint 準備

建議先把權重同步到本機，例如：

```bash
mkdir -p checkpoints/grounding_dino

scp david@140.123.102.234:/web/groundingDINO_weight/groundingDINO_COCO_epoch_7.pth \
  checkpoints/grounding_dino/

scp david@140.123.102.234:/web/groundingDINO_weight/groundingDINO_pretrainCOCO_stanfordcar_brand_epoch_20.pth \
  checkpoints/grounding_dino/

scp david@140.123.102.234:/web/groundingDINO_weight/groundingDINO_pretrainCOCO_stanfordcar_type_epoch_16.pth \
  checkpoints/grounding_dino/

scp david@140.123.102.234:/web/groundingDINO_weight/groundingDINO_pretrainCOCO_stanfordcar_model_epoch_20.pth \
  checkpoints/grounding_dino/
```

如果 checkpoint 已經掛載在 NAS 路徑上，也可以直接在命令列中使用該路徑。

### 2.4 BERT And NLTK Dependency

這個 repo 內的 GroundingDINO 使用 BERT text encoder。

因此要注意：

- `lang_model_name='bert-base-uncased'` 需要可被 `transformers` 讀到
- 如果執行環境無法連 Hugging Face，需先把 BERT model/tokenizer
  下載到本地，再把 config 中的 `lang_model_name` 改成本地路徑
- Phrase grounding 若走自動名詞片語抽取，可能會依賴 NLTK 資源

如果只是做 closed-set 或 open-vocabulary 類別列表推論，
通常只要先確保 BERT 權重可正常載入即可。

## 3. Inference

這個 repo 最直接的 inference 入口是：

- `demo/image_demo.py`

GroundingDINO 常見有四種使用方式：

1. Closed-set object detection
2. Open-vocabulary object detection
3. Phrase grounding
4. Referring expression comprehension

### 3.1 Closed-Set Detection

如果 config 的 test dataloader 已經帶有資料集類別資訊，也可以直接用
dataset class names 做推論。

COCO 類別的範例：

```bash
python demo/image_demo.py \
  demo/demo.jpg \
  configs/grounding_dino/grounding_dino_swin-t_scratch_1x_coco.py \
  --weights checkpoints/grounding_dino/groundingDINO_COCO_epoch_7.pth \
  --texts '$: coco' \
  --pred-score-thr 0.3 \
  --out-dir outputs/gdino_coco
```

如果類別很多，例如 LVIS 或自訂超大 label map，建議使用
`--chunked-size`：

```bash
python demo/image_demo.py \
  demo/demo.jpg \
  configs/grounding_dino/grounding_dino_swin-t_scratch_1x_coco.py \
  --weights checkpoints/grounding_dino/groundingDINO_COCO_epoch_7.pth \
  --texts '$: lvis' \
  --chunked-size 40 \
  --batch-size 1 \
  --palette random \
  --out-dir outputs/gdino_lvis
```

### 3.2 Open-Vocabulary Detection

如果你要手動輸入類別名稱，建議使用：

- `--texts 'class_a . class_b . class_c .'`
- `--custom-entities`

例如：

```bash
python demo/image_demo.py \
  demo/demo.jpg \
  configs/grounding_dino/grounding_dino_swin-t_scratch_1x_coco.py \
  --weights checkpoints/grounding_dino/groundingDINO_COCO_epoch_7.pth \
  --texts 'car . bus . truck .' \
  --custom-entities \
  --pred-score-thr 0.3 \
  --out-dir outputs/gdino_open_vocab
```

StanfordCar type 的例子：

```bash
python demo/image_demo.py \
  data/StanfordCar/images/cars_trainval/00001.jpg \
  configs/grounding_dino/grounding_dino_swin-t_finetune_8xb8_20e_stanfordcarType_from_epoch7.py \
  --weights checkpoints/grounding_dino/groundingDINO_pretrainCOCO_stanfordcar_type_epoch_16.pth \
  --texts 'sedan . suv . coupe .' \
  --custom-entities \
  --pred-score-thr 0.25 \
  --out-dir outputs/gdino_stanfordcar_type
```

### 3.3 Phrase Grounding

這種模式下，你直接輸入一句自然語句，讓 GroundingDINO 自動抽取名詞片語。

```bash
python demo/image_demo.py \
  demo/demo.jpg \
  configs/grounding_dino/grounding_dino_swin-t_scratch_1x_coco.py \
  --weights checkpoints/grounding_dino/groundingDINO_COCO_epoch_7.pth \
  --texts 'There is a red car next to a bus.'
```

如果你不想依賴自動抽詞，也可以手動指定 `tokens_positive`：

```bash
python demo/image_demo.py \
  demo/demo.jpg \
  configs/grounding_dino/grounding_dino_swin-t_scratch_1x_coco.py \
  --weights checkpoints/grounding_dino/groundingDINO_COCO_epoch_7.pth \
  --texts 'There is a red car next to a bus.' \
  --tokens-positive "[[[11,18]], [[29,32]]]"
```

### 3.4 Referring Expression Comprehension

如果你想讓模型把整句描述視為單一 referential expression，可以設：

- `--tokens-positive -1`

例如：

```bash
python demo/image_demo.py \
  demo/demo.jpg \
  configs/grounding_dino/grounding_dino_swin-t_scratch_1x_coco.py \
  --weights checkpoints/grounding_dino/groundingDINO_COCO_epoch_7.pth \
  --texts 'the red car on the right.' \
  --tokens-positive -1 \
  --pred-score-thr 0.2
```

### 3.5 使用完整 Label Map 做推論

如果你有一份 label map JSON，不想手動輸入所有類別名稱，可以先組出 prompt。

StanfordCar model 的例子：

```bash
TEXTS=$(python -c "import json; d=json.load(open('data/StanfordCar/annotations/stanford_car_label_map_Model.json')); print(' . '.join(d[k] for k in sorted(d, key=lambda x: int(x))))")

python demo/image_demo.py \
  data/StanfordCar/images/cars_trainval/00001.jpg \
  configs/grounding_dino/grounding_dino_swin-t_finetune_8xb8_20e_stanfordcarModel_from_epoch7.py \
  --weights checkpoints/grounding_dino/groundingDINO_pretrainCOCO_stanfordcar_model_epoch_20.pth \
  --texts "$TEXTS" \
  --custom-entities \
  --chunked-size 40 \
  --batch-size 1 \
  --pred-score-thr 0.25 \
  --out-dir outputs/gdino_stanfordcar_model
```

同樣的方法也可用在其他自訂資料集，只要把 label map JSON 換掉即可。

## 4. Evaluation

如果你要跑整個資料集的 mAP / metric，直接使用 `tools/test.py`。
這種情況通常不需要手動傳 `--texts`，因為 prompt 由 config 的
dataset / metainfo / `return_classes=True` 提供。

### 4.1 Single-GPU

COCO baseline：

```bash
python tools/test.py \
  configs/grounding_dino/grounding_dino_swin-t_scratch_1x_coco.py \
  checkpoints/grounding_dino/groundingDINO_COCO_epoch_7.pth \
  --work-dir work_dirs_H200/gdino_coco_eval
```

StanfordCar brand：

```bash
python tools/test.py \
  configs/grounding_dino/grounding_dino_swin-t_finetune_8xb8_20e_stanfordcarBrand_from_epoch7.py \
  checkpoints/grounding_dino/groundingDINO_pretrainCOCO_stanfordcar_brand_epoch_20.pth \
  --work-dir work_dirs_H200/gdino_stanfordcar_brand_eval
```

StanfordCar type：

```bash
python tools/test.py \
  configs/grounding_dino/grounding_dino_swin-t_finetune_8xb8_20e_stanfordcarType_from_epoch7.py \
  checkpoints/grounding_dino/groundingDINO_pretrainCOCO_stanfordcar_type_epoch_16.pth \
  --work-dir work_dirs_H200/gdino_stanfordcar_type_eval
```

StanfordCar model：

```bash
python tools/test.py \
  configs/grounding_dino/grounding_dino_swin-t_finetune_8xb8_20e_stanfordcarModel_from_epoch7.py \
  checkpoints/grounding_dino/groundingDINO_pretrainCOCO_stanfordcar_model_epoch_20.pth \
  --work-dir work_dirs_H200/gdino_stanfordcar_model_eval
```

### 4.2 Multi-GPU

```bash
bash tools/dist_test.sh <config> <checkpoint> <gpus> --work-dir <work_dir>
```

### 4.3 儲存可視化結果

如果想把 evaluation 的結果圖存下來：

```bash
python tools/test.py \
  configs/grounding_dino/grounding_dino_swin-t_scratch_1x_coco.py \
  checkpoints/grounding_dino/groundingDINO_COCO_epoch_7.pth \
  --work-dir work_dirs_H200/gdino_eval_vis \
  --show-dir preds
```

## 5. Training And Finetuning

### 5.1 Single-GPU

```bash
python tools/train.py <config> --work-dir <work_dir>
```

如果你要從某個 checkpoint 開始 finetune，建議用 `--cfg-options`
覆蓋 `load_from`，不要把路徑寫死在文件裡。

例如從 COCO epoch 7 繼續 finetune StanfordCar brand：

```bash
python tools/train.py \
  configs/grounding_dino/grounding_dino_swin-t_finetune_8xb8_20e_stanfordcarBrand_from_epoch7.py \
  --work-dir work_dirs_H200/gdino_stanfordcar_brand_from_epoch7 \
  --cfg-options load_from='checkpoints/grounding_dino/groundingDINO_COCO_epoch_7.pth'
```

### 5.2 Multi-GPU

```bash
bash tools/dist_train.sh <config> <gpus> --work-dir <work_dir>
```

從指定 checkpoint 開始 finetune：

```bash
bash tools/dist_train.sh <config> <gpus> \
  --work-dir <work_dir> \
  --cfg-options load_from='checkpoints/grounding_dino/groundingDINO_COCO_epoch_7.pth'
```

### 5.3 Resume

如果你要從中斷的訓練續跑：

```bash
python tools/train.py <config> --work-dir <work_dir> --resume
```

或指定 checkpoint：

```bash
python tools/train.py <config> --work-dir <work_dir> \
  --resume <checkpoint>
```

## 6. Important Settings And Pitfalls

### 6.1 `chunked_size`

`chunked_size` 用於把大量類別切成多段 prompt 分批推論。

適用情境：

- LVIS / Objects365 / 大型自訂 label map
- brand / model 這種類別較多的 open-vocabulary inference

需要注意：

- `chunked_size > 0` 時，GroundingDINO `predict()` 只支援
  `batch_size=1`
- 所以一旦你用 `--chunked-size`，就應該把 `--batch-size` 維持為 `1`
- 若 config 內 `test_cfg.chunked_size > 0`，通常 val/test dataloader
  也要保持 `batch_size=1`
- chunk 太大時，文字 token 長度可能超過上限，模型也會在執行時發出警告

### 6.2 `RandomSamplingNegPos`

這個 transform 常用在 open-vocabulary finetune config 中，例如
StanfordCar brand / type / model 那三份 finetune config。

它的主要作用：

- 依照 GT labels 動態組合當前 image 的文字 prompt
- 保留 positive labels
- 額外抽樣 negative labels
- 把文字長度控制在 `max_tokens` 以內
- 產生 `tokens_positive` 給 detector 建 positive map

實務上要注意：

- `label_map_file` 必須和資料集任務一致
- `RandomSamplingNegPos.max_tokens` 應與
  `model.language_model.max_tokens` 一致
- 如果 positive labels 已經太長，transform 可能刪掉部分 boxes
- 若看到
  `WARNING: removed ... boxes due to positive caption overflow`
  代表這個 batch 的標註已被截斷

### 6.3 `bbox_head.num_classes`

對這個 repo 內的 GroundingDINO open-vocabulary 設定，
`bbox_head.num_classes` 不應直接理解成資料集真實類別數。

特別是 StanfordCar 這幾份 finetune config 裡的：

```python
model = dict(
    bbox_head=dict(
        num_classes=256,
    ),
)
```

這個 `256` 不應直接改成 `14`、`50`、`189` 等資料集類別數。

否則常見後果是：

- checkpoint 載入不相容
- head 行為和原本的 open-vocabulary 設定不一致

### 6.4 Dataset 需要提供文字資訊

如果你要跑 open-vocabulary evaluation 或 finetune，通常要確認：

- dataset 有 `text` 或可由 `label_map_file` 產生文字字典
- `return_classes=True`
- `PackDetInputs.meta_keys` 保留
  `text`、`custom_entities`、`tokens_positive`

例如 `ODVGDataset` 在這個 repo 中就依賴：

- `need_text=True`
- `label_map_file=...`
- `return_classes=True`

少掉這些欄位，GroundingDINO 的文字對齊流程通常會直接壞掉。

### 6.5 `custom_entities`

當你輸入的是手動列出的類別名稱，而不是自然語句時，
建議開啟 `--custom-entities`。

建議格式：

```text
car . bus . truck .
```

這樣 GroundingDINO 會把每個 entity 當成獨立的候選類別處理。

### 6.6 `tokens_positive`

`tokens_positive` 用來手動指定句子中哪些字元區間屬於目標詞。

常見用法：

- `None`: 走預設流程
- `[[[start, end]], ...]`: 手動指定目標 token spans
- `-1`: 把整句視為 referential expression

## 7. StanfordCar As A Concrete Example

如果你現在要直接重現 repo 內這批 StanfordCar 實驗，可使用：

- Pretrain config:
  [configs/grounding_dino/grounding_dino_swin-t_scratch_1x_coco.py](configs/grounding_dino/grounding_dino_swin-t_scratch_1x_coco.py)
- Finetune configs:
  [configs/grounding_dino/grounding_dino_swin-t_finetune_8xb8_20e_stanfordcarBrand_from_epoch7.py](configs/grounding_dino/grounding_dino_swin-t_finetune_8xb8_20e_stanfordcarBrand_from_epoch7.py),
  [configs/grounding_dino/grounding_dino_swin-t_finetune_8xb8_20e_stanfordcarType_from_epoch7.py](configs/grounding_dino/grounding_dino_swin-t_finetune_8xb8_20e_stanfordcarType_from_epoch7.py),
  [configs/grounding_dino/grounding_dino_swin-t_finetune_8xb8_20e_stanfordcarModel_from_epoch7.py](configs/grounding_dino/grounding_dino_swin-t_finetune_8xb8_20e_stanfordcarModel_from_epoch7.py)

StanfordCar label maps：

- Brand:
  `data/StanfordCar/annotations/stanford_car_label_brand.json`
- Type:
  `data/StanfordCar/annotations/stanford_car_label_map_type.json`
- Model:
  `data/StanfordCar/annotations/stanford_car_label_map_Model.json`

如果只是要用這份文件快速上手，建議順序：

1. 先用 `demo/image_demo.py` 跑單張圖
2. 再用 `tools/test.py` 跑整個 validation set
3. 最後再用 `tools/train.py` 或 `tools/dist_train.sh` 做 finetune
