# YOLOE 三種模式整理

這份文件整理官方 `THU-MIG/yoloe` 專案的三種 prompt 模式，以及目前聯邦式學習框架如何對應這三種模式。

官方參考來源：

- README: <https://github.com/THU-MIG/yoloe>
- `train.py`
- `train_seg.py`
- `train_vp.py`
- `train_pe.py`
- `train_pe_all.py`
- `train_pe_free.py`
- `predict_text_prompt.py`
- `predict_visual_prompt.py`
- `predict_prompt_free.py`

## 先講最重要的觀念

官方 repo 根目錄的 `train.py`、`train_vp.py`、`train_pe.py` 這些檔案，比較像是研究用腳本，不是一般可重複呼叫的通用 CLI。

它們通常有以下特性：

- 資料集直接寫死在程式裡
- 使用的 trainer 類別直接寫死
- GPU device 常常直接寫死成多卡
- 不一定支援 `--help`
- 不一定支援 `--data --checkpoint --device` 這種外部參數形式

因此，在聯邦式學習框架裡，不適合直接把官方根目錄的 `train.py` 當成 client training 的入口。  
目前框架採用的方法是：另外包一層可參數化的 wrapper script，去呼叫 YOLOE 的 Python API。

---

## 模式一：Text Prompt

### 這個模式在做什麼

Text prompt 模式是用文字類別名稱當作 prompt，讓模型做 open-vocabulary detection / segmentation。

例如：

- `person`
- `zebra`
- `bus`
- `traffic light`

模型會先把這些文字轉成 text prompt embedding，再拿這些 embedding 去跟影像特徵做對齊。

### 官方推論流程

官方 `predict_text_prompt.py` 的流程大致是：

1. 載入圖片
2. 載入 checkpoint
3. 把模型移到指定 device
4. 用 `model.get_text_pe(names)` 產生文字 prompt embedding
5. 用 `model.set_classes(names, pe)` 設定當前類別
6. 呼叫 `model.predict(...)`
7. 把結果畫框、畫 mask、輸出圖片

### 官方相關訓練腳本

Text prompt 相關訓練不只一支：

- `train.py`
  文字 prompt 的 from-scratch 訓練流程

- `train_seg.py`
  segmentation 版本的 from-scratch 訓練

- `train_pe.py`
  下游 transfer / PE-style 訓練，偏向 parameter-efficient transfer

- `train_pe_all.py`
  下游 full tuning 版本

### 在目前 FL 框架中的對應方式

目前框架把 text prompt 模式包成：

- `src/yoloe/train_text_mode.py`
- `src/yoloe/predict_text_mode.py`

其中如果資料集是一般 detection dataset，framework 會採用：

- detection YAML 初始化模型
- 再載入同 scale 的 YOLOE segmentation 權重
- 使用 `YOLOEPETrainer`

而不是直接用 segmentation trainer。

並提供以下 recipe：

- `pe`
  比較接近 `train_pe.py` 的想法，適合作為 FL 第一版起點

- `pe_all`
  比較接近 `train_pe_all.py`，偏 full tuning

- `from_scratch`
  比較接近官方 `train.py`，但實務上比較不適合你目前的 FL 專題第一版

### 對專題的建議

如果你現在要先把聯邦式學習框架跑起來，最推薦：

```bash
export YOLOE_MODE="text"
export YOLOE_TEXT_RECIPE="pe"
```

理由是：

- 最適合接一般 YOLO 格式資料集
- 最容易對接 client local training
- 不需要先準備 visual prompt 特殊格式
- 不需要先處理 prompt-free vocab 特殊流程

---

## 模式二：Visual Prompt

### 這個模式在做什麼

Visual prompt 模式不是用文字，而是用影像中的區域、框、形狀、參考圖，當作 prompt。

可以理解成：

- 給模型一張參考圖
- 告訴它哪個框是你要找的東西
- 讓它在同一張圖或另一張圖中找相似物件

YOLOE 這部分的核心是 SAVPE（Semantic-Activated Visual Prompt Encoder）。

### 官方推論流程

官方 `predict_visual_prompt.py` 的邏輯大致是：

1. 載入 YOLOE checkpoint
2. 準備 visual prompt 資訊
   例如 `bboxes` 和 `cls`
3. 用 `YOLOEVPSegPredictor` 先在 source image 上取得 VPE
4. 把這個 VPE 設進模型
5. 再對 target image 推論

也就是說，這個模式比 text prompt 多了一個「先產生 visual prompt embedding」的步驟。

### 官方相關訓練腳本

- `train_vp.py`

這支腳本的目標主要是訓練 visual prompt branch，也就是 SAVPE 相關部分。

### 在目前 FL 框架中的對應方式

目前框架把 visual prompt 模式包成：

- `src/yoloe/train_visual_mode.py`
- `src/yoloe/predict_visual_mode.py`

### 對專題的建議

這個模式我建議先保留，不要拿來當聯邦式學習第一版的主軸。原因是：

- visual prompt 需要額外的 prompt 標註形式
- 不像一般 detection dataset 那麼直接
- client 資料如何表示 prompt 需要再定義

所以目前比較適合把它當作：

- 架構保留
- 後續擴充功能
- 專題中期或後期再驗證

---

## 模式三：Prompt-Free

### 這個模式在做什麼

Prompt-free 模式不需要每次輸入 text prompt 或 visual prompt。  
它會先建立一個 vocab，然後直接在推論時使用這個 vocab 做 open-ended detection。

YOLOE 這部分對應的是：

- built-in vocabulary
- specialized prompt embedding
- prompt-free head / fused head

### 官方推論流程

官方 `predict_prompt_free.py` 流程大致是：

1. 建立一個 unfused base model
2. 從 vocab file 載入很多類別名稱
3. 用 `get_vocab(names)` 產生 vocab embedding
4. 載入 prompt-free checkpoint
5. 用 `set_vocab(vocab, names=names)` 把 vocab 設進去
6. 把 detection head 設成 fused
7. 執行推論

### 官方相關訓練腳本

- `train_pe_free.py`

這支腳本會先建立 prompt-free 用的 specialized embedding，再做訓練。

### 在目前 FL 框架中的對應方式

目前框架把 prompt-free 模式包成：

- `src/yoloe/train_prompt_free_mode.py`
- `src/yoloe/predict_prompt_free_mode.py`

### 對專題的建議

Prompt-free 模式很有研究價值，但比 text prompt 更不適合直接當 FL 第一版起點，因為：

- 要先準備 vocab
- 要處理 prompt-free checkpoint
- 推論和訓練流程都比 text prompt 更特殊

目前比較建議把它當成：

- 第二階段或第三階段擴充
- 專題中後期研究方向

---

## 三種模式與聯邦式學習框架的對應

目前框架支援以下設定：

```bash
export YOLOE_MODE="text"           # text | visual | prompt_free
export YOLOE_TEXT_RECIPE="pe"      # pe | pe_all | from_scratch
```

client 端訓練時，會依照 `YOLOE_MODE` 自動選擇對應 wrapper：

- `text` → `train_text_mode.py`
- `visual` → `train_visual_mode.py`
- `prompt_free` → `train_prompt_free_mode.py`

---

## 目前最推薦的專題開發順序

### 第一階段

先用：

```bash
YOLOE_MODE=text
YOLOE_TEXT_RECIPE=pe
UPDATE_MODE=full  # 或 lora
```

目標：

- 單機單 client 可跑
- Slurm 1 client / 1 round 可跑
- 之後擴到 4 client / 多 rounds

### 第二階段

再考慮：

- `YOLOE_TEXT_RECIPE=pe_all`
- `SERVER_ALG=fedavgm`
- `SERVER_ALG=fedprox`
- `SERVER_ALG=fedawa`

### 第三階段

最後再擴充：

- `YOLOE_MODE=visual`
- `YOLOE_MODE=prompt_free`
- `UPDATE_MODE=lora`
  - client 只輸出 `weights/lora_adapter.pt`
  - server 聚合 adapter 後 merge 回 `aggregated_weights/global_round_<k>.pt`
  - 目前預設會套到所有 eligible `Conv2d` / `Linear`，可用 `LORA_TARGET_MODULES` 限制目標模組

---

## 簡短總結

如果從專題實作角度來看：

- **最適合拿來做 FL 第一版的是 text prompt**
- **最實用的起點是 `text + pe`**
- **visual prompt 與 prompt-free 比較適合後續擴充**

因此，你目前的主線可以很明確地定成：

> 先以 YOLOE 的 text prompt 模式作為 FL 第一版模型，採用可參數化 wrapper 包裝訓練流程；LoRA-only client update 已可透過 `UPDATE_MODE=lora` 開啟，後續再擴充更完整的 visual prompt、prompt-free 實驗。
