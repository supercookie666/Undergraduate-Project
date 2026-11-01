# YOLOE｜聯邦微調、LoRA 與多來源車輛偵測

> 研究問題：如何把 YOLOE 接進可追蹤的聯邦訓練流程？改變可訓練範圍、client 資料來源或尺寸分布，會帶來什麼影響？

本分支包含共用 FL 框架及三條探索：**KITTI 的 Full／LoRA 比較、多來源 car-only PE 聯邦訓練、City 尺寸偏斜與 FedHLA／DDPT 分支**。

[研究概念](#overview) · [資料](#datasets) · [開始使用](#quickstart) · [操作流程](#workflow) · [腳本](#scripts) · [限制](#notes)

<a id="overview"></a>
## 1. 研究概念與範圍

| 研究線 | 想回答什麼 | 在哪裡看 |
|---|---|---|
| KITTI 微調／LoRA | 更新哪些參數、rank 與聚合設定對 FL 有什麼影響？ | `framework/conf/kitti_*.env`、`framework/experiments/` |
| City／KITTI／Sim10K 多來源 | 每個 client 來自不同域時，能否改善未參與訓練的 BDD car 偵測？ | `framework/docs/multisource_car_pe_baseline.md`、`records/multisource/` |
| City 尺寸偏斜 | 尺寸偏斜 client 搭配 FedHLA／DDPT 是否值得研究？ | `framework/docs/city_size_fedhla_ddpt_plan.md`；屬探索分支，不能僅憑腳本存在宣稱已完成有效驗證 |

### 兩個容易誤解的設定

- `UPDATE_MODE=full` 表示傳輸／聚合完整 checkpoint，**不必然表示所有參數都可訓練**。實際更新範圍還受到 `YOLOE_TEXT_RECIPE` 與 freeze 規則控制。
- `pe` 是線性探測式的 prompt／class projection 微調；`pe_all` 與 LoRA 有各自的訓練設定。

框架中存在多種聚合模組與 text／visual／prompt-free wrapper，並非所有模組都有成功實驗。

<a id="datasets"></a>
## 2. 資料集與歷史多來源配方

| 資料 | 用途 |
|---|---|
| KITTI | 四 client 微調／LoRA 探索；也作為多來源的一個 client |
| Cityscapes | 多來源 client；或另切成尺寸偏斜 clients |
| Sim10K | 多來源 client，以 car 標註為主 |
| BDD100K val | 多來源研究的未見目標域評估 |
| COCO8 | 框架早期小型資料視圖，不是主要成果 benchmark |

多來源既有配方：3 clients＝City／KITTI／Sim10K；每個來源 2,372 張 train、500 張 local val；seed 114160；6 rounds × 30 local epochs；每 client batch 32、640px、AdamW LR 0.001；FedAvg 均等 client 權重；PE linear probing、**不使用 LoRA**。

使用 car-only 是為了避免 Sim10K 沒有標註其他類別，卻把那些物件當成背景。此配方中 BDD 不用於訓練或選模；獨立的 BDD 評估結果也不能當成無偏調參集使用後，仍宣稱完全未參與選擇。

圖片、完整 labels、容器與 `yoloe-v8l-seg-det.pt`／`mobileclip_blt.pt` 均須自行取得。目錄應符合各準備腳本的 VOC／YOLO 格式，不是任意原始資料格式。

<a id="quickstart"></a>
## 3. 快速開始與環境

```bash
git clone --single-branch --branch yoloe-federated-adaptation \
  https://github.com/supercookie666/Undergraduate-Project.git yoloe-adaptation
cd yoloe-adaptation
python scripts/verify_archive.py

export WORK_ROOT=/absolute/path/to/research-data
export CONDA_ROOT="$HOME/miniconda3"
source config/paths.example.sh
```

先驗證封存，再準備 Linux／NVIDIA／PyTorch 與 YOLOE 環境。`vendor/yoloe/` 保留來源快照，其 requirements 使用相對 editable install，請在該目錄安裝：

```bash
# 在已選定相容 PyTorch/CUDA 的 yoloe Conda 環境中執行。
cd "$YOLOE_REPO"
python -m pip install -r requirements.txt
cd "$PROJECT_ROOT"
```

KITTI 舊流程還使用 Singularity 映像；在自己的配置副本中設定 `SIF_PATH`、bind paths、Conda、partition、allocation 與資料路徑，不能假設庫內已附好容器。

`config/paths.example.sh` 只載入路徑，不建立資料或安裝環境。**多來源的 `.env` 會另外把 `DATA_ROOT` 設為產生後的多來源資料目錄**；不要與防遺忘分支的通用資料根目錄混淆。

<a id="workflow"></a>
## 4. 不同研究線操作流程

### A. KITTI Full／LoRA

1. 準備與核對 `framework/federated_data/kitti_4/` 的 YAML／清單；公開副本不包含原影像與完整 labels。
2. 從 `framework/conf/kitti_*.env` 選一份配置，複製為自己的設定，逐項檢查資料、權重、SIF、`SLURM_ACCOUNT`／partition、batch、epochs 與可訓練範圍。
3. 使用對應編排器。以下命令會開始提交訓練，**不是單純顯示設定**：

```bash
# 完成配置修改且確認資源後才執行。
export SLURM_ACCOUNT=YOUR_ALLOCATION
cd "$YOLOE_FRAMEWORK_ROOT"
bash src/orchestrate.sh conf/kitti_fedavg_full_pe_all_val10_4c_6r.env
```

LoRA 配置例如 `kitti_fedavg_lora_head_r4_val10_4c_6r.env`；此範例為 4 clients、6 rounds、local epochs 10、batch 4、head rank 4。其他配置不一定相同。`orchestrate_container.sh` 是另一個容器執行路線，須另核對資源與其介面，不能當成任意替換的同義指令。

4. 結果寫至 `framework/experiments/<EXP_ID>/`，包括當次 `run.env`、client 輸出、聚合紀錄與指標。使用新的 `EXP_ID`，避免覆蓋封存結果。

### B. 多來源 car-only PE

先依 `prepare_multisource_car.slurm` 準備 City VOC、KITTI_5cla、Sim10K VOC／原始壓縮包，以及轉換好的 BDD YOLO 資料。腳本不會代為下載資料。

```bash
export SLURM_ACCOUNT=YOUR_ALLOCATION
bash scripts/submit_job.sh framework/src/prepare_multisource_car.slurm
```

等待資料準備成功並檢查產生的 summary／manifest 後，才提交：

```bash
bash scripts/submit_job.sh framework/src/run_multisource_car_pe.slurm
```

此研究線使用 3 clients；歷史設定以三張 H200 同時跑三個 client。仍須讀 job 的資源要求，不要把 KITTI 四 client 的配置套過來。訓練、聚合、BDD 評估由其專用腳本處理。

### C. City 尺寸偏斜／FedHLA／DDPT

先讀 [設計文件](framework/docs/city_size_fedhla_ddpt_plan.md)，再看 `prepare_city_size_car.py`、`run_city_size_car_fedhla_ddpt.slurm` 與 diagnostics。

這個分支的設計包括 car prompt 初始化，處理早期 client projection shape 與 server template 不一致的問題。

<a id="scripts"></a>
## 5. 架構與腳本責任

```text
framework/
├── conf/                 可重現的實驗參數
├── src/orchestrate*.sh   訓練輪次編排
├── src/yoloe/            訓練／預測 wrapper、LoRA
├── src/aggregation/      server 聚合模組
├── src/prepare_*.py      資料與切分
├── src/eval_*.py         評估／診斷
├── docs/                 各研究協定與設計
└── experiments/          精簡歷史結果
vendor/yoloe/             YOLOE 基礎程式
records/multisource/      多來源 run 的歷史紀錄
analysis/object_size/     共用尺寸分析工具
```

| 腳本 | 功能 |
|---|---|
| `framework/src/client_train_yoloe.sh`／`src/yoloe/fl_client.py` | client 訓練串接 |
| `framework/src/server_aggregate.py` | 讀 client checkpoint 並依指定方法聚合 |
| `framework/src/yoloe/train_text_mode.py` | 文字模式與實際 freeze／recipe 行為 |
| `framework/src/yoloe/lora.py` | LoRA 掛載與 adapter 處理 |
| `framework/src/prepare_multisource_car.py` | 三來源 car-only 切分與一致格式 |
| `framework/src/eval_multisource_car_bdd.py` | BDD car-only 評估 |
| `framework/src/log_aggregation_wandb.py` | 聚合／輪次的 W&B 紀錄 |
| `framework/src/analyze_experiment.py` | 已有結果的分析 |

完整檔案清單見 [FILE_INDEX.csv](FILE_INDEX.csv)。`aggregation/` 中有 FedAvg、FedAvgM、FedAWA、FedNova、FedProx、SCAFFOLD、FedBN、FedHLA 等模組；並非每種模型／更新模式組合都有成功實驗。

<a id="notes"></a>
## 6. 已知問題與結果解讀

- 早期多來源紀錄曾出現「client 有改善，但 global 接近 zero-shot」；應檢查 head shape、載入是否跳過參數及聚合輸入。不能直接推論 FL 或 YOLOE 沒有效。
- `full`、PE、LoRA、rank、凍結位置、聚合方法應分清楚；一次變更多項設定不構成單一變因消融。
- 四 client 的 `4×local epochs` 不是模型等價地多訓練四倍；比較總資料曝光、更新次數與通訊輪次時須明確定義。
- 設定檔可能覆寫環境中的 `WANDB_MODE`。先配置自己的 W&B 登入／project，不要把 token 放進 `.env` 或 Git；想完全離線時也需確認選定 `.env` 的值。
- 不建議為保存曲線而保存每一個 client weight；優先留下指標、當次配置、必要 global checkpoint。
- 本次發布只驗證封存與靜態結構，未重新跑完整訓練；保留舊版／失敗結果是研究追溯，不是有效性認證。

## 7. 來源、授權與其他主題

基礎模型來自 [YOLOE](https://github.com/THU-MIG/yoloe)，上游版本與授權見 [ARCHIVE_PROVENANCE.json](ARCHIVE_PROVENANCE.json) 及 `vendor/yoloe/LICENSE`。本專題貢獻為 FL 串接、配置、探索、資料準備與分析。

[專案總覽](PROJECT_OVERVIEW.md) · [YOLOv9 尺寸研究](https://github.com/supercookie666/Undergraduate-Project/tree/yolov9-size-domain) · [YOLOE 防遺忘／OSP](https://github.com/supercookie666/Undergraduate-Project/tree/yoloe-ovod-forgetting)
