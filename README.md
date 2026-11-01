# YOLOv9｜尺寸偏斜與 Cityscapes → BDD 跨域聯邦偵測

> 研究問題：當不同 client 的小、中、大物件比例不同，聯邦模型對未參與訓練的目標域訓練影響

本分支把 **物件尺寸統計工具**與 **YOLOv9 的中央／聯邦跨域實驗**放在一起。來源域是 Cityscapes，主要目標域是 BDD100K；另保留 KITTI 的尺寸／difficulty 分析。

[專案概念](#overview) · [資料集](#datasets) · [快速開始](#quickstart) · [執行流程](#workflow) · [腳本索引](#scripts) · [注意事項](#notes)

<a id="overview"></a>
## 1. 資料切分方式

把同一來源資料分給三個 client，以不同切分方式比較：

|  方法| 意義 |
|---|---|
| `random` | 隨機分配 |
| `size` | client 分別偏向小、中、大物件，製造尺寸分布差異 |
| `balanced` | 把不同尺寸桶分散給各 client，降低尺寸偏斜 |

基本流程是「準備來源資料與切分 → 各 client 訓練 → FedAvg → 重複輪次 → BDD 評估」。中央 City／BDD 基線用於理解來源域與目標域的差異。

**尺寸規則：**

- C2B 切分：bbox 像素面積 `<32²` 為 small、`32² ≤ area <96²` 為 medium、`≥96²` 為 large；影像的 small 比例達 0.30 時歸 small，否則比較 medium／large。
- 一般統計工具：可用絕對或相對面積；預設 relative 門檻 0.01／0.05，dominant 門檻另有配置。它是分析工具，不等於 C2B 切分協定。

<a id="datasets"></a>
## 2. 資料集與外部檔案

| 資料 | 角色 | 需要準備 |
|---|---|---|
| Cityscapes | C2B 來源訓練／client 切分 | 本研究使用的 VOC 格式標註、影像及 trainval 清單 |
| BDD100K | 跨域目標評估；另有獨立中央基線 | 對應 VOC 或轉換後 YOLO 標註與 val 清單 |
| KITTI | 尺寸與 difficulty 分析 | 對應 VOC／難度分析所需標註，依工具參數選用 |
| YOLOv9-C 權重 | 初始化 | 自行取得 `yolov9-c.pt`，預設放於 `yolov9/` |

`data_manifests/c2b/` 保留部分切分與摘要；`yolov9/data/` 是訓練 YAML，**不是資料集本身**。不同資料集須先對齊類別與格式，不能只把原始壓縮檔換名字就直接用。

<a id="quickstart"></a>
## 3. 快速開始：先驗證封存，不開始訓練

```bash
git clone --single-branch --branch yolov9-size-domain \
  https://github.com/supercookie666/Undergraduate-Project.git yolov9-size-domain
cd yolov9-size-domain
python scripts/verify_archive.py

# 改成自己的資料／Conda 位置，再載入公開路徑設定。
export WORK_ROOT=/absolute/path/to/research-data
export CONDA_ROOT="$HOME/miniconda3"
source config/paths.example.sh
```

環境分為兩種路線：

- **Conda**：準備相容的 PyTorch／CUDA，再在 `yolov9/` 檢查與安裝 `requirements.txt`；訓練 shell 支援 `USE_SIF=0`。
- **Singularity／Apptainer**：歷史 Slurm 預設 `USE_SIF=1`，需提供自己的映像、bind 路徑與 `SIF_PYDEPS`。沒有提供可直接下載的本研究容器，不能假設任意 YOLOv9 映像均相容。

舊流程曾用容器外掛 NumPy 解決相容性；如果更換容器，應重新確認 NumPy／OpenCV／PyTorch，不要把外掛目錄視為每台機器都已有。

<a id="workflow"></a>
## 4. 操作流程

### A. 只做尺寸統計：不需要啟動 FL

在已安裝 pandas、matplotlib 等分析依賴的環境執行：

```bash
python analysis/object_size/analyze_size_skew_voc.py \
  --dataset-name cityscapes \
  --dataset-root "$WORK_ROOT/Cityscapes_dataset/Cityscapes_dataset/VOC2007" \
  --split trainval --size-mode relative \
  --output-dir "$WORK_ROOT/analysis_outputs/cityscapes"
```

輸出包括 image／object／class summary CSV、資料集摘要與圖表。難度分析另見 `analyze_kitti_difficulty.py`；先閱讀該工具的參數，不能將尺寸與官方 difficulty 視為相同。

### B. 準備 C2B 資料切分

在 YOLOv9 環境、資料位置與格式都確認後：

```bash
python yolov9/scripts/prepare_c2b_partitions.py \
  --city-root "$WORK_ROOT/Cityscapes_dataset/Cityscapes_dataset/VOC2007" \
  --city-images "$WORK_ROOT/Cityscapes_dataset/Cityscapes_dataset/images" \
  --bdd-root "$WORK_ROOT/bdd100k/bdd100k" \
  --out-root "$WORK_ROOT/c2b_yolov9_feddata" \
  --repo-root "$YOLOV9_REPO" --seed 2026
```


### C. 檢查資源後才提交訓練

> **費用提醒：原始 `run_c2b_fedavg.slurm` 要求 3 nodes × 8 GPUs＝24 GPUs，三個 client 各用 8 GPUs。不是 3 GPUs，也不是 4-client 設定。**

先確認自己的資源與 partition；若減少資源，也要同步調整腳本內的 `srun`、`DEVICE`、`NPROC_PER_NODE`，不能只改最上方 `#SBATCH`。

確認環境／容器與資源後，從分支根目錄提交：

```bash
export SLURM_ACCOUNT=YOUR_ALLOCATION
export EXPERIMENTS=random
# 容器路線需先設定 SIF、BIND_PATHS；Conda 路線改用 USE_SIF=0。
bash scripts/submit_job.sh yolov9/scripts/run_c2b_fedavg.slurm
```

`scripts/submit_job.sh` 會使用自己的 allocation 並建立 log 位置，**不會縮小 job 內要求的 GPU 數**。

### D. 評估與讀結果

主 job 會訓練、聚合並評估最終權重。若已有權重，只補 BDD 評估，可在確認路徑後執行：

```bash
export RUN_ROOT=fed_c2b_runs/YOUR_RUN_TAG
bash yolov9/scripts/run_c2b_eval.sh random /absolute/path/to/global_round_6.pt
```

`RUN_ROOT` 在進入 `yolov9/` 後解析；需要對應訓練時的 run tag。逐輪與 client 聚合前評估有獨立腳本，不為了補一份表格重跑訓練。

<a id="scripts"></a>
## 5. 主要檔案與結果存放路徑

| 位置／腳本 | 功能 |
|---|---|
| `analysis/object_size/` | 尺寸與難度統計；`records/object_size/` 是歷史輸出 |
| `yolov9/scripts/prepare_c2b_partitions.py` | 建立 client 切分、manifest 與訓練 YAML |
| `yolov9/scripts/run_c2b_fedavg.slurm` | 多輪 client 訓練與聚合總入口 |
| `run_c2b_client.sh`／`run_c2b_aggregate.sh`／`run_c2b_eval.sh` | 上述 `scripts/` 內的單階段執行入口 |
| `yolov9/fed_aggregate.py` | C2B 流程實際依賴的聚合 helper，不是額外收錄早期獨立 FL 專案 |
| `yolov9/scripts/run_city_yolov9_*`／`run_bdd_yolov9_*` | 各自的中央基線，並非同一個 FL job |
| `yolov9/scripts/eval_all_global_rounds_bdd.slurm` | 已有 global checkpoints 的逐輪補評估 |
| `yolov9/fed_c2b_runs/`、`yolov9/c2b_final_report_*/` | 已保留的精簡結果與歷史報告；以 `FILE_INDEX.csv` 搜尋 |

所有路徑、檔案角色與雜湊見 [FILE_INDEX.csv](FILE_INDEX.csv)／[RESEARCH_MANIFEST.json](RESEARCH_MANIFEST.json)。

<a id="notes"></a>
## 6. 注意事項與研究邊界

- 舊版錯誤等量 random 切分保留了 `OLD_WRONG` 標示；它是失敗來源，非推薦資料入口。
- `.bak_*` 與 resume 腳本可能綁定當時的資料／權重，先讀內容，不能照名稱全部執行。
- 發布版未重新安裝完整環境或重跑 GPU 訓練；靜態驗證通過不代表任何資源配置均可執行。
- 第三方 YOLOv9 原始碼與授權保留在 `yolov9/`；本研究貢獻是實驗、切分、FL 串接與分析。

## 7. 來源與相關分支

[YOLOv9 上游](https://github.com/WongKinYiu/yolov9) · [專案總覽](PROJECT_OVERVIEW.md) · [YOLOE 聯邦微調分支](https://github.com/supercookie666/Undergraduate-Project/tree/yoloe-federated-adaptation)

上游版本、公開副本修改範圍與授權說明見 [ARCHIVE_PROVENANCE.json](ARCHIVE_PROVENANCE.json)。不隨程式重新散布第三方資料與權重。
