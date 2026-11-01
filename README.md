# YOLOE｜細粒度適應與開放詞彙防遺忘：Central OSP 與 Fed-OSP

> 我們希望模型不只學會 Cars，也盡量保留原有的通用偵測能力；最終推論仍使用一份一般 YOLOE 模型。

這是本專題的主要防遺忘分支。包含早期 **OV-COCO Base／Novel 與 Non-IID 探索**，以及後來 **Stanford Cars Model-189 的中央／聯邦微調、OSP 與相關對照**。兩者共用研究問題，但不是同一套資料切分或評估協定。

[目的與方法](#overview) · [資料集](#datasets) · [結果](#results) · [開始使用](#quickstart) · [流程](#workflow) · [腳本](#scripts) · [限制](#notes)

<a id="overview"></a>
## 1. 為什麼需要防遺忘？

預訓練 OVOD 模型可以依文字 vocabulary 偵測物件，但不一定擅長細分相近車型。直接只用 Cars 微調，可能把辨識 Cars 的能力學起來，卻使其他 vocabulary 的偵測表現大幅退化。

本研究同時看兩件事：

1. **適應**：Cars Model-189 是否學得好？
2. **保留**：換成 COCO／miniLVIS vocabulary 評估時，表現還剩多少？

COCO／miniLVIS 在這裡是原有能力退化的測量窗口，不代表其所有類別都嚴格未參與預訓練，也不能由兩個 benchmark 保證對任意文字皆不遺忘。

### OSP：保留不需要大幅改變的語意方向

以 Cars 類別文字特徵建立基底 $Q$，對同一批增強後 Cars 圖片，比較固定 pretrained teacher 與 student 的正規化語意特徵：

$$P_\perp=I-QQ^\top,\qquad \Delta Z=\hat Z_s-\hat Z_t$$

$$\mathcal L=\mathcal L_{det}+\lambda\,\mathrm{SmoothL1}(\Delta ZP_\perp,0).$$

直覺是：允許模型朝 Cars 相關方向適應，同時限制正交方向的漂移。**正交子空間不是「所有非 Cars 知識」的精確集合，也不是零遺忘保證。** OSP 是特徵約束，不是把 optimizer gradient 做正交投影。

YOLOE 實作用 P3／P4／P5 的偵測 head 語意特徵；另有文字對齊、回歸／校準與 BN 等保護設定，依版本查看 `fed_osp_modules.py`。Fed-OSP 在 client 本地加入約束，server 仍做樣本數加權 FedAvg，**不是新的聚合演算法**。

訓練時有 teacher／student，推論只保留 student，不需要 teacher、$Q$ 或 vocabulary router。OSP 的訓練約束不讀 COCO／miniLVIS 圖片或類別表；但本研究曾觀察這些 benchmark 做開發分析，不能宣稱它們完全未參與研究決策(待分析)。

<a id="datasets"></a>
## 2. 資料與任務

| 資料 | 作用 | 本分支的協定 |
|---|---|---|
| 實驗室 Vehicle／Cars Model-189 | 目標域適應 | 189 個 Model 類別；不是把 Type／Brand 混成同一個標籤；train 6,515、val 1,629 |
| COCO val2017 | 通用能力評估 | 80 類、5,000 張 |
| miniLVIS minival | 較大 vocabulary 能力評估 | 1,203 類、4,809 張；使用相應 LVIS evaluator |
| OV-COCO | 早期 Base／Novel 探索 | 48 Base／17 Novel；另有 IID、Dirichlet、owner-extreme 與 P0／P1 |

Model-189 使用實驗室版本資料與固定清單，不可直接用原始 Stanford Cars 的 196 類／官方 test 成績冒充相同設定。本 README 的 Cars 結果是上述 validation split 的研究比較，不是重新建立的獨立 blind test。

資料與權重不隨庫提供。`data_manifests/model189/` 保留重現所需的部分 metadata；原始 `Vehicle_dataset.tar` 的取得與散布權利需自行確認。

<a id="results"></a>
## 3. 代表性歷史結果

下表全部是 **AP50 百分制**，三個分數來自各列同一 checkpoint；不是這次整理 GitHub 時重新跑出的結果。

| 設定／checkpoint | Cars | COCO | miniLVIS |
|---|---:|---:|---:|
| YOLOE pretrained | 0.55 | 57.77 | 27.53 |
| Central Full-FT，Cars-best E90 | 90.26 | 0.11 | 0.10 |
| Central OSP v2，100e 輸出 checkpoint | 84.00 | 41.03 | 20.08 |
| FL Full-FT，固定 R5 | 75.67 | 0.16 | 0.08 |
| Fed-OSP，固定 R5 | 78.87 | 19.18 | 6.69 |

來源：[Central Full-FT](framework/stanford_car/results/central_upper_bound_100ep/central_upper_bound_summary.json)、[Central OSP v2](framework/stanford_car/results/central_osp_v2_100ep/central_osp_v2_summary.json)、[FL Full-FT 逐輪紀錄](framework/stanford_car/results/fl_baseline100/iid_r005_e20/fl_metrics.jsonl)、[Fed-OSP 逐輪紀錄](framework/stanford_car/results/fl_osp/iid_r005_e20/fl_metrics.jsonl)。

FL 共同設定為四個 IID clients、全參與、5 rounds × 20 local epochs。每 client 遍歷自己的資料 100 次，不是整個資料集訓練了 400 epochs。主比較採完整預算 R5；R2／R4 或插值分析可另讀，但不能把不同選模規則的最佳分數隨意拼接。

結果支持 OSP 配方改善能力保留，**不支持完全消除遺忘**。中央對照的 physical batch、保護／凍結與 balancing 設定存在差異，因此不是「只多一個 loss、其他全相同」的純消融。

<a id="quickstart"></a>
## 4. 先驗證封存，再準備訓練環境

```bash
git clone --single-branch --branch yoloe-ovod-forgetting \
  https://github.com/supercookie666/Undergraduate-Project.git yoloe-forgetting
cd yoloe-forgetting
python scripts/verify_archive.py

export WORK_ROOT=/absolute/path/to/research-data
export CONDA_ROOT="$HOME/miniconda3"
source config/paths.example.sh
```

`verify_archive.py` 不需要模型依賴或 GPU。正式訓練需另備 Linux、NVIDIA GPU、Slurm、YOLOE、MobileCLIP、pycocotools、LVIS 與 W&B。Fed-OSP 歷史紀錄可見 Python 3.10／PyTorch 2.5.1+cu121；不是所有舊 job 都使用同一環境。

在已準備相容 PyTorch／CUDA 的 `yoloe` Conda 環境中：

```bash
cd "$YOLOE_REPO"
python -m pip install -r requirements.txt
cd "$PROJECT_ROOT"
```

requirements 會安裝庫內 YOLOE、lvis-api、ml-mobileclip、CLIP 的 editable package；這不是完整 CUDA 鎖版環境。初始化還需要 `yoloe-v8l-seg-det.pt` 與 `mobileclip_blt.pt`，放在 `vendor/yoloe/` 或依入口參數指定。不要誤用已固定類別／融合 head 的權重替代。

資料根目錄預期有 `coco/`、`minilvis/`、`stanford_car_model189/`。miniLVIS 的 annotation 檔名、image_name 與影像位置要對齊；不能只放 LVIS JSON 就認為已備妥。

<a id="workflow"></a>
## 5. Cars／OSP 的建議閱讀與執行順序

### A. 準備 Model-189

將原始實驗室 archive 放在 `$WORK_ROOT/Vehicle_dataset.tar`；檢查準備腳本後提交：

```bash
export SLURM_ACCOUNT=YOUR_ALLOCATION
bash scripts/submit_job.sh framework/stanford_car/jobs/00_prepare_model189.slurm
```

完成後核對 `READY.json`、train／val 清單、類別表、client manifest 與 isolated YAML。

### B. 建立／核對基線

`run_e0_e1_model189.slurm` 是早期「zero-shot＋20e 中央」入口，也產生後續 FL 使用的 `central_summary.json`。如果只是讀本庫結果，不用再跑；如果重現新環境，不能把歷史摘要當成自己初始化權重的實測基準。

```bash
# 此步會真正訓練；先確認資料與資源，不是只做環境測試。
bash scripts/submit_job.sh framework/stanford_car/jobs/run_e0_e1_model189.slurm
```

### C. 選擇要重現的實驗，分別提交

| 入口：`framework/stanford_car/jobs/` | 作用 | 腳本原始資源 |
|---|---|---|
| `run_central_upper_bound_model189_100ep.slurm` | 100e 中央學習上限 | 4 GPUs，batch 64 |
| `run_central_osp_v2_100ep.slurm` | 修正 balancing 的中央 OSP | 1 GPU，physical batch 16、nbs 64 |
| `run_fl_baseline100_r5_e20.slurm` | 5×20 FL Full-FT | 4 GPUs，1 GPU/client |
| `run_fl_osp_r5_e20.slurm` | 對應 Fed-OSP | 4 GPUs，1 GPU/client |

```bash
# 例如只重現 Fed-OSP；先完成其依賴，不要一次執行整張表。
bash scripts/submit_job.sh framework/stanford_car/jobs/run_fl_osp_r5_e20.slurm
```

這些是封存的實際歷史配方，不會因為檔名含 central 就自動改為單卡。資源／partition 不符時，要同步核對 device、DDP 或 client 啟動方式，不能只改 `#SBATCH`。

### D. 只補評估，不重跑訓練

已有合法取得的 checkpoint 時，可使用獨立 evaluator。例如 COCO：

```bash
python framework/stanford_car/scripts/evaluate_open_vocab.py \
  --repo-root "$YOLOE_REPO" --checkpoint /absolute/path/to/model.pt \
  --ann "$DATA_ROOT/coco/annotations/instances_val2017.json" \
  --images-dir "$DATA_ROOT/coco/val2017" \
  --dataset-name coco_val --evaluator coco \
  --output /absolute/path/to/new_eval.json --device 0
```

miniLVIS 必須選 `--evaluator lvis` 與對應標註；三資料集須使用同一 checkpoint 與一致推論條件。AP50 是 IoU=0.5，AP 通常是 IoU=.50:.95 平均；報告百分制前須將 JSON 的 0–1 乘 100。

### E. 早期 OV-COCO 是另一條流程

從 [OVOD 說明](framework/OVOD/README.md) 與 `framework/OVOD/jobs/00_prepare_ovcoco.slurm` 開始，先準備 COCO、48／17 split、embedding 與 partition，再選中央、IID 或指定 Non-IID job。`owner-extreme`、P0、P1 不是 Cars OSP 已驗證的 Non-IID 設定。

該資料準備入口驗證離線 pycocotools wheel 的 hash；庫內提供的是原 CPython 3.10 Linux wheel，不適用 Windows／任意 Python ABI。

<a id="scripts"></a>
## 6. 方法與腳本地圖

主要程式在 `framework/stanford_car/scripts/`：

| 類別 | 代表腳本／模組 | 定位 |
|---|---|---|
| OSP | `fed_osp_modules.py`、`train_fed_osp.py`、`run_fl_osp_iid.py`、`strict_fedavg_osp.py` | client 語意保留與 FL |
| 中央 OSP | `run_central_osp_100ep.py` | 中央 loss balancing／訓練與評估；由 v1/v2 job 區分配方 |
| 共用評估 | `evaluate_open_vocab.py`、`prompt_guard.py` | 動態 vocabulary、unfused head 檢查與一致 evaluator |
| 凍結／LR 對照 | `run_central_forgetting_ablation.py` | LR、Freeze Backbone、Head Only |
| Prompt-Gated／ZiRa residual | `retention_modules.py`、`run_central_retention_method.py` | 歷史 residual／gate／蒸餾探索，不等於 OSP 的一般單模型推論 |
| ZeroGuard | `fed_zeroguard_modules.py`、`train_fed_zeroguard.py` | 有不同的資料／vocabulary 使用條件，不能直接當成 OSP 相同限制的對照 |
| PAR／BAME | `fedpar_core.py`、`fl_bame_single_model.py` | 歷史路由／模型合成等探索；不能把 oracle 表現當作單模型防遺忘 |
| RTEP | `fed_rtep*_modules.py`、`train_fed_rtep*.py`、各修正版 job | 探索與小規模驗證；版本存在不等於達標 |
| 插值 | `sweep_osp_anchor.py`、`sweep_pretrain_anchor.py` | 與 pretrained 的 post-hoc 權重插值分析，不是新訓練演算法的證明 |

`framework/OVOD/` 保存另一組 Base／Novel 訓練與 P0／P1；`records/ovod_home/`、`records/ovod_work/` 是分散存放的舊結果。部分結果目錄內有 `code/` 快照，讀歷史分數時優先對照當次快照，不要只看最新同名檔案。

<a id="notes"></a>
## 7. 操作風險與解讀限制

- job 可能帶 `--resume`；若覆用結果目錄，可能接續舊實驗。先核對 checkpoint、manifest、seed 與輸出路徑，再決定是否續跑。
- 原腳本包含權重／暫存清理。保留曲線靠 CSV／JSONL／W&B，不需要永久保留每個 client weight；但新環境第一次操作前要先讀清理邏輯，保護要補評估的 checkpoint。
- 不同版本的 harmonic mean 可能使用不同正規化分母；主表先看三個 AP50，再明確定義調和平均，不能混用。
- OSP 的正交限制只在所見 Cars 圖片與特定特徵位置施加，並不保證所有圖像、prompt 或新架構都保留能力。
- 已跑的 FL 主結果是四 client IID。不要寫成已完成所有 Non-IID、不同 client 數或任意 OVOD 模型的驗證。
- 訓練需要 teacher，不代表部署需要雙模型；但不能反過來宣稱訓練成本與 Full-FT 相同。
- W&B 登入由使用者自行管理。部分歷史 job 直接設定 online，若要離線須檢查 job 內設定；不要把 API key 放進 Git。
- 發布版只有靜態與封存驗證，沒有重新確認所有 GPU job、分數或相依環境。

## 8. 來源與進一步閱讀

[完整檔案索引](FILE_INDEX.csv) · [來源／授權](ARCHIVE_PROVENANCE.json) · [YOLOE 上游](https://github.com/THU-MIG/yoloe) · [專案總覽](PROJECT_OVERVIEW.md) · [GroundingCLIP 移植](https://github.com/supercookie666/Undergraduate-Project/tree/groundingclip-central)

本專題保留上游授權與 attribution，不將既有子空間保留、蒸餾或權重插值的一般概念宣稱為首次發明；方法貢獻須依具體實作與實驗範圍描述。
