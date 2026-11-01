# GroundingCLIP｜中央細粒度微調與 OSP 防遺忘移植

> 研究問題：把在 YOLOE 上有效的語意保留思路移到 GD-family，能否同時學會細粒度 Cars，並減少通用能力退化

本分支以 **GroundingCLIP／SL-Ground NoTextSA** 進行中央研究：Objects365 初始化 → Cars Model-189 微調 → COCO／miniLVIS 能力評估，包含 Full-FT 基線與 OSP 移植。它是 MMDetection／GroundingDINO-family 的研究分支。

[研究與結果](#overview) · [資料與環境](#requirements) · [快速開始](#quickstart) · [流程](#workflow) · [腳本](#scripts) · [限制](#notes)

<a id="overview"></a>
## 1. 研究概念與目前結論

基礎模型使用 Swin-T 視覺 backbone 與 CLIP ViT-L/14 文字模型，採 sentence-level 類別表示與 NoTextSA 設計。它與標準 BERT token-level GroundingDINO 不同，為「官方 GroundingDINO」自訂修改版本。

OSP 移植版同樣使用目標類別文字子空間與固定 teacher，限制 student 在正交語意方向的特徵漂移；核心是訓練時的語意保留約束，不是新增類別分類器或新聚合方法。但 GD 的特徵位置、文字投影、解碼器與 loss 尺度不同，和YOLOE的效果有很大差異。

### 歷史結果

數字為百分制。Cars 的 AP 與 AP50 同時列出，避免把 **93 AP50** 當成 **93 AP50–95**。

| 設定／checkpoint | Cars AP | Cars AP50 | COCO AP50 | miniLVIS AP50 |
|---|---:|---:|---:|---:|
| Objects365 epoch20 zero-shot | 1.9 | 2.0 | 64.7 | 31.5 |
| 中央 Full-FT，epoch20 | 89.6 | 93.0 | 1.2 | 0.7 |
| 中央 OSP GC-v2，Cars-selected epoch19 | 70.3 | 73.8 | 10.8 | 4.3 |

來源：[Full-FT E20 指標](records/groundingCLIP_runs/central_fullft_o365e20_model189_20e_492635/epoch20_coco_minilvis_metrics.json)、[OSP GC-v2 摘要與 Cars 曲線](records/groundingCLIP_runs/central_osp_gcv2_o365e20_model189_20e_494996/central_osp_summary.json)。

**解讀：Full-FT 可以學會 Cars，但通用能力嚴重退化；這版 OSP 有改善保留，仍遠未保住原始能力，也犧牲了 Cars 表現。** 不能把它寫成已證明跨架構與 YOLOE 同等有效的成果。

計畫訓練長度是 20 epochs；目前完整報告採 Cars 選出的 E19 checkpoint 做 retention 評估

<a id="requirements"></a>
## 2. 資料、初始化與環境

### 資料

| 資料 | 作用 |
|---|---|
| 實驗室 Cars Model-189 | 細粒度 Model 標籤；train 6,515、val 1,629，與 YOLOE 研究對齊 |
| COCO val2017 | 通用偵測能力評估，5,000 張 |
| miniLVIS minival | 大 vocabulary 評估，4,809 張、1,203 類 |
| Objects365 pretrained checkpoint | 模型初始化；不是本分支重新預訓練 Objects365 |

需要 COCO-format annotation、正確 image root／類別映射與相同的 Model-189 清單。`data_manifests/model189/` 只提供部分 metadata，不是完整資料集。若只有原始 Vehicle archive，需先完成相同轉換；可參考 [YOLOE 分支的準備工具](https://github.com/supercookie666/Undergraduate-Project/tree/yoloe-ovod-forgetting/framework/stanford_car/scripts)。

### 初始化

歷史權重名稱為 `groundingCLIP_NoTextSA_o365v1_epoch_20.pth`，預期放在 `$SLGROUND_RUNTIME/checkpoints/`。**epoch20 是初始化 checkpoint 的預訓練位置；本研究另外微調 20 epochs，兩者不是同一個計數。** 權重須自行取得。

### 原環境重點

| 元件 | 封存設定 |
|---|---|
| Python | 3.10 |
| PyTorch／torchvision | 2.4.1／0.19.1，cu124 wheel |
| MMCV | 2.1.0，需編譯 CUDA ops |
| MMEngine | 0.10.5 |
| NumPy | 1.24.4 |
| Transformers | 4.40.0 |
| 叢集 module | 歷史 setup 為 CUDA 12.6、GCC 12.2，不能假設其他主機有同名 module |

安裝細節以 [setup job](groundingCLIP/jobs/00_setup_slground_env.slurm) 為準。它會下載套件、編譯 MMCV 並配置 NLTK。更改 PyTorch／CUDA／MMCV 時須重新確認 ABI、DeformableAttention、NumPy 與 library paths。

<a id="quickstart"></a>
## 3. 快速開始：先確認封存與路徑

```bash
git clone --single-branch --branch groundingclip-central \
  https://github.com/supercookie666/Undergraduate-Project.git groundingclip-central
cd groundingclip-central
python scripts/verify_archive.py

export WORK_ROOT=/absolute/path/to/research-data
export CONDA_ROOT="$HOME/miniconda3"
source config/paths.example.sh
```

公開版的 source 與 runtime 分開：

```text
groundingCLIP/                      程式、configs、tools、jobs
records/groundingCLIP_runs/         歷史曲線、當次配置與指標
data_manifests/model189/            部分資料 metadata
$SLGROUND_RUNTIME/env/             自行建立的 Conda prefix
$SLGROUND_RUNTIME/checkpoints/     自行取得的預訓練權重
$DATA_ROOT/                        自行準備的 Cars／COCO／miniLVIS
```

`records/` 中沒有模型權重。建議新實驗的 work-dir 另設在 `$WORK_ROOT/reproduction/`，保護歷史紀錄。

<a id="workflow"></a>
## 4. 操作流程

### A. 建立環境並確認 CUDA ops

先讀 setup 的 module、網路與 GPU 要求，適配自己的叢集後才提交：

```bash
export SLURM_ACCOUNT=YOUR_ALLOCATION
bash scripts/submit_job.sh groundingCLIP/jobs/00_setup_slground_env.slurm
```

它原本會要求一張 GPU 來編譯／確認環境。已有相同環境不需重建；setup 成功也不代表資料與權重都存在。驗證 `torch.cuda`、`mmcv.ops`、`mmdet`、NLTK，並檢查 job 的 LD_LIBRARY_PATH 設定。

### B. 檢查資料、初始化權重與 zero-shot

三個配置位於 `groundingCLIP/configs/nano4/o365e20_zeroshot_*.py`。放妥權重後可使用：

```bash
bash scripts/submit_job.sh groundingCLIP/jobs/11_eval_o365e20_zeroshot_all.slurm
```


### C. 中央 Full-FT 與 OSP：先修正歷史路徑

專用 job 為 `13_run_central_fullft_model189_20e.slurm` 與 `16_run_central_osp_model189_20e.slurm`，皆為一張 GPU。

**不能在 fresh clone 直接照貼提交這兩個 job。** 它們保留歷史 `ZERO_SUMMARY`（例如特定 zero-shot job 的 `metrics_summary_final.txt`），也可能包含歷史輸出／回收假設。先複製 job 為自己的版本，把 `ZERO_SUMMARY` 指向這次 B 步的實際輸出，並核對 CONFIG、PRETRAIN、OUT、儲存空間、W&B 及每個 preflight 條件。

若只需要明確的訓練入口，在已完成環境／資料與動態函式庫設定的計算節點，可直接使用 MMEngine CLI；以下命令會真正訓練：

```bash
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$SLGROUND_RUNTIME/env"
cd "$GROUNDINGCLIP_REPO"

python tools/train.py configs/nano4/central_fullft_o365e20_model189_20e.py \
  --work-dir "$WORK_ROOT/reproduction/gd_fullft"
```

OSP 改用 `configs/nano4/central_osp_o365e20_model189_20e.py` 與新的 work-dir；不要把兩條命令連跑當作一個方法。直接 CLI 不會自動完成 Slurm job 內的 preflight、檔案保護與最後兩資料集評估。若要保留原完整流程，應使用核對過的專用 job 副本。

### D. 已有 checkpoint 時，只評估需要的版本

在相同環境的計算節點，例如針對一個指定 checkpoint 評估 COCO：

```bash
python tools/test.py configs/nano4/o365e20_zeroshot_coco.py \
  /absolute/path/to/selected_epoch.pth \
  --work-dir "$WORK_ROOT/reproduction/gd_coco_eval"
```

miniLVIS 使用 `o365e20_zeroshot_minilvis.py`，並建立不同 work-dir。採最後 epoch 或 Cars-best 時，須事先寫明選模規則，兩個 retention 分數必須來自相同 checkpoint。

`14_*`、`15_*`、`17_*` 是特定舊 run 的 recovery／補評估腳本，不是全新訓練入口；內含舊 job ID 或路徑，須自己修改。

<a id="scripts"></a>
## 5. 主要腳本與配置

| 路徑 | 功能 |
|---|---|
| `groundingCLIP/configs/nano4/` | 此研究的 zero-shot、Full-FT、OSP 配置；包含必要上游 `_base_` 繼承鏈 |
| `groundingCLIP/mmdet/models/detectors/grounding_dino_independent_no_text_self_attention_osp.py` | OSP 模型與 teacher／保留約束實作 |
| `groundingCLIP/tools/train.py`／`test.py` | 訓練與評估 CLI |
| `groundingCLIP/tools/preflight_central_fullft.py` | 路徑、runtime、空間等訓練前檢查 |
| `groundingCLIP/tools/collect_central_fullft_metrics.py` | Full-FT 指標整理 |
| `groundingCLIP/tools/collect_central_osp_metrics.py` | Cars 曲線與指定 checkpoint 的 retention 整理 |
| `groundingCLIP/jobs/` | 安裝、zero-shot、中央、修補與補評估的封存 job |
| `records/groundingCLIP_runs/` | 歷史執行紀錄，包含當次 resolved 配置與 JSON-lines 曲線 |

詳細的路徑見 [FILE_INDEX.csv](FILE_INDEX.csv)。MMEngine 可能把 JSON-lines 記錄命名成 `.json`。

<a id="notes"></a>
## 6. 注意事項、失敗經驗與適用限制

- **loss 尺度與上限**：GC-v2 增加／調整 balancing、warm-up／ramp 與保護策略。不能把 YOLOE 的 lambda 上限原封不動搬來，或只因 loss 有加入就認為約束生效。
- **凍結狀態**：舊 `NANO4_SETUP.md`／部分 W&B 註記非反映最終 resolved config；實際的 `language_model.freeze` 與 optimizer 設定才是依據。
- **數值錯誤**：先前 AMP 曾出現非有限 loss，基線配置加入檢查；不能看到 job 還在跑就假設 optimizer 正常更新。
- **checkpoint 與空間**：不保留 optimizer state 的 checkpoint 不等於可完整 resume；`max_keep_ckpts` 可能回收舊版本，補評估前要確認 best／last／指定 epoch 檔案仍存在。
- **跨框架比較**：YOLOE／GD 初始化、AP 定義、batch、freeze、文字處理不同，不應把數字直接排成「哪個方法最好」而不對齊協定。
- **研究限制**：目前只支持本 GD-family 中央配置下的有限改善，沒有 GD-FL、沒有 A³＋OSP 聯合訓練，也沒有跨架構普遍有效的驗證。
- 發布時只做靜態與封存檢查，沒有重新編譯完整環境或重跑分數。資料、權重與變更後的 module／CUDA 組合仍需驗證。

## 7. 上游與授權

基礎研究框架：[GroundingCLIP](https://github.com/ccuvislab/groundingCLIP)、[MMDetection](https://github.com/open-mmlab/mmdetection)。模型來源版本見 `groundingCLIP/SOURCE_REVISION` 與 [ARCHIVE_PROVENANCE.json](ARCHIVE_PROVENANCE.json)，MMDetection 原授權見 [第三方授權](THIRD_PARTY_LICENSES/LICENSE.MMDetection-3.3.0)。

[專案總覽](PROJECT_OVERVIEW.md) · [YOLOE OSP 與 Fed-OSP](https://github.com/supercookie666/Undergraduate-Project/tree/yoloe-ovod-forgetting)
