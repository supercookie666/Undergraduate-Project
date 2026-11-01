# Undergraduate Project｜物件偵測與聯邦學習研究紀錄

這個 repository 整理大學專題期間的四條研究主線：**跨域物件偵測、聯邦微調、開放詞彙能力保留，以及防遺忘方法的跨框架移植**。

程式、實驗配置與精簡結果依研究主題放在不同分支；本頁由研究分支提供總覽；預設分支為 `yoloe-ovod-forgetting`，不使用 main 分支。這不是將四個方法串在一起執行的訓練系統。

## 從哪裡開始？

| 想了解的問題 | 研究分支 | 主要模型／資料 |
|---|---|---|
| 資料中的大小物件比例不同，會如何影響聯邦與跨域偵測？ | [YOLOv9 尺寸偏斜與跨域研究](https://github.com/supercookie666/Undergraduate-Project/tree/yolov9-size-domain) | YOLOv9；Cityscapes、BDD100K、KITTI 統計 |
| 如何把 YOLOE 接進 FL，並比較微調範圍、LoRA 與來源域？ | [YOLOE 聯邦微調與多來源研究](https://github.com/supercookie666/Undergraduate-Project/tree/yoloe-federated-adaptation) | YOLOE；KITTI、Cityscapes、Sim10K、BDD100K |
| 模型學會細粒度 Cars 後，如何減少原有 OVOD 能力的退化？ | [YOLOE OVOD 防遺忘研究](https://github.com/supercookie666/Undergraduate-Project/tree/yoloe-ovod-forgetting) | YOLOE、OSP；Cars Model-189、COCO、miniLVIS、OV-COCO |
| OSP 移到另一種 OVOD 架構後，效果與限制是什麼？ | [GroundingCLIP 中央研究](https://github.com/supercookie666/Undergraduate-Project/tree/groundingclip-central) | GroundingCLIP／GD-family；Cars、COCO、miniLVIS |

如果只想看最後的防遺忘成果，建議先讀 **YOLOE OVOD 防遺忘**，再看 GroundingCLIP 的移植與限制。

## 如何閱讀這份研究封存

每個研究分支都有自己的 README，依序說明目的、資料、環境、操作流程、腳本與已知限制。四個分支共享導覽歷史，但應各自 checkout／clone 使用，不需要合併後再訓練。

```bash
git clone --single-branch --branch yoloe-ovod-forgetting \
  https://github.com/supercookie666/Undergraduate-Project.git yoloe-forgetting
cd yoloe-forgetting
python scripts/verify_archive.py
```

上面的驗證只讀取封存檔並檢查雜湊與 Python 語法，**不會下載資料、占用 GPU 或開始訓練**。

| 分支內的導覽檔 | 用途 |
|---|---|
| `README.md` | 從研究問題到操作流程的入門指南 |
| `FILE_INDEX.csv` | 搜尋腳本、配置、歷史快照及去識別化來源路徑 |
| `RESEARCH_MANIFEST.json` | 原始／發布版本雜湊與檔案角色 |
| `ARCHIVE_LAYOUT.json` | 目錄責任分工 |
| `ARCHIVE_PROVENANCE.json` | 上游來源、保存範圍與發布限制 |
| `PUBLICATION_CHECKS.json` | 發布時的靜態檢查紀錄，不是訓練成功認證 |

## 範圍與重現條件

- 這是**研究程式與實驗紀錄封存**，不是承諾所有歷史腳本在任意電腦上一鍵成功的通用套件。
- 原始環境以 Linux、NVIDIA GPU、Slurm、Conda／Singularity 為主；叢集分區、GPU 數與 allocation 必須自行確認。
- 不隨庫提供原始資料集、實驗室 Vehicle 資料、預訓練／微調權重、容器映像或已安裝環境。須合法取得並設定路徑。
- 保存舊版、失敗探索與修正版是為了交接與追溯，**檔案存在不代表方法有效或是推薦入口**。
- 發布時做過語法、敏感資訊模式、檔案雜湊與 Python 非字串結構對照；沒有重新跑完整 GPU 實驗。讀 README 時請區分「歷史完成的實驗」與「發布後重新驗證」。
- 公開副本中的使用者路徑與叢集帳號已參數化；`${WORK_ROOT}` 等是待設定變數，不是資料下載位置。

## 研究歸屬與授權

本專題的工作在於研究配置、FL 執行與聚合串接、資料切分、分析／評估，以及 OSP 等研究實作；**不宣稱 YOLOv9、YOLOE、GroundingCLIP 或 MMDetection 為本人開發**。上游來源、版本與原授權請見各分支紀錄。不同子專案的授權不應視為已統一；資料與權重也不因程式公開而自動取得再散布權利。

## 文件寫法參考

文件採用成熟專案常見的「用途 → 最小流程 → 配置／資料 → 進階功能 → 限制與來源」安排，參考 [PEFT](https://github.com/huggingface/peft)、[MMDetection](https://github.com/open-mmlab/mmdetection)、[YOLOE](https://github.com/THU-MIG/yoloe) 與 [torchtune](https://github.com/meta-pytorch/torchtune) 的文件組織；不是複製其效能宣稱，也不代表這些專案都是本 repository 的相依套件。
