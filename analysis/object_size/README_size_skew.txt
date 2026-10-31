檔案說明
========
1. analyze_size_skew_voc.py
   - 主分析腳本
   - 讀 VOC XML annotation
   - 產出教授要求的 4 類統計

2. run_size_skew_all.sh
   - 一次跑 BDD100K / Cityscapes / KITTI 的範例腳本
   - 預設 BASE_WORK=${WORK_ROOT}

教授要求對應輸出
================
每個 dataset 都會輸出到：
${WORK_ROOT}/size_skew_outputs/<dataset>_<split>/

其中包含：
- image_summary.csv
- object_summary.csv
- class_summary.csv
- dataset_summary.json
- plot_object_count_per_image_hist.png
- plot_size_ratio_bar.png
- plot_image_level_dominant_size_bar.png
- plot_per_class_size_distribution_stacked.png

重要：container 與 /work
========================
你現在 container 工作目錄在 ${HOME_ROOT}，
但資料放在 ${WORK_ROOT}，這是可以的，
前提是 container 內看得到 /work。

先檢查：
    ls ${WORK_ROOT}

如果看不到，代表啟動 container 時沒有把 /work bind 進去。

在 container 內安裝依賴
=====================
如果環境裡還沒有 pandas / matplotlib：
    python3 -m pip install --user pandas matplotlib

如何跑
======
把兩個檔案放進例如：
    ${HOME_ROOT}/size_skew_tools/

然後：
    cd ${HOME_ROOT}/size_skew_tools
    chmod +x analyze_size_skew_voc.py run_size_skew_all.sh

先測單一 dataset：
    python3 analyze_size_skew_voc.py \
      --dataset-name bdd100k \
      --dataset-root ${WORK_ROOT}/bdd100k/bdd100k \
      --split train \
      --size-mode relative \
      --small-thr 0.01 \
      --medium-thr 0.05 \
      --output-dir ${WORK_ROOT}/size_skew_outputs/bdd100k_train

一次跑三個：
    bash run_size_skew_all.sh ${WORK_ROOT}

可用 split
==========
BDD100K:
- train
- val

Cityscapes:
- trainval
- test

KITTI:
- train
- val
- trainval
- test
