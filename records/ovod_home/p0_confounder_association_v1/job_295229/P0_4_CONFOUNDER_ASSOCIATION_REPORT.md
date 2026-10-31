# P0-4 Confounder-Aware Association Report

## 判定：INCONCLUSIVE

current single-seed trajectories cannot identify the drift-forgetting link

這是單一訓練 seed 的機制篩選。Round 是同一路徑中相依的時間點，不是獨立重複實驗；HC3 區間也不是跨 seed 的不確定性。因此本報告不聲稱 feature drift 造成 Novel forgetting。

## 分析定義

- D：Frozen zero-shot teacher 固定語意位置上的 prompt-aligned feature drift（1 − cosine）。
- A：Base AP50 adaptation = adapted Base AP50 − zero-shot Base AP50。
- F：Novel AP50 forgetting = zero-shot Novel AP50 − adapted Novel AP50。
- Progress：已完成的 local epochs／FL rounds 除以 protocol 總數 12；Central epoch0/3/6/9 對應完成 1/4/7/10 epochs。
- 主要母體：36 個 FL 保存狀態；Central 五點只做 within-path 與 all-pooled sensitivity。

## 主要調整模型

| K | β drift | HC3 95% CI | VIF drift | Condition | Identifiability |
|---:|---:|---:|---:|---:|---|
| 50 | 0.0204 | [-0.3513, 0.3922] | 132.40 | 24.95 | NON_IDENTIFIABLE |
| 100 | -0.0203 | [-0.5559, 0.5153] | 301.96 | 37.36 | NON_IDENTIFIABLE |
| 300 | -0.1220 | [-0.8850, 0.6409] | 612.21 | 52.96 | NON_IDENTIFIABLE |

模型為 standardized `F ~ D + A + normalized progress + FL trajectory fixed effects`。VIF > 10、condition number > 30 或 rank deficiency 時，β 不可作強解讀。HC3 CI 只處理異質變異，不處理 round autocorrelation 或 training-seed uncertainty，因此只作 sensitivity，不作 confirmatory gate。

## Primary matched-Base sensitivity（caliper = 0.002，round gap ≤ 2）

| K | Pairs | Unique checkpoints | Non-uncertain | Concordance | Δ Spearman | Status |
|---:|---:|---:|---:|---:|---:|---|
| 50 | 2 | 4 | 2 | 1.0000 | -1.0000 | INSUFFICIENT_NEAR_ROUND_MATCHES |
| 100 | 2 | 4 | 2 | 1.0000 | -1.0000 | INSUFFICIENT_NEAR_ROUND_MATCHES |
| 300 | 2 | 4 | 2 | 1.0000 | -1.0000 | INSUFFICIENT_NEAR_ROUND_MATCHES |

配對只在不同 FL 條件間進行，先最小化 round gap，再最小化 Base-adaptation gap，採 deterministic greedy one-to-one matching。Drift bootstrap CI 重疊者視為不確定 tie；aggregate pairs 可跨 path-pair 重用 checkpoint，因此判定要求三個 path-pair 分別一致，不把 aggregate count 當獨立樣本數。

## H3 same-round 診斷

| K | Comparison | Drift higher | Forgetting higher | Joint higher | Descriptive H3 |
|---:|---|---:|---:|---:|---|
| 50 | severe_vs_iid_same_round | 0.0833 | 0.0833 | 0.0000 | NO |
| 50 | extreme_vs_iid_same_round | 0.2500 | 0.2500 | 0.0833 | NO |
| 50 | ordered_extreme_gt_severe_gt_iid_same_round | 0.0000 | 0.0833 | 0.0000 | NO |
| 100 | severe_vs_iid_same_round | 0.0833 | 0.0833 | 0.0000 | NO |
| 100 | extreme_vs_iid_same_round | 0.2500 | 0.2500 | 0.0833 | NO |
| 100 | ordered_extreme_gt_severe_gt_iid_same_round | 0.0000 | 0.0833 | 0.0000 | NO |
| 300 | severe_vs_iid_same_round | 0.0833 | 0.0833 | 0.0000 | NO |
| 300 | extreme_vs_iid_same_round | 0.2500 | 0.2500 | 0.0833 | NO |
| 300 | ordered_extreme_gt_severe_gt_iid_same_round | 0.0000 | 0.0833 | 0.0000 | NO |

## 完整性與限制

- Zero-shot reference：Base AP50=0.5660，Novel AP50=0.6586。
- 已驗證 41/41 adapted checkpoints 具有正式 Base/Novel/All AP；Central epoch0/3/6/9 為本 job 新補，其餘全部重用 canonical report。
- 所有正式 AP 使用完整 4,836 張、All-65 單一 prediction set、conf=0.001、IoU=0.7、max_det=300、未 fuse、prompt guard 通過。
- Raw correlation 若在加入 progress 後消失或因共線無法辨識，必須解讀為 round-confounded，而非 feature drift 的獨立效果。
- `p0_4_adjusted_association.png` 將 raw、adjusted residual、HC3 coefficient 與 matched comparison 放在同一張圖。
