# Warm-up Reconciliation（上一轮补充实验口径核对与修正）

对 EXPERIMENT_REPORT.md 中四处口径/数字不一致的核对结果。

## 1. n=349 paired series 与 five failed series

- 最终状态（重试完成后）：350 条序列全部处理完毕；paired 分析 n = 349。
- 5 条 MemoryError 超长序列（331_UCR 900k；171/172/175/176_MITDB 650k）经
  `s4_expA_retry_parallel.py`（5 workers）低并发重试**全部恢复**（两变体均 OK）。
- 唯一排除：`277_NEK_id_1_WebService_tr_500_1st_17`——其 88 个异常点全部位于前 512 点
  warm-up 区内，裁剪后无异常标签（`no_anomaly_in_cropped`），按协议记录排除原因，
  **不是失败**（`WARMUP_SENSITIVITY_FAILURES_*.csv` 中 14 行均为该序列的该原因）。
- 重试后两变体聚合已刷新：n=349；最大 inflation delta 不变（fixed +4.18pp raw_rolling、
  reestimate +4.82pp raw_static）；排名 Spearman=1.0 不变。
- 结论：原报告"5 条失败"是首轮资源性失败、现已恢复；最终 n=349 = 350 − 1 条协议排除。

## 2. 最大 mapping-inflation change：4.2pp 还是 4.6pp

- fixed-sw 主分析（`WARMUP_SENSITIVITY_fixed.csv`）：最大 +4.18pp，raw_rolling_knn
  （45.9% → 50.1%）。
- reestimate-sw 次分析（`WARMUP_SENSITIVITY_reestimate.csv`）：最大 +4.82pp，raw_static_knn。
- 报告中曾出现 "+4.6pp" 属**笔误**，两处（Executive summary A.5、F.5 英文段落）已更正为：
  主分析 ≤ +4.2pp（raw_rolling）、次分析 ≤ +4.8pp（raw_static）。
- 两口径对应不同分析版本，数值各自成立；正文引用时需注明属于哪个 sw 口径。

## 3. Eight configurations 的 zero-detection series 范围

- 正确范围（`EVENT_DETECTION_STATISTICS.csv` 的 `n_series_zero_detected_events`）：
  rolling_zscore = 33（最少），raw_rolling_knn = 146（最多），即 **33–146**。
- 报告中曾写 "88–146" 属**笔误**（88 是 static_knn 的值，被误当区间下界），已更正为 33–146。

## 4. 所有百分比的计算分母

| 量 | 分母 | 分子 |
|---|---|---|
| mapping inflation | macro mean forward VUS-PR（未舍入逐序列值先取均值） | mean_retro − mean_fwd |
| memory inflation | macro mean causal-memory VUS-PR | mean_oracle − mean_causal |
| micro missed fraction | 全部序列的事件总数 Σ N_event | Σ N_missed |
| macro missed fraction | 含事件序列数（350/350 均有事件） | Σ_j N_missed,j / N_event,j 的均值 |
| win rate | 序列数（350） | 修正值 > 原值的序列数 |
| 修正前后相对变化 | 原值（macro mean forward VUS-PR） | 修正 − 原 |
