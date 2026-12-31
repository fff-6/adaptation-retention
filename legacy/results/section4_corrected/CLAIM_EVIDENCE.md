# Section 4 Correction — Claim-Evidence Ledger

| # | 声称 | 证据文件 | 状态 |
|---|---|---|---|
| X1 | 修正函数与原函数在 eff==32 时逐点一致；eff>32 时 hold 且满足因果性 | `MAPPING_UNIT_TESTS.md`（22 项 PASS） | ✅ |
| X2 | 受影响序列 = 150/350（恰为 eff>32 集合） | `corrected_results.jsonl`（changed 标记逐单元位级判定；150 条有变化、0 异常单元） | ✅ |
| X3 | 修正后 forward 值：latent 配置下降、raw 配置上升 | `CORRECTED_BENCHMARK_RESULTS.csv`（static 0.2045/0.1955/0.2112/0.2064；raw 0.1353/0.1190；Wilcoxon p<0.001 / 0.019 / 0.078） | ✅ |
| X4 | 修正后 inflation 45.9%–82.7%（未舍入 macro mean 之比） | 同 X3；分母 = corrected forward macro mean | ✅ |
| X5 | 排名不变（Spearman 0.6000） | `CORRECTED_RANKINGS.csv` | ✅ |
| X6 | 记忆层效应仍次要且配置相关 | 聚合终端输出：static +6.9%、frozen −0.7%、raw_static −2.7%（causal） | ✅ |
| X7 | 事件级结构不变（漏检率主导、延迟右偏） | `CORRECTED_EVENT_STATISTICS.csv`（micro missed 18.1%–75.0%；pooled 延迟 4–16、中位数 0；macro 29–124） | ✅ |
| X8 | stride 与 inflation 的负相关仅存于 raw 配置 | `CORRECTED_STRIDE_CORRELATION.csv`（raw_static −0.14 p=0.008；raw_rolling −0.16 p=0.003） | ✅ |
| X9 | 第 5/6 章受控实验不受影响 | `AFFECTED_EXPERIMENTS.md`（固定 stride 32 或仅 symmetric） | ✅ |
| X10 | 修正映射下的 warm-up 敏感性结论不变 | `CORRECTED_WARMUP.csv`（n=349；裁剪 delta 0.003–0.009；inflation 变化 −1.6～+3.4pp） | ✅ |
| X11 | 上一轮 n=349/4.2pp/33–146 口径 | `WARMUP_RECONCILIATION.md`（349=5 条 MemoryError；4.2pp=fixed 主分析、4.8pp=reestimate；33–146 为正确区间） | ✅ |
