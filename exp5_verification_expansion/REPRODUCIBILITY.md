# 第 6 章扩展实验复现说明

## 1. 实验边界与输入

本目录是唯一写入位置；原始 Table 4、前一阶段交付、历史缓存和论文正文均不修改。

前置证据：

- `exp4_temporal_retention_calibration/EXPERIMENT_HANDOFF.md`
- `TEMPORAL_RETENTION_AUDIT.md` 与冻结 `scripts/strict_metrics.py`
- `CALIBRATION_MECHANISM_REPORT.md`
- 原始 Table 4 及 `exp3_verification/extended_validation/ORIGINAL_AUDIT_DATA/`

正式设计与统计容忍区间在结果产生前冻结于 `EXPERIMENT_DESIGN.md`。原始流审计见 `ORIGINAL_REPLAY_AUDIT.md`。

## 2. 环境

- Windows / Git Bash，Python 3.13.3；项目现有 NumPy、pandas、SciPy、Matplotlib、PyTorch、transformers、momentfm。
- CPU 32 逻辑核，实验使用 3–4 个工作进程，每进程单线程。
- MOMENT-1-small 本地 Hugging Face 缓存，离线加载，task=reconstruction。输入窗 W=512、s=32，每窗 64 patches、embedding dimension 512。
- 原 MOMENT-1-base 不可用，因此新流不与原 base 绝对分数直接比较；检测/查询/传播参数保持原配置。
- 随机流 seed 由析因 cell 和 seed_index 唯一确定；bootstrap seed=20270102，20,000 次。

## 3. 运行顺序

```bash
cd adaptation-retention/exp5_verification_expansion

# 已完成的审计与正式设计
# ORIGINAL_REPLAY_AUDIT.md / EXPERIMENT_DESIGN.md

python scripts/generate_streams.py
python scripts/extract_moment_small.py --pilot --workers 3
python scripts/run_experiments.py --mode pilot --workers 3
python -m unittest discover -s tests -v

python scripts/extract_moment_small.py --workers 16
python scripts/audit_generated_data.py
python scripts/run_experiments.py --mode main --workers 8
python scripts/run_experiments.py --mode robust --workers 8
python scripts/build_paired_analysis.py
python scripts/plot_results.py
python scripts/write_reports.py
python scripts/make_manifest.py
```

主实验和稳健性实验分开运行，避免断点键和输出表混淆。两者支持按 `stream_id + config_id` 断点续跑；已完成配置只有在对应结果行存在时才跳过。若修改科学实现，应使用新目录或删除本目录中对应的不完整运行，不得复用旧缓存。

## 4. 独立样本和配置

- 540 条独立数据流：3 durations × 3 strengths × 2 backgrounds × 3 shapes × 10 seeds。
- 108 条稳健性流：54 个条件中固定 seed_index=0,1，非结果导向选择。
- 主实验：540×3B×3 arms=4,860 runs。
- 稳健性：108×11 configs×3 arms=3,564 runs。
- 合计 8,424 runs，但独立统计单位始终为 540 条流。
- 配对表为 C−B，共 2,808 个流内配对；A/B 仅作探索性补充。

## 5. 输出

- `STREAM_LEVEL_RESULTS.csv`：4,860 个主运行及逐流参数、校准、查询、记忆、检测和效率指标。
- `ROBUST_STREAM_LEVEL_RESULTS.csv`：3,564 个稳健性运行。
- `PAIRED_COMPARISON.csv`：流内 C−B 配对，含 B/C 原值、Δ 和每查询收益。
- `MECHANISM_PAIRED_DETAILS.csv`、`MECHANISM_SUMMARY.csv`：跨阈、裕量、邻域和适应机制。
- `STATISTICAL_SUMMARY.csv`：分布、95% CI、改善/不变/下降比例及 ±0.05 等价性判断。
- `trajectories/`：每个运行的窗口和候选结构化数组 NPZ，支持 `allow_pickle=False`。
- `FIGURE_DATA/`、`FIGURES/`：完整绘图源数据、PDF 和 PNG。
- `STATISTICAL_ANALYSIS.md`、`MECHANISM_ANALYSIS.md`、`FINAL_EXPERIMENT_REPORT.md`：实际结果解释。
- `RUN_MANIFEST.csv`、`TRAJECTORY_MANIFEST.csv`、`EVIDENCE_VALIDATION.json`：运行与证据完整性审计。

## 6. 时间与标签语义

窗口 `[u,u+512)` 在 `η=u+512` 才评分。严格事件内和前向点级指标直接调用前一阶段冻结实现；不回填、不插值、不把不可评价事件记零。

外部验证是显式模拟 oracle：当前窗先评分，候选窗口完整后可用 any-hit 标签反馈。传播只影响查询之后的候选，缓冲区旧候选不追溯。正常漂移永远标为正常，用于 post-shift FPR 和适应损失分析。

## 7. 数值与缓存核验

Pilot 的 VUS-PR 快速实现与官方实现最大误差小于 3e-17；全部严格事件可评价，B/C 查询与反馈一致。NPZ 使用显式 NumPy dtype，不依赖 pickle。最终审计将检查全部 8,424 个轨迹文件、结果键、540 个流与 latent、查询配对、指标范围和图表源数据。

## 8. 已知限制

- 新数据是受控合成流，跨背景结论仍受生成器覆盖范围限制。
- MOMENT-small 与原 base 的表示维度不同，主结论针对算法和条件机制，不声称模型版本间数值等价。
- 每个异质性 cell 只有 10 个独立流，分层结果为探索性；主要确认性分析只在 B=8 的 540 流总体配对上。
- 正常漂移位于异常后恢复区之后，用于独立适应评价；它不等价于异常与漂移同时发生的所有现实场景。
