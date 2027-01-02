# 第 6 章后续实验交接报告

## 1. 本轮边界

本轮完成 tail recall 时间一致性审计、严格时间补充评价及 Section 5.5 校准机制实验。未修改论文正文，未覆盖历史文件，未启动第 6 章大规模扩展验证。

## 2. 两项实验的最终发现

### 2.1 时间一致性

- 原 window-overlap tail 包含大量事件结束后才产生的评分。真实固定 69 事件中为 400/926=43.20%；Figure 4 为 16/16；threshold-only 为每流 16/24；Table 4 合并为 50%。
- 真实 rolling 保持性退化仍然存在。固定 69 事件的 rolling/static：原口径 0.368/0.911，事件内 0.419/0.979，前向点级 0.431/0.980。长事件组差异最强；短事件组的事件内差区间包含零。
- 真实 161 个候选事件和固定 69 事件在严格窗口口径下全部可评价，无事件被赋零或流失。部分早期点没有因果评分，被排除并记录覆盖率。
- Section 5.1 statistical rolling 的原 recall=0.0425 修正为事件内 0.7500，原极端退化主要是评价口径现象。
- Figure 4 的 0.96875 高污染位于事件后；最后事件内污染为 0.46875。严格检测保持仍为 1，但原“事件内极高污染仍检测”的案例论证不成立。
- Table 3 的 prolonged MOMENT 原 tail=0.5 在严格口径下为 0；v6 statistical 从 0.0178 修正为 0.2852，raw 从 0.9370 修正为 0.8453。
- Table 4 的原 tail=0.50 在事件内和前向点级均为 0；两种验证策略仍完全相同，故“消除异常写入不改善召回”保留，但严格结果暴露了更严重的持续检测缺失。

### 2.2 校准机制

- 原周期信号周期 64、W=512、s=32 时，R8 每相位只有 4 个参考，k=5/7 被迫选取反相位近邻，距离接近 2；R16 每相位有 8 个，阈值恢复约 0.004。该机制在 20 个种子、全部 16 个查询中稳定出现。
- 自匹配排除和时间支持完全分离均不消除 R8 极端阈值，故它们不是主因。
- s=16/24 时阈值约为 1，s=64 时约为 0.004；周期—步长耦合已直接验证。
- 混合周期和非周期 AR(1) 下，增大 R 同样降低阈值并提高严格 recall，但接近 2 的反相位跳变不是普遍机制。
- R8 同时降低正常和异常报警，并非性能改善。原固定轨迹 R8 的事件内 tail=0.15625、正常窗口 FPR=0.317、平均裕量=-0.141；R16 对应 1.000、1.000、+1.851。
- 余弦距离、标准化、排序和嵌套参考实现未发现科学计算错误；已验证的局限是自匹配、支持重叠、局部覆盖不足以及周期生成器对极端结果的支配。

## 3. 已验证的代码位置

所有路径相对于工作区根目录。

- 严格指标实现：`adaptation-retention/exp4_temporal_retention_calibration/scripts/strict_metrics.py`
  - `contiguous_events`：半开连续事件；
  - `overlap_ids` / `original_partitions`：原窗口口径；
  - `internal_partitions`：事件内及真实中点划分；
  - `forward_sources` / `forward_scores`：latest-completed 因果映射；
  - `evaluate_shared_event`：两策略共享支持、NaN 不可评价及六类指标。
- 单元测试：`adaptation-retention/exp4_temporal_retention_calibration/tests/test_strict_metrics.py`
- 核心复算：`adaptation-retention/exp4_temporal_retention_calibration/scripts/run_retention_audit.py`
- Table 4 独立恢复：`adaptation-retention/exp4_temporal_retention_calibration/scripts/verification_replay.py`
- 校准控制：`adaptation-retention/exp4_temporal_retention_calibration/scripts/run_calibration_experiments.py`
- 汇总与绘图：`adaptation-retention/exp4_temporal_retention_calibration/scripts/analyze_and_plot.py`
- 冻结校准设计：`adaptation-retention/exp4_temporal_retention_calibration/CALIBRATION_PROTOCOL.md`

核验结果：真实原 recall 最大误差 1.11e-16；Table 3 的 190 组 recall 完全一致；Table 4 写入/污染最大误差 8.33e-17；原校准轨迹/阈值最大误差 4.44e-16。

## 4. 冻结后的严格评价定义

对窗口起点 `u_t`、窗长 W、事件 `[a,b)`：

1. 窗口支持为 `[u_t,u_t+W)`，评分可用时刻为 `η_t=u_t+W`。
2. 原指标保留：与事件 any-hit 重叠的有效窗口按时间排序，前 `floor(n/2)` 为 head，其余为 tail。
3. 事件内指标：仅纳入与事件重叠且 `a<=η_t<b` 的窗口；以 `m=(a+b)/2` 划分 `η<m` 的 head 和 `m<=η<b` 的 tail。
4. 前向点级指标：`t*(i)=max{t:η_t<=i}`，只把该窗口评分赋予点 i；无已完成窗口则该点不可评价，禁止未来回填和插值。按真实中点划分事件点。
5. 报警为 `score>threshold`；同一事件、指标和校准臂的策略使用相同有效支持。
6. 无有效窗口或点时为 NaN，状态 `not_evaluable`，不得赋零。部分无效点报告覆盖率。
7. 保留原 69 事件固定群体；重新应用 event-internal head>0.5 只能作为独立敏感性分析。

## 5. 原核心结论状态

| 原结论 | 状态 | 后续使用方式 |
|---|---|---|
| Rolling 在真实长事件中保持性退化 | 保留 | 用严格数值和聚类 CI |
| 短事件组也有明确退化 | 证据不足 | 报告 CI 包含零，不作强断言 |
| Statistical rolling 几乎完全丧失事件内检测 | 不保留 | 改为严格口径仍有退化但 recall=0.750 |
| Figure 4 证明 96.875% 事件内污染仍可检测 | 不保留 | 改为事件后高污染；事件内最后值 0.46875 |
| 污染不必然等于检测失败 | 一般机制仍合理 | 需用事件内近邻几何和阈值论证，不能沿用原 Figure 4 数值 |
| Prolonged MOMENT 比 raw 保持更好 | 严格口径不保留 | 两者 strict tail 均为 0 |
| 校准可独立造成 tail recall 崩溃 | 保留 | 严格对比 1.000→0.15625 |
| 传播清除异常写入但不改善召回 | 保留 | 两种策略 strict tail 都为 0，而非 0.50 |

## 6. 推荐给第 6 章的评价组合

### 主评价指标

- **Event-internal head/tail window recall**：与窗口级记忆写入、污染和 k-NN 评分自然对应，直接回答异常持续期间的记忆保持问题。
- 预先固定事件、有效支持和持续时间分层；事件等权，序列聚类 bootstrap。

### 必需辅助指标

- **Forward point head/tail recall**：验证结论不依赖窗口计数和事件内窗口平分；报告点覆盖率。
- **原 window-overlap head/tail recall**：仅作历史可比性对照，明确标为事件相关/可能延迟口径。
- **正常状态 FPR**：同时报告正常窗口 FPR 和无回填 forward normal-point FPR，分母不得混用。
- **Pre-update contamination、post-update contamination、写入数与 ERR**：用于机制分解，不能替代检测指标。
- **Score−threshold margin**：在 event-internal tail 上报告均值/中位数/分位数，区分评分衰减与阈值不合适。
- 保留检测延迟、VUS-PR 等既有指标时，继续明确其时间映射和离线/在线语义。

不建议仅使用原 tail=0.5 或单一污染率评价第 6 章策略。

## 7. 校准配置与新增对照建议

原配置没有发现余弦/k-NN 公式错误，但不能把原 R8 极端阈值视为一般记忆吸收现象。后续主实验应：

1. 保存校准查询、参考 ID、原始支持区间、自匹配和第 k 近邻来源。
2. 使用参考/查询时间支持分离的校准，排除自身；禁止异常后校准信息进入前瞻阈值。
3. 监控每查询有效同类近邻数和第 k 距离，不只检查 `R>=k`。
4. 固定评分轨迹比较阈值；改变 k/s 的实验单列。
5. 增加小型校准稳健性对照是值得的：R=8/16/32、k=5 的时间分离对照为最低配置；周期背景建议加 s=32/64 和 k=4/5。无需全因素笛卡尔积。
6. 同时报告正常 FPR、严格 tail 和裕量，避免把高阈值造成的全面静默误报为适应改善。

## 8. 新实验路径与运行方式

实验根目录：`adaptation-retention/exp4_temporal_retention_calibration/`

```bash
cd adaptation-retention/exp4_temporal_retention_calibration
python -m unittest discover -s tests -v
python scripts/run_retention_audit.py --part all
python scripts/run_calibration_experiments.py
python scripts/analyze_and_plot.py
python scripts/make_manifest.py
```

主要交付：

- `TEMPORAL_RETENTION_AUDIT.md`
- `RETENTION_METRIC_COMPARISON.csv`
- `EVENT_ELIGIBILITY_REPORT.csv`
- `CALIBRATION_MECHANISM_REPORT.md`
- `CALIBRATION_EXPERIMENT_RESULTS.csv`
- `NEIGHBOR_DISTANCE_AUDIT.csv`
- `figures/` 与 `figures/source_data/`
- `RUN_MANIFEST.csv`
- `REPRODUCIBILITY.md`

## 9. 尚未解决的问题及影响范围

- 真实初始化仍标签条件化，缓存 stride 依赖序列长度：严格时间审计不等于完全 label-free 部署验证，影响真实结果外推。
- 真实专用 float64 重放与通用 Section 4 轨迹在近阈值处可能不同：后续必须固定评分实现和数值精度，不能跨协议拼接。
- 真实部分早期点无因果评分：点级覆盖率不完全一致，需随结果报告，不得填补为零报警。
- 跨背景校准只覆盖三种受控背景，R 的普适最优值仍未知；不影响原周期相位机制结论。
- 前瞻 R32 对照使用更长正常基线和不同异常位置：它验证机制，不与原固定轨迹作完全同样的位置因果对比。
- 历史 schedule-controlled 源文件缺少 `os` 导入：本轮独立实现已复现其输出；后续若直接调用历史脚本需先处理该复现问题，但不要因此改变科学协议。
- 本轮未开展任何新的第 6 章扩展条件，以上建议供下一独立任务预先冻结方案后执行。
