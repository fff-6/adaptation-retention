# 第 6 章扩展验证：冻结实验设计与统计方案

## 1. 前提、目标与不可变性

前一阶段严格指标已经验证，原始 Table 4 没有影响核心算法有效性的实现错误。原始 10 流只作历史机制示例，所有新输出写入 `exp5_verification_expansion/`，不覆盖历史结果，不修改论文正文。

目标不是维持“零污染、召回不变”的原叙事，而是估计传播在不同异常形态、强度、持续时间、正常漂移、表示和校准下的条件性收益、无效和损害。

主要确认性比较：**B=8 时，同一数据流上 C（verification + matched-query propagation）减 B（verification without propagation）的 event-internal tail recall**。异常写入和污染为保护端点，其余指标为次要或探索性结果。

## 2. 表示版本限制

原历史实验使用 MOMENT-1-base；当前环境无 base 权重且网络无法获取。新流主表示冻结为 **MOMENT-1-small，task=reconstruction，64 patches/window，embedding dimension 512，CPU，离线缓存**。模型加载与吞吐已实测。新实验保留原检测器、查询和传播参数，但不将 small 与原 base 的绝对分数直接比较。

跨表示稳健性另含 statistical features 和 raw z-normalized windows。表示变化始终显式标记，不与表示不变的主配对混淆。

## 3. 540 条独立数据流

### 3.1 析因设计

- 持续时间 L：512、1024、2048；
- 强度：weak、medium、strong；
- 背景：none、post_event_normal_drift；
- 异常形态：mean_shift、variance_scale、frequency_shift；
- 每个 cell 10 个独立种子，seed_index=0–9。

总计 `3×3×2×3×10=540` 条流、54 个条件。每条流使用唯一确定性 seed 和独立噪声，不共享基础随机轨迹；多策略、多 B 和多配置重放不增加独立流数。

### 3.2 时间轴

- W=512，s=32；异常起点 a=2560。
- 异常区间 `[a,a+L)`。
- 异常后先保留 512 点原背景恢复区。
- drift 条件下，从 `a+L+512` 起施加持续正常分布漂移，过渡长度 256；标签始终为 0。
- 流总长 `2560+L+2048`，即 5120/5632/6656 点；漂移后保留充足恢复与适应区间。
- 初始化前八窗；从窗口 8 开始评分。检测评估共同起点为 `η_8=8×32+512=768`，不进行 warm-up 回填。

### 3.3 背景生成

基线为两个周期分量、确定性相位和独立高斯噪声：

`sin(2πt/64 + φ1) + 0.35 sin(2πt/96 + φ2) + 0.05 ε_t`。

相位由流 seed 生成。`σ0` 是异常注入前前 1024 点的标准差。正常漂移在后异常恢复后发生，包括 1.5σ0 均值渐变和基频从 1/64 向 1/48 的平滑迁移；漂移永远标为正常，专门用于正常适应和 post-shift FPR。

### 3.4 异常形态与强度

强度参数在正式运行前固定，不根据检测结果调整：

| 形态 | weak | medium | strong | 注入定义 |
|---|---|---|---|---|
| mean_shift | 0.75 | 1.50 | 3.00 | 在事件内加 `γσ0` 常数偏移 |
| variance_scale | 1.25 | 1.75 | 2.50 | 以事件前均值为基准，将事件内偏差乘以 γ，得到约 γσ0 的波动尺度 |
| frequency_shift | 1.05 | 1.15 | 1.30 | 事件内两个基频同时乘 γ，保留幅度和噪声，形成持续频率/局部形状变化 |

所有异常在事件结束处恢复原背景。标签只由注入区间生成，不依赖任何检测结果。

## 4. 检测器、校准和查询安排

### 4.1 原核心参数

- MOMENT pooled mean embedding，W=512、s=32、C=32、k=5；
- cosine kth-NN，归一化稳定项 1e-12；
- pre-update 评分，随后处理候选与记忆；
- propagation：τ=0.90、P=16，余弦相似度严格 `>τ`；
- B=4、8、16，B=8 为主要比较，其余为敏感性分析。

### 4.2 校准

主实验保留原 prefix 校准：前八窗对初始八窗评分，检测阈值为正校准分数的 95% 分位数，写入门 `β=2×median(scores)`。检测门与写入门分离。

独立校准稳健性配置使用时间支持完全分离的参考和查询，全部在异常前：

- R16：reference windows 0–15，query windows 32–47；
- R32：reference windows 0–31，query windows 48–63；
- 每组 16 个查询，无自匹配；检测阈值为全部查询分数 95% 分位数，β 仍为其中位数两倍。

参考最后包含点均早于查询起点，查询在 a=2560 前完成。改变校准会同时影响检测门和写入门，因此作为独立配置，不宣称是固定轨迹阈值实验。

### 4.3 A/B/C 三组

- **A no_verification**：无外部查询；在相同 flush 时刻，全部候选按暂存顺序经过 β 门。
- **B verification_no_propagation**：查询当前缓冲区最新候选；异常拒绝、正常直接写入；其余候选按相同顺序经过 β 门。
- **C matched_query_propagation**：与 B 完全相同，另在 flush 时阻止到达时已匹配活跃异常 verdict 的未查询候选。

查询窗口集合仅由窗口数和 B 预生成并冻结。当前窗先评分后暂存，`t%B==0` 时 flush；新 verdict 从 `t+1` 到 `t+P` 生效，`was_hit` 在候选到达时冻结，不追溯旧候选。实际查询机会、实际查询、空机会、候选 ID、反馈和 pending 分别保存。

A/B/C 使用相同流、表示、初始化、校准、随机种子和缓冲规则。B/C 查询时刻、最新候选、反馈和 flush 必须逐配置断言一致。唯一系统性差异是 C 是否启用传播。

## 5. Pilot 与正式冻结

Pilot 使用固定 6 条正式流，覆盖三种异常形态、L=512/2048、两种背景和中等强度，输出隔离于 `PILOT/`。Pilot 验证：

1. 540 流生成参数、标签和时间轴；
2. MOMENT-small 离线提取和缓存维度；
3. A/B/C 查询与反馈配对、独立评分和记忆轨迹；
4. 冻结严格指标、NaN 规则和 FPR 分母；
5. 快速 VUS-PR 与官方实现的数值等价；
6. 逐窗口和候选决策记录完整性。

Pilot 失败则先修复实现，不启动全量。Pilot 不用于调参；通过后本文档中的配置不再改变。

## 6. 稳健性实验

在主实验前按全部 54 个条件的 `seed_index=0,1` 抽取 **108 条流**，不根据结果选择。全部稳健性实验只用 B=8，A/B/C 三组：

| 因素 | 配置 |
|---|---|
| 表示 | statistical features、raw windows（主实验已为 MOMENT-small） |
| 容量 | C=16、64（主 C=32） |
| 近邻数 | k=3（主 k=5） |
| 校准 | separated R16、separated R32（主原 prefix） |
| 传播范围 | P=4、32（主 P=16） |
| 相似度阈值 | τ=0.75、0.95（主 τ=0.90） |

每个因素单独变化，不做全组合。稳健性配置共 11 个，每配置 108 流×3 组。主实验共 540×3B×3=4860 个运行；稳健性共 108×11×3=3564 个运行；合计 8424 个运行，但独立数据流始终只有 540 条。

## 7. 指标与逐窗口记录

### 7.1 记忆和准入

保存 anomalous/normal writes、ERR、pre/post contamination、事件内污染、实际记忆跨度、正常候选未准入率、gate rejection、propagation-blocked normal/anomaly、pending、缓冲区大小和实际查询数。

正常候选未准入率定义为 `1-normal_writes/normal_candidates`，同时单独报告 gate rejection、propagation block 和 pending，避免混淆机制。

### 7.2 检测

- forward VUS-PR（主）与 retrospective overlap-average VUS-PR（明确标为离线）；
- event recall 和 causal forward detection delay，未检测为 NaN；
- 原 window-overlap head/tail；
- event-internal head/tail（主）；
- forward point head/tail；
- 原及事件内 tail/head score ratio；
- 正常窗口与 forward normal-point FPR；
- drift 条件下的 post-shift window/point FPR，无漂移时为 NaN；
- score−threshold margin。

严格指标直接调用前一阶段 `strict_metrics.py`，不重新发明定义。无有效窗口/点记 NaN，不赋零。

### 7.3 逐窗口与机制

每个运行保存压缩 NPZ：起点、结束点、实际可用时刻、分数、阈值、margin、报警、最近邻距离、前 k 近邻正常/异常数量、pre/post 污染、记忆跨度、候选异常标签、query candidate/answer、传播匹配和活跃 verdict 数。另保存候选级 decision、rescore、decision window 和写入状态。

C−B 机制分解：

- `new_alarms`：C 报警且 B 未报警；
- `cleared_alarms`：B 报警且 C 未报警；
- 事件内 margin/kth distance/neighbor count 的变化；
- 正常写入损失及 post-shift FPR 变化。

## 8. 验证效率

保存实际查询数、每查询阻断异常写入、每查询传播影响候选数、每查询错误阻断正常写入，以及 C−B 的 tail/contamination/FPR/VUS 收益每实际查询。B 不直接当作查询次数。

## 9. 统计方案

- 独立流是统计单位；C−B 为流内配对，A/B 对比仅为探索性。
- B=8 的 event-internal tail 是主要确认性终点；B=4/16 和全部稳健性配置为敏感性/探索性分析。
- 报告均值、中位数、标准差、Q1/Q3、95% 配对 bootstrap CI，以及个体改善/不变/下降比例。
- 使用 20,000 次数据流层面配对 bootstrap，seed=20270102；同一批索引用于各指标。540 流噪声独立，无需额外聚类。稳健性跨配置不合并成独立样本。
- 异质性按形态、强度、L、漂移、表示、容量和校准分层；每 cell 仅 10 流的分层结果为探索性。
- **等价性界限预先设为 Δtail=±0.05**：5 个百分点的平均绝对召回差被视为小于一个实际可接受的最小效应。采用 90% 配对 bootstrap CI 的 TOST 原则，只有整个区间落在 [-0.05,0.05] 才宣称均值等价；95% CI 不显著不等于等价。该界限不用于声称逐流报警完全相同。
- 典型案例只从 B=8 主流选取：最大改善、召回不变但 margin 改变的代表、最大下降；若无下降则选正常适应受损最大案例。规则在结果汇总前固定。

## 10. 资源和输出

MOMENT-small 采用批量提取、每工作进程单线程和独立 NPZ 缓存。原始流、latent、查询安排、运行参数、逐窗口轨迹、汇总表和哈希清单一一对应。预计 540 条独立流、8424 个运行，输出支持断点续跑，但已完成文件必须通过配置哈希和完整性校验后才可复用。
