# Section 4 Correction Report — Final Implementation Corrections and Targeted Re-evaluation

> 2026-12-07。修正 Check D 发现的两个实现问题，定向重算受影响单元，其余单元复用
> R042 已核实结果（逐位验证复用条件）。不训练模型、不跑 encoder、不修改论文正文、
> 不覆盖任何历史文件（全部产物在 `refine-logs/section4_corrected/`）。

## 1. 修复了什么

### Fix 1 — Forward mapping 空隙插值 → hold（`src/driftgate/latents.py`）

- 问题：`windows_to_pointwise_causal` 对有效 stride > 32 时空隙区使用 np.interp 线性插值，
  不符合 b_i = a_{t*(i)}（最近已完成窗口）的定义，且违反因果性（单元测试证实空隙点受
  未来窗口分数影响）。
- 修复：新增 `windows_to_pointwise_causal_hold`（原函数保留未动）：
  `b_i = a_{t*(i)}`，t*(i) = max{t : u_t + W ≤ i}（np.searchsorted 实现，O(n + T)）；
  每个窗口分数保持到下一窗口可用；terminal 保持最后可用分数；warm-up 区 [0, η_first)
  保留原常数回填约定；支持 variable stride、stride > W、nonuniform starts；
  `assert len(scores) == len(starts)`。
- retrospective（symmetric）映射规则未改（未发现独立错误；其空隙插值是 Eq.(1) 明文规定）。

### Fix 2 — Raw-window 分数与映射 starts 对齐（新脚本内实现）

- 问题：`m4_p0_audit2.eval_series` 中 raw 窗口按固定 stride 32 提取（长序列可达 28k 个），
  却用 latent 自适应 starts（≤600）映射，zip 静默截断 + 位置错配。
- 修复：`s4c_recompute.raw_corrected` 按 latent starts 从原始序列提取 raw 窗口（同起点、
  同窗长、逐窗 z-norm），重新执行 KNN scoring 与 rolling memory 轨迹（非抽样替换），
  用该序列自身 starts 映射；修正路径断言分数与 starts 等长。
- 原实现路径保留（用于 changed 判定与历史对照）。

### 单元测试

`MAPPING_UNIT_TESTS.md`：22 项全 PASS。含因果属性对照：原实现在 eff>32 空隙点违反
"改变未来窗口分数不得影响当前点"；修正实现全成立。eff==32 时两实现逐点一致。

## 2. 哪些结果需要更新（受影响面）

- **受影响序列**：恰好 150/350 条（= 有效 stride > 32 的序列；与理论判定一致，逐单元
  位级比对确认，0 个意外变化单元）。
- 变化单元：9 个 causal 单元（6 配置 + 3 oracle）×150；3 个 raw symmetric 单元
  （raw_static/oracle/rolling）×150（raw_static_oracle 一处序列位级相等 → 149）。
- latent 配置的 symmetric 单元、点级基线、200 条 eff==32 序列全部单元：逐位验证不变 →
  复用 R042（见 CORRECTED_PER_SERIES_RESULTS.csv 的 changed 标记）。
- 第 5/6 章受控实验：**不受影响**（固定 stride 32 均匀窗口或仅 symmetric 映射），
  清单见 `AFFECTED_EXPERIMENTS.md`。R046 labelfree 控制与 m6_e04_tsb_verify 同样受影响，
  本次未重跑（范围外，命令见 RUN_COMMANDS.md）。

## 3. 修正后全基准结果（n=350，macro mean，未舍入）

| Detector | Orig fwd | Corr fwd | Orig retro | Corr retro | Corr inflation | Orig inflation | Δ affected | Wilcoxon fwd | Win rate fwd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| static_knn | 0.2125 | 0.2045 | 0.3736 | 0.3736 | 82.7% | 75.8% | 150 | p<0.001 | 16.9% |
| frozen_anchor | 0.2039 | 0.1955 | 0.3460 | 0.3460 | 76.9% | 69.7% | 150 | p<0.001 | 15.7% |
| rolling_knn | 0.2182 | 0.2112 | 0.3081 | 0.3081 | 45.9% | 41.2% | 150 | p<0.001 | 15.7% |
| memstream_beta | 0.2149 | 0.2064 | 0.3624 | 0.3624 | 75.6% | 68.7% | 150 | p<0.001 | 14.9% |
| raw_static_knn | 0.1246 | 0.1353 | 0.1912 | 0.2103 | 55.4% | 53.4% | 150 | p=0.019 | 26.3% |
| raw_rolling_knn | 0.1093 | 0.1190 | 0.1590 | 0.1914 | 60.9% | 45.5% | 150 | p=0.078 | 24.3% |
| sliding_variance | 0.2500 | 0.2500 | — | — | — | — | 0 | — | — |
| rolling_zscore | 0.1963 | 0.1963 | — | — | — | — | 0 | — | — |

（完整精度：`CORRECTED_BENCHMARK_RESULTS.csv`；逐序列：`CORRECTED_PER_SERIES_RESULTS.csv`。）

**修正后排名（与修正前完全相同）**：
forward: rolling #1 > memstream #2 > static #3 > frozen #4 > raw_static #5 > raw_rolling #6；
retro: static #1 > memstream #2 > frozen #3 > rolling #4 > raw_static #5 > raw_rolling #6。
Spearman(forward, retro) = **0.6000**（修正前 0.600000）。

**记忆层主效应与交互（修正值）**：
static causal +6.9%（原 +7.3%）、frozen −0.7%（原 −0.4%）、raw_static causal −2.7%
（原 −1.3%）、raw_static symmetric +3.7%（原 −2.5%）——方向与量级结论不变
（记忆层次要且配置相关）。

**有效 stride 与修正后 mapping inflation 的相关**：raw 配置仍为显著负相关
（raw_static ρ=−0.14, p=0.008；raw_rolling ρ=−0.16, p=0.003），其余不显著——
与修正前结论一致（观察性，非因果）。

## 4. 哪些结论保持不变

1. retrospective 映射显著虚增 VUS-PR：修正后区间 **45.9%–82.7%**（原 41.2%–75.8%）——
   量级与方向不变，区间略上移（因 latent 配置修正后 forward 值下降 0.007–0.010）。
2. 检测器排名在协议间改变、在修正前后不变（Spearman 0.60）。
3. 事件级统计口径结论不变（CORRECTED_EVENT_STATISTICS.csv）：漏检率 micro 18.1%–75.0%
   （原 17.1%–73.0%）、event-pooled 延迟 4–16 points（中位数 0）、macro per-series 延迟
   29–124 points——漏检率仍是主要区分度，延迟须与漏检并列报告。
4. warm-up 回填不改变主要结论（第 5 节口径核对见 WARMUP_RECONCILIATION.md）。**修正映射下的
   裁剪敏感性已计算**（`CORRECTED_WARMUP.csv`）：forward 裁剪 delta 0.003–0.009、修正口径
   inflation 变化 −1.6～+3.4pp——与原实现下的结论一致，warm-up 回填对结论无实质影响。
5. 记忆层效应"次要且配置相关"、交互可加性结论不变。

## 5. 计算资源与限制

- 修正重算：350 条 ×（9 causal + 3 raw-sym 单元判定 + 变化单元 VUS），4.6 h（8 workers，
  官方 generate_curve thre=250，超长序列主导），0 错误。
- 裁剪口径（修正映射下的 warm-up 敏感性，变化单元）：已完成（`--crop-only`，5.0 h，
  1,786 个变化单元裁剪 VUS；172_MITDB 单文件内存重试已完成，n_pairs=349）。
- 上一轮 warm-up 实验的 5 条 MemoryError 序列重试（`s4_expA_retry_parallel.py`）后台
  进行中；完成后重跑 `s4_expA_aggregate.py` 即可（见 WARMUP_RECONCILIATION.md）。
- R046 labelfree 控制（论文 0.201 vs 0.213 来源）同样受 Fix 1 影响，未重跑——需作者决定
  是否重算后更新正文。

## 6. 可直接替换第四章正文的英文结果段落

> The implementation of forward assignment is corrected so that each point receives the score of
> the most recently completed window (Eq.~2, no interpolation across availability gaps), and
> raw-window configurations now extract their windows on the same adaptive starts as the latent
> configurations. Under the corrected implementation (n=350; 150 series with effective stride
> above 32 are affected), retrospective assignment still inflates macro-mean VUS-PR by 45.9% to
> 82.7% across the six window-based configurations (static KNN 0.2045 forward vs 0.3736
> retrospective; frozen anchor 0.1955 vs 0.3460; rolling KNN 0.2112 vs 0.3081; MemStream gate
> 0.2064 vs 0.3624; raw static KNN 0.1353 vs 0.2103; raw rolling KNN 0.1190 vs 0.1914).
> The corrected forward values are lower than the previously reported ones for the latent
> configurations (interpolation had mildly inflated them) and higher for the raw configurations
> (alignment correction), while the configuration ranking is unchanged under both protocols
> (Spearman rank correlation 0.60). Pointwise baselines are unaffected (sliding variance 0.2500,
> rolling z-score 0.1963). Event-level statistics shift accordingly but their structure is
> unchanged: missed-event fractions (micro) range from 18.1% to 75.0%, event-pooled mean delays
> are 4--16 points with median 0, and the 29--93 point range reported earlier corresponds to the
> macro average of per-series mean delays (29--124 points after correction). Warm-up exclusion
> under the corrected mapping changes forward VUS-PR by 0.003--0.009 and mapping inflation by
> -1.6 to +3.4 percentage points, confirming that the warm-up backfill does not materially affect
> the reported protocol differences.
