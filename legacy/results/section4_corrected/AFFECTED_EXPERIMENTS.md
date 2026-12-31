# Affected-Experiment Inventory（映射修正影响面清单）

检查对象：所有调用 `windows_to_pointwise(_causal)` 的脚本（grep 全 scripts/ + src/）。
两个修正：Fix 1 = causal 映射空隙由线性插值改为 hold；Fix 2 = raw 窗口分数与映射 starts 对齐。
判断标准：是否 (a) 用 causal 映射且有效 stride ≠ 32（出现空隙），或 (b) raw 窗口分数与映射
starts 不同源。

## 受影响（第四章，本次已重算）

| 脚本 | 实验 | 影响 |
|---|---|---|
| `m4_p0_audit2.py` (R042) | 第四章全基准审计（本次定向重算） | Fix 1: 150/350 条 eff>32 序列的 causal 映射；Fix 2: 同 150 条的 raw 配置两映射 |
| `m4_p2_labelfree.py` (R046) | 第四章 labelfree 固定前缀控制（r046_p2_labelfree.csv；论文 0.201 vs 0.213 的来源） | Fix 1: 使用缓存自适应 starts + causal 映射，150 条受影响。**本次未重跑**（任务范围外；需作者确认是否重算） |
| `m6_e04_tsb_verify.py` | TSB 验证（子集） | Fix 1 同样适用；历史 e04 结果未在第四章正文引用。**未重跑** |

## 不受影响（第 5/6 章受控实验 + 早期脚本）

| 脚本 | 原因 |
|---|---|
| m4_r032_controller / m4_r033_memstream / m4_r035_verify / m4_r037_budget_use / m4_r038_deploy / m4_r039_scale / m4_r040_decouple / m4_r045_drift_scale / m4_r047_budget_ext | 合成受控套件：W=512, STRIDE=32 固定，均匀窗口序列 → causal 映射无空隙（插值分支不触发）；raw 与 latent 起点一致 |
| m4_r044_ws.py（W/s sweep） | 仅用 symmetric 映射；其空隙线性插值本就是 Eq.(1) 规定的规则，不受 causal 修正影响 |
| m4_r041_timescale.py / m4_r043_capacity.py | 仅 symmetric 映射；固定 stride |
| m4_p0_* (R021–R028, TSB-30 审计)、m1_*、m2_* | 仅 symmetric（离线 VUS 口径）或固定 stride 32 的 causal（TSB-30 短序列，无空隙） |

结论：两个实现问题的影响局限在第四章的全基准（350 条）类实验；第 5/6 章受控合成实验
（W/s sweep 用 symmetric 规则、其余 stride=32）不受影响，无需重跑。
