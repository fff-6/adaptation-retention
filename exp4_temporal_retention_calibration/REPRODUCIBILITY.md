# 复现说明

## 1. 环境与依赖

- Windows，Git Bash；Python 3.13.3。
- 使用项目现有 NumPy、pandas、SciPy、Matplotlib；未安装新依赖，未运行 GPU 或编码器推理。
- 数值库线程在入口脚本中固定为 1。真实 Figure 2 评分使用 float64，以匹配专用历史实现并避免近阈值排序混用。
- 配对 bootstrap 种子为 20261229，20,000 次；真实事件按序列聚类重采样，校准实验按种子配对重采样。

## 2. 输入

所有路径相对于工作区根目录。

- 最新论文只读审计：`paper_rewrite/main.tex`、`paper_rewrite/sections/`、`paper_rewrite/appendix/appendix.tex`。
- 复现归档：`paper_reproducibility/research_artifacts_2026-12-30.zip`
  - 使用其中 `paper_rewrite/final_validation/trajectories/*_benchmark.npz` 的真实标签、窗口起点及历史评分；
  - 使用对应 JSON 的初始化窗口、原数据路径和配置；
  - 真实 retention/FPR 的最终评分统一按 Figure 2 专用后初始化协议从缓存表示重放，不混用通用 Section 4 rolling 状态。
- 真实 MOMENT 缓存：`data/tsbadu_latents/*.npz`，350 个文件，键为 `lat`、`starts`。
- 合成数据：
  - `data/synthetic/v2/`、`v2_latents/`：Figure 4 已有结果来源；
  - `data/synthetic/v4b/`、`v4b_latents/`：Table 3 和 Table 4；
  - `data/synthetic/v6/`：Table 3 与固定轨迹校准；
  - `data/synthetic/v7/`：Section 5.1 drift arms。
- 历史只读结果：`adaptation-retention/exp2_adaptation_retention/results/`、`exp3_verification/results/`、`legacy/results/`。

工作区 `data/raw/` 当前为空；真实标签来自上述复现归档，不依赖外部 `E:\driftgate-cache` 路径。该外部路径仅存在于归档元数据中，不是本轮运行依赖。

## 3. 一键运行顺序

```bash
cd adaptation-retention/exp4_temporal_retention_calibration
python -m unittest discover -s tests -v
python scripts/run_retention_audit.py --part all
python scripts/run_calibration_experiments.py
python scripts/analyze_and_plot.py
python scripts/make_manifest.py
```

脚本均从文件位置解析项目路径，不需要设置 `ADRD_DATA`。不要先运行历史 `schedule_controlled_ablation.py`：其当前源文件缺少 `os` 导入。本轮 `scripts/verification_replay.py` 是独立恢复实现，并已与历史输出逐项核对。

`run_retention_audit.py` 支持 `--part real|figure4|table3|threshold|adaptation|verification|finalize|all`。单独运行某一 part 会在当前进程只保留该部分记录，因此完整交付必须使用 `--part all`，不能用单部分结果覆盖完整 CSV。

## 4. 冻结协议与实现

- 严格指标：`scripts/strict_metrics.py`。
- 单元测试：`tests/test_strict_metrics.py`，5 个测试覆盖 Figure 4 精确索引、半开事件、因果禁止回填、真实中点/奇数点划分、NaN 不可评价。
- 校准预注册式冻结方案：`CALIBRATION_PROTOCOL.md`。
- 校准原始生成器的前 1024 点与对应 v6 流逐点断言一致；前瞻参考/查询支持不重叠也逐配置断言。
- 所有阈值为 95th percentile；是否加 1e-12 按各历史协议保留。新校准实验统一加 1e-12。

## 5. 输出结构

```text
exp4_temporal_retention_calibration/
├── TEMPORAL_RETENTION_AUDIT.md
├── RETENTION_METRIC_COMPARISON.csv
├── EVENT_ELIGIBILITY_REPORT.csv
├── CALIBRATION_MECHANISM_REPORT.md
├── CALIBRATION_EXPERIMENT_RESULTS.csv
├── NEIGHBOR_DISTANCE_AUDIT.csv
├── RUN_MANIFEST.csv
├── REPRODUCIBILITY.md
├── EXPERIMENT_HANDOFF.md
├── ANALYSIS_SUMMARY.json
├── VALIDATION_REPORT.json
├── *_SUMMARY.csv
├── *_REPRODUCTION_CHECK.csv
├── cache/verification/              # 仅必要的 Table 4 新恢复轨迹
├── figures/                        # PDF + PNG
│   └── source_data/                # 绘图源数据
├── scripts/
└── tests/
```

`RETENTION_METRIC_COMPARISON.csv` 是长表，每行对应一个事件、策略、校准臂和指标；`value` 为 recall，另保存分子、分母、事件后评分计数及原值复现差。`EVENT_ELIGIBILITY_REPORT.csv` 是事件级支持审计，不重复策略行。

`CALIBRATION_EXPERIMENT_RESULTS.csv` 每行是一个种子/配置；`NEIGHBOR_DISTANCE_AUDIT.csv` 每个查询—参考对一行，含完整排序、距离、来源、支持重叠和网格相位。

## 6. 复现核验

- Figure 2：161 个候选事件、69 个固定事件；644 项原 head/tail 核验最大绝对误差 1.11e-16。
- Table 3：190 个表示/流组合，原 recall 误差为 0；阈值、距离和污染在浮点误差内。
- Table 4：60 个必要策略/预算/流轨迹，360 项写入/污染字段最大误差 8.33e-17。
- 原 threshold-only：20 个种子，k=5 轨迹与阈值最大误差 4.44e-16，recall 误差为 0。
- 校准：760 个配置、145,920 条距离记录、20 个种子；严格时间分离配置全部通过支持不重叠断言。
- 严格评价：492 条事件—实验支持记录，无有效支持被填零；所有事件均有可评价指标，部分点级覆盖不足单独报告。
- 图表生成后已读取检查；`VALIDATION_REPORT.json` 保存最终机器核验，论文保护文件哈希与 `exp1_temporal_consistency/results/protected_manuscript_hashes.json` 对比。

## 7. 版本隔离与清理

历史论文、缓存和历史结果只读；本目录可以重复生成自身输出。`RUN_MANIFEST.csv` 保存运行入口、输入说明、输出行数/大小和 SHA-256。Python 测试生成的 `__pycache__` 不属于科学交付，可从最终目录删除，不影响复现。

## 8. 已知限制

- 真实初始化和 stride 仍沿用历史缓存协议，严格时间评价不解决标签条件初始化或已知序列长度问题。
- 大体积真实 latent 文件按现有缓存读取；复现归档保存标签/轨迹，但不替代这些表示文件。输入归档和本轮输出的哈希见清单。
- 新前瞻校准流使用更长基线以容纳 R32 和完全不重叠的查询支持；该实验与原固定轨迹对照分开解释。
