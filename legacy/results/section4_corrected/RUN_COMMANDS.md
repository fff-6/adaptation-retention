# Section 4 Correction — Run Commands & Reproducibility

环境：Anaconda Python（numpy 2.3.5, scipy 1.16.2, pandas 2.3.3），Windows 11，32 逻辑核。
不训练模型、不跑 encoder；分数全部由缓存 latents（data/tsbadu_latents，350 npz）重建。

## 代码修正

- 修正函数（新增，原函数未动）：
  `src/driftgate/latents.py::windows_to_pointwise_causal_hold`（diff 见 CORRECTION_REPORT.md §2）。
- raw 对齐修正在新脚本内实现（`s4c_recompute.raw_corrected`），不改动 `m4_p0_audit2.py`。

## 单元测试

`python -I scripts/section4_corrected/s4c_unit_tests.py`
→ refine-logs/section4_corrected/MAPPING_UNIT_TESTS.md（22 项全 PASS；含因果属性对照）

## 定向重算

冒烟（1 条未受影响 + 1 条受影响）：
`python -I scripts/section4_corrected/s4c_recompute.py --stems "001_NAB_id_1_Facility_tr_1007_1st_2014,846_OPPORTUNITY_id_5_HumanActivity_tr_2085_1st_2185" --workers 2`

主运行（350 条，长序列优先，8 workers，断点续跑）：
`python -I scripts/section4_corrected/s4c_recompute.py --workers 8 > refine-logs/section4_corrected/s4c_run.log 2>&1`
→ corrected_results.jsonl（变化单元存修正 VUS+逐事件；未变化单元=None 回退 R042 CSV）

裁剪口径（变化单元，独立文件，主运行完成后）：
`python -I scripts/section4_corrected/s4c_recompute.py --crop-only --workers 8`
→ corrected_crop_results.jsonl

## 聚合

`python -I scripts/section4_corrected/s4c_aggregate.py`
→ CORRECTED_BENCHMARK_RESULTS.csv / CORRECTED_PER_SERIES_RESULTS.csv / CORRECTED_RANKINGS.csv / CORRECTED_STRIDE_CORRELATION.csv

`python -I scripts/section4_corrected/s4c_events.py`
→ CORRECTED_EVENT_STATISTICS.csv（变化单元的逐事件记录替换 + 全量重聚合）

## 口径

- inflation = (mean_retro − mean_fwd)/mean_fwd ×100%，基于未舍入 macro mean。
- 未变化单元（逐位验证修正分数与原分数一致）直接复用 R042 CSV。
- Wilcoxon 为配对双侧；win rate = 修正值>原值 的序列占比（分母 350）。
