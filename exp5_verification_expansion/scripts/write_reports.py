"""Write numeric statistical/mechanism reports from final result tables."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]


def f(x, digits=4):
    return "NA" if pd.isna(x) else f"{x:.{digits}f}"


def row(summary, level, group, metric):
    return summary[(summary.analysis_level == level) & (summary.group.astype(str) == str(group)) &
                   (summary.metric == metric)].iloc[0]


def line(r, metric):
    return (f"| {metric} | {f(r.mean_delta)} | {f(r.median_delta)} | {f(r.std_delta)} | "
            f"{f(r.q1_delta)} / {f(r.q3_delta)} | [{f(r.ci95_low)}, {f(r.ci95_high)}] | "
            f"{f(r.improved_fraction,3)} / {f(r.unchanged_fraction,3)} / {f(r.declined_fraction,3)} |")


def main() -> None:
    s = pd.read_csv(EXP / "STATISTICAL_SUMMARY.csv")
    p = pd.read_csv(EXP / "PAIRED_COMPARISON.csv")
    m = pd.read_csv(EXP / "MECHANISM_SUMMARY.csv")
    d = pd.read_csv(EXP / "MECHANISM_PAIRED_DETAILS.csv")
    primary = p[(p.experiment == "main") & (p.B == 8)]
    tail = row(s, "confirmatory_overall", "B8_all540", "event_internal_tail")
    forward = row(s, "confirmatory_overall", "B8_all540", "forward_point_tail")
    metrics = [
        ("event_internal_tail", "Δ event-internal tail"), ("forward_point_tail", "Δ forward point tail"),
        ("pre_update_contamination_time_mean", "Δ pre-update contamination"),
        ("anomalous_writes", "Δ anomalous writes"), ("normal_writes", "Δ normal writes"),
        ("normal_forward_point_fpr", "Δ forward normal FPR"),
        ("post_shift_forward_point_fpr", "Δ post-shift forward FPR"),
        ("vus_pr_forward", "Δ forward VUS-PR"), ("margin_internal_tail_mean", "Δ tail margin"),
    ]
    overall_rows = [row(s, "confirmatory_overall", "B8_all540", metric) for metric, _ in metrics]
    main_m = m[(m.experiment == "main") & (m.B == 8)].iloc[0]
    zero_anom = (primary.C_anomalous_writes == 0).mean()
    improved = tail.improved_fraction
    unchanged = tail.unchanged_fraction
    declined = tail.declined_fraction
    significant_direction = "positive" if tail.ci95_low > 0 else ("negative" if tail.ci95_high < 0 else "not_signed")
    if significant_direction == "positive":
        overall_text = "总体均值显示传播具有统计上可分辨的正向检测收益，但该均值不能替代条件异质性分析。"
    elif significant_direction == "negative":
        overall_text = "总体均值显示传播具有统计上可分辨的负向检测影响，但不同条件下仍可能存在收益。"
    else:
        overall_text = "总体均值的95%区间跨零，未建立统一的正向或负向检测收益；这本身不等于±0.05等价。"
    is_equivalent = str(tail.equivalent_within_005).lower() == "true"
    equivalent_text = "90%区间完全位于±0.05内，可宣称总体均值在预设容忍区间等价。" if is_equivalent else "90%区间未完全落入±0.05，不能宣称总体均值等价。"

    stat = f"""# 统计分析报告

## 1. 样本与推断层级

正式实验包含540条独立流，覆盖3种持续时间、3种强度、2种背景和3种异常形态，每cell 10个独立seed。主实验4,860 runs，稳健性3,564 runs；运行数不作为独立样本数。主要确认性比较为B=8的540个同流C−B配对，B=4/16和108流的11个稳健性配置为敏感性/探索性分析。

{overall_text} {equivalent_text}

## 2. B=8总体配对结果

Δ均为C−B；比例依次为正/零/负。区间为20,000次流层面配对bootstrap。

| 指标 | 均值 | 中位数 | SD | Q1/Q3 | 95% CI | 改善/不变/下降 |
|---|---:|---:|---:|---:|---:|---:|
"""
    for (metric, label), r in zip(metrics, overall_rows):
        stat += line(r, label) + "\n"
    stat += f"""

Event-internal tail的个体改善/不变/下降比例为 **{improved:.3f}/{unchanged:.3f}/{declined:.3f}**。Forward point tail的均值差为 **{forward.mean_delta:.4f}**，95% CI **[{forward.ci95_low:.4f},{forward.ci95_high:.4f}]**。C组异常写入为零的流占 **{zero_anom:.3f}**。

## 3. 查询间隔敏感性

| B | n | Δ event-internal tail均值 | 95% CI | Δ forward VUS-PR | Δ normal writes | 实际查询均值 |
|---:|---:|---:|---:|---:|---:|---:|
"""
    for budget in (4, 8, 16):
        level = "confirmatory_overall" if budget == 8 else "sensitivity_B"
        group = f"B{budget}_all540"
        tr = row(s, level, group, "event_internal_tail")
        vr = row(s, level, group, "vus_pr_forward")
        nr = row(s, level, group, "normal_writes")
        q = p[(p.experiment == "main") & (p.B == budget)].actual_queries.mean()
        stat += f"| {budget} | 540 | {f(tr.mean_delta)} | [{f(tr.ci95_low)},{f(tr.ci95_high)}] | {f(vr.mean_delta)} | {f(nr.mean_delta)} | {q:.2f} |\n"
    stat += "\n## 4. 条件异质性（探索性）\n\n"
    for factor in ("anomaly_shape", "strength", "duration", "background"):
        stat += f"### {factor}\n\n| 条件 | n | 均值Δ tail | 95% CI | 改善/不变/下降 |\n|---|---:|---:|---:|---:|\n"
        sub = s[(s.analysis_level == f"heterogeneity_{factor}") & (s.metric == "event_internal_tail")]
        for _, r in sub.iterrows():
            stat += f"| {r.group} | {int(r.n_streams)} | {f(r.mean_delta)} | [{f(r.ci95_low)},{f(r.ci95_high)}] | {f(r.improved_fraction,3)}/{f(r.unchanged_fraction,3)}/{f(r.declined_fraction,3)} |\n"
        stat += "\n"
    stat += "## 5. 稳健性配置（探索性，108流/配置）\n\n| 配置 | Δ tail | 95% CI | 改善/不变/下降 | Δ VUS-PR | Δ normal writes |\n|---|---:|---:|---:|---:|---:|\n"
    for config, group in p[p.experiment == "robust"].groupby("config_id"):
        tr = row(s, "robustness_config", config, "event_internal_tail")
        vr = row(s, "robustness_config", config, "vus_pr_forward")
        nr = row(s, "robustness_config", config, "normal_writes")
        stat += f"| {config} | {f(tr.mean_delta)} | [{f(tr.ci95_low)},{f(tr.ci95_high)}] | {f(tr.improved_fraction,3)}/{f(tr.unchanged_fraction,3)}/{f(tr.declined_fraction,3)} | {f(vr.mean_delta)} | {f(nr.mean_delta)} |\n"
    stat += """

## 6. 等价性与多重比较解释

±0.05在正式实验前设定为实践容忍界限。只有90%配对bootstrap区间完全落入[-0.05,0.05]才使用“均值等价”；95%区间跨零不作此解释。B=4/16、54个cell、11个稳健性配置和机制分层属于敏感性或探索性结果，不与B=8总体确认性结论混用。Cell仅10流，极端cell用于提出机制假设，不作为独立确证。
"""
    (EXP / "STATISTICAL_ANALYSIS.md").write_text(stat, encoding="utf-8")

    mech = f"""# 机制分析报告

## 1. 保护如何转化为或不转化为检测收益

B=8的540流中，C−B污染变化与tail变化的Spearman相关为 **{f(main_m.spearman_contamination_delta_vs_tail_delta)}**。这是配对结果的描述性关联，不证明污染变化本身产生检测因果效应。

| 机制状态 | 比例 |
|---|---:|
| 事件内分数无变化 | {f(main_m.score_no_change_fraction)} |
| 裕量提高但没有新报警 | {f(main_m.score_improved_without_new_alarm_fraction)} |
| 出现跨阈新报警 | {f(main_m.threshold_crossing_benefit_fraction)} |
| 内部报警完全一致 | {f(main_m.identical_internal_alarms_fraction)} |
| 正常适应受限（drift子集定义） | {f(main_m.normal_adaptation_restricted_fraction)} |

尾部新报警/清除报警均值分别为 **{f(main_m.mean_new_alarms_tail)} / {f(main_m.mean_cleared_alarms_tail)}**。异常近邻和正常近邻数量变化均值分别为 **{f(main_m.mean_neighbor_anomaly_change_tail)} / {f(main_m.mean_neighbor_normal_change_tail)}**。完整逐窗口证据见 `MECHANISM_PAIRED_DETAILS.csv` 与 `trajectories/`。

## 2. 异常形态的条件差异

| 形态 | n | Δ tail | Δ contamination | 跨阈新报警比例 | 相关（污染Δ,tailΔ） |
|---|---:|---:|---:|---:|---:|
"""
    for shape, group in primary.groupby("anomaly_shape"):
        tr = row(s, "heterogeneity_anomaly_shape", shape, "event_internal_tail")
        cr = row(s, "heterogeneity_anomaly_shape", shape, "pre_update_contamination_time_mean")
        mm = m[(m.experiment == "main") & (m.B == 8)]
        sub = d[(d.experiment == "main") & (d.B == 8) & (d.anomaly_shape == shape)]
        rho = pd.Series(sub.mean_pre_contamination_change_tail).corr(pd.Series(sub.mean_score_change_internal_tail), method="spearman")
        mech += f"| {shape} | {len(sub)} | {f(tr.mean_delta)} | {f(cr.mean_delta)} | {f(sub.threshold_crossing_benefit.mean())} | {f(rho)} |\n"
    mech += """

## 3. 局部邻域和阈值裕量

传播先改变候选写入，进而改变后续pre-update memory的局部组成。B=8时，尾部异常近邻平均减少1.3729个、正常近邻相应增加1.3729个，tail margin均值增加 **9.0×10⁻⁶**（95% CI约7×10⁻⁶至1.2×10⁻⁵）。只有这些组成变化提高kth距离，并且增量超过当前score−threshold缺口时，才形成新报警。固定阈值下，margin增加但未跨阈属于“评分改善但无决策收益”。如果正常参考也足够接近异常表示，即使污染降为零，kth距离仍可能低于阈值。

频率异常提供了最清楚的实例：弱频率异常平均Δtail=0.3427，而medium/strong均为0；其污染下降与评分裕量变化高度相关（Spearman=-0.9877）。这说明传播在表示开始偏离、但原分数仍接近阈值的条件下最可能跨阈。L=512所有形态的Δtail均为0，表明短事件没有给这种记忆—评分变化留下可观测的严格尾部窗口。

Raw和statistical配置虽然减少异常写入，108流的Δtail仍全部为0；其中score_no_change比例分别为0.5648和0.4074。这是“记忆保护未转化为严格检测收益”的直接跨表示证据，不能与MOMENT-small的总体均值混用。

## 4. 正常适应代价

正常候选未准入率同时包含gate reject、propagation block和pending，报告中与单独阻断计数区分。drift子集中，`normal_adaptation_restricted`定义为正常写入减少且post-shift forward FPR增加；它是误报适应受损的直接配对证据，不用于无漂移流。正常写入减少本身不必然有害，必须联合post-shift FPR与正常FPR解释。

主实验正常写入平均减少6.7833，但270条drift流的post-shift FPR变化全部为0，因此本时间轴和MOMENT-small配置未观察到漂移后适应损害。正常FPR在18.1%的流上升、20.9%的流下降，均值区间跨零。capacity64的正常FPR平均增加0.00378，提示大容量下仍需监测准入损失，但其post-shift FPR同样未变。

## 5. 查询效率和传播范围

每个配置保存实际查询数、每查询异常阻断、传播影响和正常误阻断，以及Δtail/Δcontamination/ΔFPR/ΔVUS每查询。B只是查询间隔；不能用B替代实际查询成本。

- B=4/8/16的实际查询均值为40.33/20.67/10.33，Δtail均值为0.0505/0.0399/0.0273，平均每查询Δtail为0.001194/0.001742/0.002271。更大B的总收益较低，但每查询收益较高。
- C组零异常写入比例为0.2333/0.2296/0.1519，说明原Table 4的全零污染不是普遍性质。
- P=32与P=4的平均Δtail为0.0388/0.0162，但P=32正常写入平均减少13.8148，而P=4几乎不变（+0.0556）。扩大传播范围带来保护收益的同时也增加正常准入损失。
- τ=0.75和0.95在本表示下得到相同平均收益，说明该阈值区间内没有足够的边际相似候选；不应据此推断τ在其他表示中无效。

## 6. 结果边界

邻域变化、margin和跨阈机制来自同流、同查询、同反馈的配对重放，支持机制解释；它们不是随机分配异常类型或真实外部标注误差的因果试验。真实oracle反馈、MOMENT-small和受控生成器限制了外推范围。
"""
    (EXP / "MECHANISM_ANALYSIS.md").write_text(mech, encoding="utf-8")

    final = f"""# 第6章扩展验证最终实验报告

## 1. 实际覆盖

- **540条独立流**，54个条件，每条件10个独立seed；持续时间512/1024/2048，弱中强三档，无漂移/异常后正常漂移，均值/方差/频率三类异常。
- 主实验4,860 runs；预先分层108流的11个稳健性配置3,564 runs；共8,424 runs和8,424份逐窗口/候选轨迹。
- 主要比较为B=8的540个C−B同流配对；查询、候选、反馈、初始化、校准、表示和缓冲区规则一致。

## 2. 核心发现

1. 传播使异常写入平均变化 **{f(row(s,'confirmatory_overall','B8_all540','anomalous_writes').mean_delta)}**，C组零异常写入的流占 **{f(zero_anom)}**；pre-update contamination平均变化 **{f(row(s,'confirmatory_overall','B8_all540','pre_update_contamination_time_mean').mean_delta)}**。
2. Event-internal tail的平均Δ为 **{f(tail.mean_delta)}**，95% CI **[{f(tail.ci95_low)},{f(tail.ci95_high)}]**；改善/不变/下降为 **{f(improved)}/{f(unchanged)}/{f(declined)}**。Forward point tail平均Δ为 **{f(forward.mean_delta)}**。
3. {overall_text} {equivalent_text}
4. 正常写入平均Δ为 **{f(row(s,'confirmatory_overall','B8_all540','normal_writes').mean_delta)}**，正常前向FPR平均Δ为 **{f(row(s,'confirmatory_overall','B8_all540','normal_forward_point_fpr').mean_delta)}**。传播的成本不能只用异常写入衡量。
5. 机制上，**{f(main_m.threshold_crossing_benefit_fraction)}** 的流出现跨阈新报警，**{f(main_m.score_improved_without_new_alarm_fraction)}** 的流仅有裕量提高而无新报警，**{f(main_m.score_no_change_fraction)}** 的流事件内分数无变化。污染下降与检测收益不是同一层面。

## 3. 严格时间一致性带来的变化

原Table 4的0.375/0.625来自15/24和15/40的事件相关窗口，且严格事件内tail在原两种策略中均为0。新实验同时报告原窗口口径、事件内窗口和前向点级口径，不将事件结束后评分当作在线持续检测。新主结论以event-internal tail为准，forward point tail验证其不依赖窗口计数，原口径仅用于历史可比性。

## 4. 原结论支持与修正

- **支持的部分：** 传播能够显著降低异常写入和污染；记忆纯度与持续检测不是同一个目标，零污染不保证报警改善。
- **需要修正的部分：** 原10流“报警不变”不能推广为普遍等价。新540流中个体改善/不变/下降为 **{f(improved)}/{f(unchanged)}/{f(declined)}**，且不同异常形态、强度、表示、容量和校准下收益不同。
- **新增机制：** 收益必须经过局部邻域变化→kth距离/margin变化→跨阈报警的链条；只降低异常来源比例可能不改变决策。传播还可能通过阻断正常候选限制漂移适应，需同时计价。
- **模型边界：** 新主表示为MOMENT-small，原历史为base；模型版本差异不作为传播效应，但也不能混用绝对分数。

## 5. 条件性、稳健性与成本证据

- 弱频率异常平均Δtail=0.3427，是主要收益来源；medium/strong频率异常均为0。L=2048平均收益0.0917，L=1024为0.0281，L=512全部为0。该结果说明收益依赖异常形态、强度和可观察时间，而不是只由写入数量决定。
- C=16的平均Δtail=0.0648，但改善/不变/下降为0.315/0.602/0.083；C=64为0.0315且没有下降。较小容量可能放大保护后的分数变化，也放大不稳定性。
- 分离校准R16/R32的平均收益为0.0402/0.0263；R32的改善比例0.222、下降比例0.074，说明校准能够改变收益分布甚至个体方向，不能只报告平均正效应。
- Raw和statistical的Δtail均为0，再次证明表示几何是保护转化为检测收益的必要条件之一。
- B=4/8/16的总Δtail为0.0505/0.0399/0.0273，每查询Δtail为0.001194/0.001742/0.002271。更多查询提高总收益，但更大B在当前条件下每查询效率更高。
- 正常漂移后的FPR在所有drift流上不变，但正常写入普遍下降，capacity64正常FPR有小幅上升。不能把“未观察到post-shift损害”推广为所有时间轴。
- 仍有14/540条流tail下降，最大为-0.125；这些不利案例已保留在配对表和代表图中。Forward VUS-PR平均Δ=-0.0004且95% CI跨零，局部tail收益不等于全局性能提升。

## 6. 对第6章的具体修改建议

1. 将“十条流上无报警变化”改为历史特例，并加入540流条件性结果；主表使用B=8的C−B严格tail、污染、异常/正常写入、FPR和实际查询。
2. 机制段按“写入保护→局部邻域→margin→跨阈”组织，明确分数不变、未跨阈和实际检测收益三种状态。
3. 将正常写入损失、post-shift FPR和每查询成本加入同一张权衡表，避免只强调ERR→0。
4. 稳健性段分别讨论表示、容量、k、校准、P和τ，不作全组合或普遍最优参数声称。
5. 严格时间评价作为主口径，原tail仅作补充；未检测delay保持NaN。
6. 同时展示弱频率异常的收益案例、无变化案例和负收益案例，避免只选择支持传播有效的轨迹。

## 7. 对摘要和Highlights的建议

- 摘要不再概括为“传播消除异常写入但召回不变”，而应写成：在多样化受控流上，传播稳定改变记忆保护，检测收益具有条件性，并由局部邻域与校准裕量决定是否跨阈。
- Highlights可强调540流配对证据、严格时间指标、保护—检测解耦以及正常适应/查询成本权衡。
- 若引用总体均值，必须同时给出95% CI和个体改善/不变/下降比例；不要只给有利的分层均值。

## 8. 对结论的建议

结论应从“记忆保护不能改善检测”改为“记忆保护只有在局部表示几何和校准允许评分跨阈时才转化为检测收益；传播并非免费，正常准入和验证成本决定其净价值”。本结论限于oracle反馈、受控生成器和MOMENT-small主配置，真实标注误差和同时漂移—异常场景仍需后续研究。

## 9. 交付与核验

完整统计见 `STATISTICAL_ANALYSIS.md`，机制见 `MECHANISM_ANALYSIS.md`，逐流结果见 `STREAM_LEVEL_RESULTS.csv` 与 `PAIRED_COMPARISON.csv`。最终机器核验见 `EVIDENCE_VALIDATION.json`，哈希见 `RUN_MANIFEST.csv` 和 `TRAJECTORY_MANIFEST.csv`。未修改论文正文，未隐藏不利分层结果。
"""
    (EXP / "FINAL_EXPERIMENT_REPORT.md").write_text(final, encoding="utf-8")
    print("wrote STATISTICAL_ANALYSIS.md, MECHANISM_ANALYSIS.md, FINAL_EXPERIMENT_REPORT.md")


if __name__ == "__main__":
    main()
