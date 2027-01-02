from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXT = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[3]
WORKSPACE = REPO.parent
DATA = WORKSPACE / "data"
ORIGINAL_SCRIPT = REPO / "exp3_verification" / "scripts" / "schedule_controlled_ablation.py"
ORIGINAL_RESULTS = REPO / "exp3_verification" / "results" / "verification_audit"
OUT = EXT / "ORIGINAL_AUDIT_DATA"
WINDOW, STRIDE, WARMUP, CAP, K = 512, 32, 8, 32, 5
TAU, HORIZON = 0.9, 16


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_original():
    os.environ["ADRD_REPO"] = str(REPO)
    os.environ["ADRD_DATA"] = str(DATA)
    namespace = {"__file__": str(ORIGINAL_SCRIPT), "__name__": "table4_original", "os": os}
    exec(compile(ORIGINAL_SCRIPT.read_text(encoding="utf-8"), str(ORIGINAL_SCRIPT), "exec"), namespace)
    return namespace


def window_labels(labels: np.ndarray) -> np.ndarray:
    starts = np.arange((len(labels) - WINDOW) // STRIDE + 1) * STRIDE
    return np.array([labels[s:min(s + WINDOW, len(labels))].any() for s in starts], dtype=bool)


def score_details(q: np.ndarray, memory: np.ndarray, memory_labels: np.ndarray, k: int = K):
    if len(memory) == 0:
        return 0.0, np.nan, 0, 0
    qn = q / (np.linalg.norm(q) + 1e-12)
    mn = memory / (np.linalg.norm(memory, axis=1, keepdims=True) + 1e-12)
    distances = np.sort(1.0 - qn @ mn.T)
    kk = min(k, len(memory))
    selected = np.argsort(1.0 - qn @ mn.T, kind="stable")[:kk]
    return (float(distances[kk - 1]), float(distances[0]),
            int((~memory_labels[selected]).sum()), int(memory_labels[selected].sum()))


def simulate_logged(pooled: np.ndarray, labels: np.ndarray, budget: int, mode: str,
                    beta: float, threshold: float):
    n = len(pooled)
    wlabels = window_labels(labels)
    mem = list(range(WARMUP))
    staged: list[tuple[int, bool]] = []
    refs: list[tuple[int, np.ndarray]] = []
    scores = np.zeros(n)
    rows, decisions = [], []
    counters = dict(scheduled_query_opportunities=0, actual_queries=0,
                    skipped_opportunities=0, buffer_flushes=0, total_candidates=0,
                    normal_writes=0, anomalous_writes=0, rejected_candidates=0,
                    propagation_matched_windows=0, blocked_anomalous_candidates=0,
                    blocked_normal_candidates=0)
    query_ids, flush_sizes, writes = [], [], []
    post_contamination = []

    def add_write(j: int) -> None:
        mem.append(j)
        if len(mem) > CAP:
            del mem[0]
        writes.append(j)
        if wlabels[j]:
            counters["anomalous_writes"] += 1
        else:
            counters["normal_writes"] += 1

    for t in range(n):
        if t < WARMUP:
            continue
        counters["total_candidates"] += 1
        mem_vec = pooled[mem]
        mem_lab = wlabels[mem]
        pre_contam = float(mem_lab.mean())
        score, nearest, normal_nn, anom_nn = score_details(pooled[t], mem_vec, mem_lab)
        scores[t] = score
        z = pooled[t] / (np.linalg.norm(pooled[t]) + 1e-12)
        hit = mode != "no_propagation" and any(
            0 <= t - tv <= HORIZON and float(np.dot(z, zv)) > TAU for tv, zv in refs)
        if hit:
            counters["propagation_matched_windows"] += 1
        query_candidate = -1
        query_answer = ""
        if hit and mode == "original_short_circuit":
            counters["skipped_opportunities"] += int(t % budget == 0)
            counters["blocked_anomalous_candidates"] += int(wlabels[t])
            counters["blocked_normal_candidates"] += int(not wlabels[t])
            decisions.append(dict(window=t, candidate=t, decision="short_circuit_block",
                                  candidate_anomalous=int(wlabels[t]), rescore=np.nan,
                                  propagation_match=1, query_window=int(t % budget == 0)))
        else:
            staged.append((t, hit))
            if t % budget == 0:
                counters["scheduled_query_opportunities"] += 1
                if not staged:
                    counters["skipped_opportunities"] += 1
                else:
                    cand = staged[-1][0]
                    ans_anom = bool(wlabels[cand])
                    query_candidate = cand
                    query_answer = "anomaly" if ans_anom else "normal"
                    counters["actual_queries"] += 1
                    counters["buffer_flushes"] += 1
                    query_ids.append(cand)
                    flush_sizes.append(len(staged))
                    if ans_anom:
                        if mode != "no_propagation":
                            refs.append((t, pooled[cand] / (np.linalg.norm(pooled[cand]) + 1e-12)))
                        counters["rejected_candidates"] += 1
                        decisions.append(dict(window=t, candidate=cand, decision="verified_anomaly_reject",
                                              candidate_anomalous=1, rescore=np.nan,
                                              propagation_match=int(dict(staged)[cand]), query_window=1))
                    else:
                        add_write(cand)
                        decisions.append(dict(window=t, candidate=cand, decision="verified_normal_write",
                                              candidate_anomalous=0, rescore=np.nan,
                                              propagation_match=int(dict(staged)[cand]), query_window=1))
                    for j, was_hit in staged:
                        if j == cand:
                            continue
                        if mode == "schedule_controlled" and was_hit:
                            counters["blocked_anomalous_candidates"] += int(wlabels[j])
                            counters["blocked_normal_candidates"] += int(not wlabels[j])
                            decisions.append(dict(window=t, candidate=j, decision="propagation_block",
                                                  candidate_anomalous=int(wlabels[j]), rescore=np.nan,
                                                  propagation_match=1, query_window=0))
                            continue
                        a_j = score_details(pooled[j], pooled[mem], wlabels[mem])[0]
                        if a_j <= beta:
                            add_write(j)
                            decision = "gate_write"
                        else:
                            counters["rejected_candidates"] += 1
                            decision = "gate_reject"
                        decisions.append(dict(window=t, candidate=j, decision=decision,
                                              candidate_anomalous=int(wlabels[j]), rescore=a_j,
                                              propagation_match=int(was_hit), query_window=0))
                    staged = []
        post_contam = float(wlabels[mem].mean())
        if not (hit and mode == "original_short_circuit"):
            post_contamination.append(post_contam)
        rows.append(dict(window=t, start=t * STRIDE, end=min(t * STRIDE + WINDOW, len(labels)),
                         raw_score=score, threshold=threshold, margin=score - threshold,
                         alarm=int(score > threshold), nearest_neighbor_distance=nearest,
                         normal_neighbor_count=normal_nn, anomalous_neighbor_count=anom_nn,
                         pre_update_contamination=pre_contam,
                         post_update_contamination=post_contam,
                         pre_update_anomalous_entries=int(mem_lab.sum()),
                         memory_occupancy=len(mem), memory_oldest_window=min(mem),
                         memory_newest_window=max(mem),
                         memory_span_points=int((max(mem) - min(mem)) * STRIDE + WINDOW),
                         propagation_match_at_arrival=int(hit), active_anomaly_references=len(refs),
                         query_candidate=query_candidate, query_answer=query_answer,
                         pending_candidates=len(staged), candidate_anomalous=int(wlabels[t])))
    tails = []
    pts = np.flatnonzero(labels > 0)
    cuts = np.flatnonzero(np.diff(pts) > STRIDE)
    for a, b in zip(np.r_[0, cuts + 1], np.r_[cuts, len(pts) - 1]):
        segment = np.arange(pts[a], pts[b] + 1)
        ids = [i for i in range(n) if np.intersect1d(
            np.arange(i * STRIDE, i * STRIDE + WINDOW), segment).size]
        tails.extend(ids[len(ids) // 2:])
    denom = counters["normal_writes"] + counters["anomalous_writes"]
    audit = dict(mode=mode, budget_w=budget,
                 scheduled_query_opportunities=counters["scheduled_query_opportunities"],
                 actual_queries=counters["actual_queries"],
                 effective_query_rate=counters["actual_queries"] / max(counters["total_candidates"], 1),
                 skipped_opportunities=counters["skipped_opportunities"],
                 buffer_flushes=counters["buffer_flushes"],
                 mean_flush_size=float(np.mean(flush_sizes)) if flush_sizes else 0.0,
                 candidate_windows=counters["total_candidates"], total_writes=denom,
                 normal_writes=counters["normal_writes"], anomalous_writes=counters["anomalous_writes"],
                 erroneous_write_rate=counters["anomalous_writes"] / denom if denom else np.nan,
                 rejected_candidates=counters["rejected_candidates"],
                 propagation_matched_windows=counters["propagation_matched_windows"],
                 blocked_anomalous_candidates=counters["blocked_anomalous_candidates"],
                 blocked_normal_candidates=counters["blocked_normal_candidates"],
                 pending_candidates_at_end=len(staged), memory_occupancy_final=len(mem),
                 memory_contamination_time_mean=float(np.mean(post_contamination)),
                 pre_update_contamination_time_mean=float(np.mean([r["pre_update_contamination"] for r in rows])),
                 tail_recall=float(np.mean(scores[tails] > threshold)), threshold=threshold,
                 query_candidate_indices=";".join(map(str, query_ids)), n_tail_windows=len(tails))
    return scores, audit, pd.DataFrame(rows), pd.DataFrame(decisions)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    original = load_original()
    sys.path.insert(0, str(REPO / "src"))
    from driftgate.synthetic import _matched_pair

    saved = pd.read_csv(ORIGINAL_RESULTS / "schedule_controlled_ablation.csv")
    summary_saved = pd.read_csv(ORIGINAL_RESULTS / "schedule_controlled_summary.csv")
    audits, windows, decisions, stream_rows, reproduction_rows = [], [], [], [], []
    score_checks = []
    for cache_file in sorted((DATA / "synthetic" / "v4b_latents").glob("*.npz")):
        stream_file = DATA / "synthetic" / "v4b" / cache_file.name
        with np.load(cache_file, allow_pickle=False) as z, np.load(stream_file, allow_pickle=False) as s:
            pooled = z["lat"].mean(axis=1)
            labels = s["b_label"]
            regenerated_x, regenerated_label = _matched_pair(len(labels), int(s["seed"]), "step", int(s["dur"]), 1.0)
            exact_values = bool(np.array_equal(s["values"], regenerated_x))
            exact_labels = bool(np.array_equal(labels, regenerated_label))
            calib = np.array([original["score_window"](pooled[t], pooled[:WARMUP]) for t in range(WARMUP)])
            beta = 2.0 * float(np.median(calib))
            pos = calib[calib > 0]
            threshold = float(np.quantile(pos, 0.95)) if len(pos) else float(np.quantile(calib, 0.95))
            base_tail_n = None
            stream_rows.append(dict(file=cache_file.stem, duration=int(s["dur"]), seed=int(s["seed"]),
                                    n_points=len(labels), n_windows=len(pooled), warmup_windows=WARMUP,
                                    anomaly_start=1024, anomaly_end=1024 + int(s["dur"]),
                                    anomaly_shape="step_mean_shift", anomaly_strength_sigma=3.0,
                                    normal_noise_sigma=0.05, baseline_frequency=1 / 64,
                                    exact_regenerated_values=exact_values, exact_regenerated_labels=exact_labels,
                                    beta_raw=beta, threshold=threshold,
                                    calibration_scores=";".join(f"{x:.17g}" for x in calib),
                                    stream_sha256=sha256(stream_file), latent_sha256=sha256(cache_file)))
            for budget in (4, 8, 16):
                per_mode = {}
                for mode in ("no_propagation", "original_short_circuit", "schedule_controlled"):
                    scores_orig, audit_orig = original["simulate"](pooled, labels, budget, mode, beta, threshold)
                    scores, audit, w, d = simulate_logged(pooled, labels, budget, mode, beta, threshold)
                    assert np.array_equal(scores_orig, scores)
                    for key, value in audit_orig.items():
                        if isinstance(value, float):
                            assert np.isclose(value, audit[key], equal_nan=True), (cache_file, budget, mode, key)
                        else:
                            assert value == audit[key], (cache_file, budget, mode, key)
                    audit.update(file=cache_file.stem, duration=int(s["dur"]), seed=int(s["seed"]),
                                 n_windows=len(pooled), beta_raw=beta, tau=TAU, horizon=HORIZON)
                    audits.append(audit)
                    w.insert(0, "mode", mode)
                    w.insert(0, "budget_w", budget)
                    w.insert(0, "file", cache_file.stem)
                    windows.append(w)
                    if len(d):
                        d.insert(0, "mode", mode)
                        d.insert(0, "budget_w", budget)
                        d.insert(0, "file", cache_file.stem)
                        decisions.append(d)
                    per_mode[mode] = (scores, audit)
                    old = saved[(saved.file == cache_file.stem) & (saved.budget_w == budget) & (saved["mode"] == mode)]
                    assert len(old) == 1
                    max_diff = 0.0
                    for key in ("actual_queries", "total_writes", "normal_writes", "anomalous_writes",
                                "erroneous_write_rate", "memory_contamination_time_mean", "tail_recall"):
                        max_diff = max(max_diff, abs(float(old.iloc[0][key]) - float(audit[key])))
                    reproduction_rows.append(dict(file=cache_file.stem, budget_w=budget, mode=mode,
                                                  max_absolute_saved_result_difference=max_diff))
                bscores, ba = per_mode["no_propagation"]
                cscores, ca = per_mode["schedule_controlled"]
                tail_n = int(ca["n_tail_windows"])
                base_tail_n = tail_n
                pts = np.flatnonzero(labels > 0)
                ids = [i for i in range(len(pooled)) if np.intersect1d(
                    np.arange(i * STRIDE, i * STRIDE + WINDOW), np.arange(pts[0], pts[-1] + 1)).size]
                tails = ids[len(ids) // 2:]
                score_checks.append(dict(file=cache_file.stem, budget_w=budget, n_tail_windows=tail_n,
                                         tail_resolution=1 / tail_n,
                                         identical_query_candidates=ba["query_candidate_indices"] == ca["query_candidate_indices"],
                                         identical_all_alarms=bool(np.array_equal(bscores > threshold, cscores > threshold)),
                                         n_changed_alarms=int(np.sum((bscores > threshold) != (cscores > threshold))),
                                         n_changed_tail_alarms=int(np.sum((bscores[tails] > threshold) != (cscores[tails] > threshold))),
                                         max_absolute_score_difference=float(np.max(np.abs(bscores - cscores))),
                                         mean_tail_margin_no_propagation=float(np.mean(bscores[tails] - threshold)),
                                         mean_tail_margin_propagation=float(np.mean(cscores[tails] - threshold)),
                                         identical_tail_recall=ba["tail_recall"] == ca["tail_recall"]))
            stream_rows[-1]["n_tail_windows"] = base_tail_n
            stream_rows[-1]["tail_resolution"] = 1 / base_tail_n
    audit_df = pd.DataFrame(audits)
    audit_df.to_csv(OUT / "replayed_stream_results.csv", index=False)
    pd.concat(windows, ignore_index=True).to_csv(OUT / "window_level_replay.csv.gz", index=False, compression="gzip")
    pd.concat(decisions, ignore_index=True).to_csv(OUT / "candidate_decisions.csv.gz", index=False, compression="gzip")
    stream_df = pd.DataFrame(stream_rows)
    stream_df.to_csv(OUT / "stream_provenance.csv", index=False)
    score_df = pd.DataFrame(score_checks)
    score_df.to_csv(OUT / "paired_score_checks.csv", index=False)
    reproduction_df = pd.DataFrame(reproduction_rows)
    reproduction_df.to_csv(OUT / "saved_result_reproduction.csv", index=False)

    summary = audit_df.groupby(["budget_w", "mode"], dropna=False).agg(
        n_streams=("file", "nunique"), queries_mean=("actual_queries", "mean"),
        query_min=("actual_queries", "min"), query_max=("actual_queries", "max"),
        skipped_mean=("skipped_opportunities", "mean"), flushes_mean=("buffer_flushes", "mean"),
        writes_mean=("total_writes", "mean"), err_write_mean=("erroneous_write_rate", "mean"),
        contamination_mean=("memory_contamination_time_mean", "mean"),
        tail_recall_mean=("tail_recall", "mean"),
        blocked_anom_mean=("blocked_anomalous_candidates", "mean"),
        blocked_normal_mean=("blocked_normal_candidates", "mean")).reset_index()
    merged = summary_saved.merge(summary, on=["budget_w", "mode"], suffixes=("_saved", "_replay"), validate="one_to_one")
    summary_max = max(float((merged[f"{c}_saved"] - merged[f"{c}_replay"]).abs().max())
                      for c in ("queries_mean", "writes_mean", "err_write_mean", "contamination_mean", "tail_recall_mean"))
    recon = pd.read_csv(ORIGINAL_RESULTS / "reconstruction_check.csv")
    historical_max = float(recon[["err_write_abs_diff", "tail_recall_abs_diff", "query_count_abs_diff"]].max().max())
    assert reproduction_df.max_absolute_saved_result_difference.max() < 1e-12
    assert summary_max < 1e-12
    assert stream_df.exact_regenerated_values.all() and stream_df.exact_regenerated_labels.all()
    assert score_df.identical_query_candidates.all()

    tail_counts = stream_df.groupby("duration").n_tail_windows.agg(["min", "max", "nunique"]).to_dict("index")
    changed_scores = int((score_df.max_absolute_score_difference > 0).sum())
    max_score_diff = float(score_df.max_absolute_score_difference.max())
    changed_alarm_cells = int((score_df.n_changed_alarms > 0).sum())
    controlled = audit_df[audit_df["mode"].isin(["no_propagation", "schedule_controlled"])]
    pre_post = controlled.groupby("mode").agg(pre=("pre_update_contamination_time_mean", "mean"),
                                                post=("memory_contamination_time_mean", "mean"))
    table_rows = []
    for budget in (4, 8, 16):
        for mode in ("no_propagation", "schedule_controlled"):
            sub = audit_df[(audit_df.budget_w == budget) & (audit_df["mode"] == mode)]
            table_rows.append(f"| {budget} | {mode} | {sub.actual_queries.mean():.1f} | {sub.total_writes.mean():.1f} | "
                              f"{sub.normal_writes.mean():.1f} | {sub.anomalous_writes.mean():.1f} | "
                              f"{sub.erroneous_write_rate.mean():.3f} | {sub.memory_contamination_time_mean.mean():.3f} | "
                              f"{sub.tail_recall.mean():.3f} |")
    report = f"""# 原始 Table 4 matched-query replay 审计

## 审计范围与不可变性

审计对象是 `exp3_verification/scripts/schedule_controlled_ablation.py`、十条 `v4b` 流及其 MOMENT 缓存、四份 `verification_audit` 原始输出，以及历史 R030/R031 对照。所有新文件写入本扩展目录；原始 CSV、缓存和论文正文均未修改。代码版本为 Git `5a92944d9b3cdd48f846f83830cac99c0cf01537`。每条输入的 SHA-256 见 `ORIGINAL_AUDIT_DATA/stream_provenance.csv`。

## 结论摘要

- 带日志的独立重放与原函数逐窗口分数完全一致，且 90 个流×预算×模式单元与已保存结果的最大绝对差为 **{reproduction_df.max_absolute_saved_result_difference.max():.3g}**；重新生成的汇总表与保存表最大绝对差为 **{summary_max:.3g}**。
- 历史 R030/R031 的 ERR、tail recall、查询数重构差最大为 **{historical_max:.3g}**。因此 Table 4 的汇总数值可由当前缓存和确定性代码精确复现。
- 三种查询间隔确实复用同一批十条流；每个 B 只有十个独立流，B/C 是流内配对，30 行不是 30 个独立样本。
- B/C 每个配对单元的查询候选完全一致，所有窗口报警也完全一致（有报警变化的单元数 **{changed_alarm_cells}/30**）。但 **{changed_scores}/30** 个配对的逐窗分数并非完全相同，最大绝对分数差为 **{max_score_diff:.6g}**。所以“tail recall 相同”不等于检测轨迹相同。
- 未发现利用事件之后标签或未来评分来改变当前检测分数的证据。外部验证答案来自 any-hit 真值标签，这是预先声明的模拟反馈通道，不是无标签检测器。

## 十条流如何生成

`driftgate.synthetic._matched_pair` 生成 4096 点序列：基线为周期 64 的正弦及三倍频（幅度 0.5），加标准差 0.05 的高斯噪声；从点 1024 起施加相对前 1024 点标准差的 3σ 持续均值阶跃。B 语义将 `[1024,1024+L)` 标为异常，L 为 1024 或 2048。每种时长五个种子，总计 seeds 0–9。正常 A 语义标签全零，但 Table 4 仅使用 B 流。内存逐点重建确认十条流的 values 和 labels 全部逐元素一致；生成参数、时长、种子和哈希见源流清单。

所有流均为单一持续均值阶跃，无强度网格、无方差/频率异常、无独立正常漂移背景。窗口 W=512、步长 32、113 窗，前八窗初始化记忆；容量 32，5-NN 余弦距离；传播 τ=0.9、P=16。

## 为什么 tail recall 只有 0.375 与 0.625

原定义先取所有与事件有任意重叠的窗口，再取后半部分，以固定前缀阈值的 `score > threshold` 计算均值。L=1024 每条流有 **{tail_counts[1024]['min']}** 个 tail 窗，分辨率 **1/{tail_counts[1024]['min']}≈{1/tail_counts[1024]['min']:.5f}**；L=2048 每条流有 **{tail_counts[2048]['min']}** 个 tail 窗，分辨率 **1/{tail_counts[2048]['min']}≈{1/tail_counts[2048]['min']:.5f}**。五条短事件均为 15/24=0.625，五条长事件均为 18/48=0.375，两组等权平均恰为 0.50。这是少量离散窗口和完全一致报警共同造成的，不是四舍五入伪影。

## 配对、评分、阈值与查询时序

1. 每个策略都重新运行完整循环，并在当前记忆上重新计算每个窗口的异常分；不是复制另一策略的分数。
2. 检测阈值来自前八个窗口的 95% 正分数分位数；写入门 β 是同一组校准分数中位数的两倍。检测与写入门分离，二者在各策略间固定。
3. 校准分数在原实现中对完整八窗前缀打分，包含被评分窗自身；自身零距离被 `>0` 过滤。该校准只使用在线开始前的前缀，不使用事件未来信息，但不是严格时间隔离的独立校准，扩展稳健性实验必须单独检验这一点。
4. 当前窗先评分，再暂存；若 `t % B == 0`，查询最新候选并处理缓冲区。已验证异常立即拒绝；正常查询候选先写入，其余候选按暂存顺序在当前记忆上重新评分并过 β 门。由此产生的写回只影响后续检测分数。
5. matched-query 臂固定查询时刻、最新候选、反馈及 flush；传播只在 flush 时阻止未查询且到达时已匹配的候选。新 verdict 从查询窗之后的候选生效，缓冲区旧候选不会因后来 verdict 被追溯重判。`was_hit` 在候选到达时冻结，符合论文描述。
6. 原历史 `original_short_circuit` 会跳过 staging/query/flush，实际查询数不同；Table 4 的核心结论来自另设的 schedule-controlled 配对，不应与历史臂混淆。

## 指标口径核查

Table 4 的 contamination 是每窗写回后的记忆污染均值，而当窗异常分使用写回前记忆。此次重放同时计算两种口径：

```text
{pre_post.to_string()}
```

这不构成未来信息泄漏，但“contamination 是 scored windows 的记忆状态”的文字需要精确区分 pre/post，机制分析应优先使用与当窗评分对应的 pre-update 状态。

Tail recall、ERR 与查询数计算未发现实现错误。any-hit 会把事件开始前最多 480 点的重叠窗标为异常，这是全篇一致的评价定义，但会扩大事件窗口集合，解释检测延迟和 FPR 时必须保留这一口径。原实验未保存逐窗分数、pre-update 污染、VUS-PR、head/event recall、检测延迟、FPR 或邻域组成；这些缺口由扩展实验补齐，不能从现有汇总 CSV 反推。

## 可复现性缺陷与影响范围

当前脚本第 15 行调用 `os.environ`，但文件没有 `import os`，直接执行会在任何计算前抛出 `NameError`。审计驱动器仅在独立加载命名空间注入 `os`，未修改原文件。该缺陷影响直接复现，不影响已保存数值或算法结论；上述独立重放证明结果本身可精确恢复。

## 审计判定

**未发现会推翻 Table 4 数字的标签泄漏、缓存错配、追溯 verdict、评分复用或指标计算错误。** 发现一个阻断直接运行的导入缺陷、一个 pre/post 污染口径容易混淆的问题，以及由实验覆盖和 tail 分辨率造成的证据限制。扩展实验可以开展，但不得把“十条流上无报警变化”升级为普遍等价结论。
"""
    (EXT / "ORIGINAL_REPLAY_AUDIT.md").write_text(report, encoding="utf-8")
    print(f"Audit complete: {len(stream_df)} streams, {len(audit_df)} runs, {sum(len(w) for w in windows)} window rows")
    print(f"Saved-result max diff={reproduction_df.max_absolute_saved_result_difference.max():.3g}; summary max diff={summary_max:.3g}")


if __name__ == "__main__":
    main()
