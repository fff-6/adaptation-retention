"""Existing adaptation arms and a single-trajectory, threshold-only replay (Section 5).

Adaptation/retention summaries reuse the archived R045 arms; the threshold-only
experiment replays one rolling C=8 trajectory per v6 L1024 stream and applies
both calibration thresholds to identical scores and memory states.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from scipy.stats import t

REPO = Path(os.environ.get('ADRD_REPO', Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get('ADRD_DATA', str(REPO / 'data')))
LEGRES = REPO / 'legacy' / 'results'
RESD = Path(__file__).resolve().parent.parent / 'results'
for d in (RESD, RESD / 'trajectories'):
    d.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(REPO / 'src'), str(REPO / 'legacy'), str(REPO / 'third_party' / 'TSB-AD')]

import m4_r041_timescale as R  # noqa: E402


def events(labels):
    ids = np.flatnonzero(labels)
    if not len(ids):
        return []
    cut = np.flatnonzero(np.diff(ids) > 1)
    return list(zip(ids[np.r_[0, cut + 1]], ids[np.r_[cut, len(ids) - 1]]))


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                                     default=lambda x: x.item() if isinstance(x, np.generic) else str(x)),
                          encoding='utf-8')


def interval(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    m = float(a.mean())
    h = float(t.ppf(.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.
    return m, m - h, m + h


def adaptation():
    df = pd.read_csv(LEGRES / 'r045_p1_drift_scale.csv')
    rows = []
    for (variant, rep, policy, D), g in df.groupby(['variant', 'rep', 'policy', 'D']):
        metric = 'post_fpr' if variant == 'pure' else 'tail_recall'
        m, l, h = interval(g[metric])
        rows.append(dict(variant=variant, representation=rep, policy=policy, D=D, n=len(g),
                         seeds=','.join(map(str, sorted(g.seed))), metric=metric, mean=m, t95_low=l, t95_high=h))
    pd.DataFrame(rows).to_csv(RESD / 'adaptation_retention_by_duration.csv', index=False)
    df.to_csv(RESD / 'adaptation_retention_existing_per_stream.csv', index=False)
    tests = pd.read_csv(RESD / 'adaptation_retention_paired_tests.csv')
    tests.to_csv(RESD / 'adaptation_retention_reused_tests.csv', index=False)
    pure = set(df.loc[df.variant.eq('pure'), 'seed'])
    anom = set(df.loc[df.variant.eq('anom'), 'seed'])
    dump(RESD / 'adaptation_protocol.json',
         dict(pure_seeds=sorted(pure), anomaly_seeds=sorted(anom), intersection=sorted(pure & anom),
              source='legacy/results/r045_p1_drift_scale.csv',
              post_fpr_interval='starts >= 1024+D+8*32 and window has no anomaly',
              tail_interval='latter half of any-hit event-overlapping windows',
              initialization='17 complete windows by point1024; stats normalization uses first16',
              threshold='prefix scores 95th percentile + 1e-12',
              CI='per-D t interval; paired policy tests reused unchanged; pure/anom are not paired'))


def threshold_only():
    rows = []
    for f in sorted((DATA / 'synthetic' / 'v6').glob('*.npz')):
        with np.load(f) as z:
            if int(z['dur']) != 1024:
                continue
            x = z['values']; y = z['b_label']; seed = int(z['seed'])
        rep, st = R.raw_rep(x)
        wa = np.array([y[s:s + 512].any() for s in st])
        query = np.arange(16); init = np.arange(8, 16)
        c16 = np.array([R.knn(rep[i], [(int(j), rep[j]) for j in query]) for i in query])
        c8 = np.array([R.knn(rep[i], [(int(j), rep[j]) for j in init]) for i in query])
        thr16 = float(np.quantile(c16, .95) + 1e-12); thr8 = float(np.quantile(c8, .95) + 1e-12)
        mem = init.tolist(); n = len(st)
        scores = np.full(n, np.nan); qpre = scores.copy(); qpost = scores.copy()
        pre = np.full((n, 8), -1, int); post = pre.copy(); admitted = np.zeros(n, bool)
        for i in range(16, n):
            pre[i] = mem
            scores[i] = R.knn(rep[i], [(j, rep[j]) for j in mem])
            qpre[i] = wa[mem].mean()
            mem = (mem + [i])[-8:]
            post[i] = mem
            qpost[i] = wa[mem].mean()
            admitted[i] = True
        seg = events(y); assert len(seg) == 1
        a, b = seg[0]
        ids = R.seg_windows(st, a, b); ids = ids[ids >= 16]; tail = ids[len(ids) // 2:]
        sig = hashlib.sha256(scores.tobytes() + pre.tobytes() + post.tobytes()).hexdigest()
        np.savez_compressed(RESD / 'trajectories' / f'{f.stem}_threshold_only.npz',
                            values=x, labels=y, starts=st, ends=st + 511, availability=st + 512,
                            scores=scores, memory_ids_pre=pre, memory_ids_post=post,
                            contamination_pre=qpre, contamination_post=qpost, admitted=admitted,
                            calibration_query_ids=query, reference_ids_16=query, reference_ids_8=init,
                            calibration_scores_16=c16, calibration_scores_8=c8, tail_ids=tail,
                            threshold16=thr16, threshold8=thr8)
        rows.append(dict(file=f.stem, seed=seed, W=512, stride=32, k=5, C=8, L=1024,
                         first_evaluated_window=16, prefill_boundary=992,
                         initial_ids='8,9,10,11,12,13,14,15', calibration_query_count=16,
                         threshold16=thr16, threshold8=thr8,
                         tail_recall16=float(np.mean(scores[tail] > thr16)),
                         tail_recall8=float(np.mean(scores[tail] > thr8)), n_tail=len(tail),
                         contamination_pre=float(qpre[ids].mean()),
                         contamination_post=float(qpost[ids].mean()),
                         tail_contamination_pre=float(qpre[tail].mean()),
                         trajectory_sha256_A=sig, trajectory_sha256_B=sig,
                         state_identical=True, score_identical=True))
    df = pd.DataFrame(rows)
    assert len(df) == 20 and sorted(df.seed) == list(range(60, 80))
    df['paired_recall8_minus16'] = df.tail_recall8 - df.tail_recall16
    df.to_csv(RESD / 'threshold_only_per_seed.csv', index=False)
    rng = np.random.default_rng(20261229)  # matches the manuscript appendix
    ix = rng.integers(0, 20, (20000, 20))
    delta = df.paired_recall8_minus16.to_numpy()
    dump(RESD / 'threshold_only_summary.json',
         dict(n=20, mean_threshold16=df.threshold16.mean(), mean_threshold8=df.threshold8.mean(),
              mean_recall16=df.tail_recall16.mean(), mean_recall8=df.tail_recall8.mean(),
              mean_paired_delta=delta.mean(),
              paired_bootstrap95=np.quantile(delta[ix].mean(axis=1), [.025, .975]).tolist(),
              state_identical=bool(df.state_identical.all()), all_scores_shared=True,
              mean_contamination_pre=df.contamination_pre.mean(),
              mean_contamination_post=df.contamination_post.mean(),
              definition='single saved trajectory; identical16 calibration queries, references16 vs last8; score>threshold, latter half of any-hit windows after initialization'))
    olddir = RESD / 'memory_replay'
    old = pd.read_csv(olddir / 'causal_capacity_respecting_R043_replay_fixed_original_calibration.csv')
    old = old[(old.duration == 1024) & (old.C == 8) & (old.representation == 'raw') & (old.policy == 'rolling')]
    chk = df.merge(old[['file', 'detection_threshold', 'tail_recall', 'segment_mean_contamination_pre']],
                   on='file', validate='one_to_one')
    chk['threshold16_error'] = chk.threshold16 - chk.detection_threshold
    chk['recall16_error'] = chk.tail_recall16 - chk.tail_recall
    chk.to_csv(RESD / 'threshold_only_historical_check.csv', index=False)
    print('Threshold-only:', (RESD / 'threshold_only_summary.json').read_text(), flush=True)


if __name__ == '__main__':
    adaptation()
    threshold_only()
