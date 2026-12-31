"""S4 Correction — Mapping Unit Tests（直接调用修正后的实际函数）。

覆盖：eff stride=32 / >32 / >W、nonuniform starts、first-available、warm-up、terminal、
因果属性（原始 vs 修正对照）。输出 refine-logs/section4_corrected/MAPPING_UNIT_TESTS.md
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from driftgate.latents import windows_to_pointwise_causal, windows_to_pointwise_causal_hold  # noqa: E402

OUT = ROOT / "legacy" / "results" / "section4_corrected" / "MAPPING_UNIT_TESTS.md"
OUT.parent.mkdir(parents=True, exist_ok=True)
L, fails = [], []


def check(name, cond, detail=""):
    L.append(f"- {'PASS' if cond else 'FAIL'} | {name} {detail}")
    if not cond:
        fails.append(name)


def causal_property(mapper, starts, W, n, seed=0):
    """对每个 i >= first_eta：仅改动 eta > i 的窗口分数，b_i 不得变化。"""
    rng = np.random.default_rng(seed)
    base = rng.random(len(starts))
    b0 = mapper(base, starts, n, 32, W)
    ok_all = True
    for i in range(int(starts[0] + W), n):
        eta = starts + W
        later = eta > i
        if not later.any():
            continue
        perturbed = base.copy()
        perturbed[later] = rng.random(int(later.sum()))
        b1 = mapper(perturbed, starts, n, 32, W)
        if not np.isclose(b0[i], b1[i], rtol=0, atol=0):
            ok_all = False
            break
    return ok_all


# ---- Test 1: eff stride == 32（无缝拼接，应与原实现一致）----
W, n = 512, 5000
starts = np.arange(0, n - W, 32)
scores = np.arange(1.0, len(starts) + 1)
a = windows_to_pointwise_causal(scores, starts, n, 32, W)
b = windows_to_pointwise_causal_hold(scores, starts, n, 32, W)
check("eff==32: 与原实现逐点一致", np.array_equal(a, b))
check("eff==32: 无 NaN", not np.isnan(b).any())
eta = starts + W
t_star = np.searchsorted(eta, np.arange(n), side="right") - 1
t_star = np.maximum(t_star, 0)
check("eff==32: b_i == a_t*(i)（公式逐点）", np.array_equal(b, scores[t_star]))

# ---- Test 2: eff stride > 32（空隙应 hold，不得插值）----
starts2 = np.arange(0, n - W, 96)
scores2 = np.arange(1.0, len(starts2) + 1)
b2 = windows_to_pointwise_causal_hold(scores2, starts2, n, 32, W)
orig2 = windows_to_pointwise_causal(scores2, starts2, n, 32, W)
gap = np.arange(starts2[0] + W + 32, starts2[1] + W)
check("eff>32: 空隙区 = 前窗口分数（hold）", bool(np.all(b2[gap] == scores2[0])))
check("eff>32: 原实现空隙为线性插值（对照，确认差异存在）",
      bool((orig2[gap] > scores2[0]).any() and (orig2[gap] < scores2[1]).any()))
check("eff>32: 无插值中间值", bool(np.all(np.isin(b2, scores2))))
check("eff>32: 公式逐点一致", bool(np.array_equal(
    b2[W:], scores2[np.searchsorted(starts2 + W, np.arange(W, n), side="right") - 1])))

# ---- Test 3: eff stride > W（窗口间距超过窗长）----
starts3 = np.array([0, 800, 1600])
scores3 = np.array([1.0, 2.0, 3.0])
b3 = windows_to_pointwise_causal_hold(scores3, starts3, n, 32, W)
check("eff>W: [W, 1312) 全部 hold 窗口0 分数", bool(np.all(b3[W:1312] == 1.0)))
check("eff>W: [1312, 2112) hold 窗口1", bool(np.all(b3[1312:2112] == 2.0)))
check("eff>W: terminal hold 窗口2", bool(np.all(b3[2112:] == 3.0)))

# ---- Test 4: nonuniform starts ----
starts4 = np.array([0, 32, 200, 300])
scores4 = np.array([1.0, 2.0, 3.0, 4.0])
b4 = windows_to_pointwise_causal_hold(scores4, starts4, n, 32, W)
check("nonuniform: [512,544)=1", bool(np.all(b4[512:544] == 1.0)))
check("nonuniform: [544,712)=2（hold 至下一窗口）", bool(np.all(b4[544:712] == 2.0)))
check("nonuniform: [712,812)=3", bool(np.all(b4[712:812] == 3.0)))
check("nonuniform: [812,)=4", bool(np.all(b4[812:] == 4.0)))

# ---- Test 5: first-available / warm-up / terminal ----
def _assert_len_check():
    try:
        windows_to_pointwise_causal_hold(np.array([1.0]), np.array([0, 32]), 100, 32, 512)
        return False
    except AssertionError:
        return True


b5 = windows_to_pointwise_causal_hold(scores3, starts3, n, 32, W)
check("first-available index = W=512", bool(np.isfinite(b5[512]) and not np.any(np.isfinite(b5[:512]) == False)))
check("warm-up [0,512) = 首个可用窗口分数", bool(np.all(b5[:512] == 1.0)))
check("terminal 保持最后可用分数", b5[-1] == 3.0)
check("assert len(scores)==len(starts)", _assert_len_check())

# ---- Test 6: 因果属性对照 ----
ok_orig = causal_property(windows_to_pointwise_causal, starts2, W, n)
ok_fix = causal_property(windows_to_pointwise_causal_hold, starts2, W, n)
check("因果属性（原实现, eff>32）: 违反（空隙点受未来窗口影响）", not ok_orig)
check("因果属性（修正实现, eff>32）: 全部成立", ok_fix)
ok_orig32 = causal_property(windows_to_pointwise_causal, starts, W, n)
ok_fix32 = causal_property(windows_to_pointwise_causal_hold, starts, W, n)
check("因果属性（原实现, eff==32）: 成立", ok_orig32)
check("因果属性（修正实现, eff==32）: 成立", ok_fix32)


def _assert_len_check():
    try:
        windows_to_pointwise_causal_hold(np.array([1.0]), np.array([0, 32]), 100, 32, 512)
        return False
    except AssertionError:
        return True


L.append(f"\n## 结果：{'全部通过' if not fails else 'FAIL: ' + ', '.join(fails)}")
OUT.write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
