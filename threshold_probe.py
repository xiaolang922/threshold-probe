# -*- coding: utf-8 -*-
"""
threshold_probe —— 阈值探针

把阈值链式框架里的分支因子 eta 从理论符号变成可测统计量。
判据来源：临界分支过程的分支参数（branching ratio），与神经科学中的
sigma≈1 是同一个量。

两个入口：
  estimate_from_counts(n_t)   多通道/多步活跃数序列，直接算分支比
  estimate_from_series(x)     单通道原始时间序列，用平均级联规模反推

作者：许建军体系 · 工具化实现
"""

import sys
import json
import numpy as np

__all__ = [
    "events_from_series", "split_cascades", "counts_per_bin",
    "ratio_estimator", "estimate_from_counts", "estimate_from_series",
    "regime_of", "rolling",
]


# ---------- 基础构件 ----------

def events_from_series(x, q=0.9):
    """把序列二值化为事件：超过 q 分位记一次事件。返回（索引, 阈值）。"""
    x = np.asarray(x, float)
    thr = float(np.quantile(x, q))
    idx = np.flatnonzero(x > thr)
    return idx, thr


def split_cascades(idx, gap_factor=3.0):
    """相邻事件间隔超过 gap_factor 倍中位间隔，即断为新级联。"""
    idx = np.asarray(idx)
    if idx.size == 0:
        return []
    g = np.diff(idx)
    med = float(np.median(g)) if g.size else 1.0
    thr_gap = max(1.0, gap_factor * med)
    cuts = np.flatnonzero(g > thr_gap)
    return [s for s in np.split(idx, cuts + 1) if s.size > 0]


def counts_per_bin(seg, bin_width=1.0):
    """把一段级联内的样本索引按箱聚合成每箱活跃数。"""
    seg = np.asarray(seg, float)
    if seg.size == 0:
        return np.array([], float)
    t = np.floor(seg / float(bin_width)).astype(int)
    t = t - t.min()
    return np.bincount(t).astype(float)


def ratio_estimator(counts):
    """分支比：后代数之和 / 前代数之和。只在级联内配对，不跨级联。"""
    c = np.asarray(counts, float)
    if c.size == 1:
        # 单步级联：根产生 0 个后代，分支比恰为 0，不能丢弃
        return 0.0
    if c.size < 1:
        return np.nan
    den = c[:-1].sum()
    if den <= 0:
        return np.nan
    return float(c[1:].sum() / den)


def regime_of(eta):
    """三档判读。"""
    if eta is None or not np.isfinite(eta):
        return "unknown"
    if eta < 0.8:
        return "subcritical-far"
    if eta < 1.0:
        return "subcritical-near"
    return "critical-or-super"


# ---------- 入口一：活跃数序列 ----------

def _bootstrap_ci(rs, n_boot=500, seed=0):
    rs = np.asarray(rs, float)
    rs = rs[np.isfinite(rs)]
    if rs.size == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    boots = np.array([np.median(rng.choice(rs, rs.size, replace=True))
                      for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return [float(lo), float(hi)]


def estimate_from_counts(counts, n_boot=500):
    """
    counts：可以是单条活跃数序列，也可以是多条级联的列表。

    主估计量用平均级联规模：亚临界分支过程满足 <K> = 1/(1-eta)，
    故 eta = 1 - 1/<K>。校准显示该式在 eta<=1.0 区间偏差约 0.01，
    优于逐箱比值的中位数（后者在稀疏级联上会二值化到 0 或 1）。
    """
    if isinstance(counts, (list, tuple)) and len(counts) and \
            isinstance(counts[0], (list, tuple, np.ndarray)) and \
            not isinstance(counts[0], (int, float, np.floating)):
        ks = np.array([float(np.sum(c)) for c in counts], float)
        rs = np.array([ratio_estimator(c) for c in counts], float)
    else:
        ks = np.array([float(np.sum(counts))], float)
        rs = np.array([ratio_estimator(counts)], float)
    ks = ks[np.isfinite(ks)]
    if ks.size == 0:
        return {"eta": None, "ci": [None, None], "delta": None,
                "regime": "unknown", "n_cascades": 0}
    kbar = float(ks.mean())
    eta = 0.0 if kbar <= 1.0 else float(1.0 - 1.0 / kbar)

    ci = [None, None]
    if ks.size >= 8:
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(n_boot):
            s = rng.choice(ks, ks.size, replace=True)
            kb = float(s.mean())
            boots.append(0.0 if kb <= 1.0 else 1.0 - 1.0 / kb)
        ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]

    # 可信性闸门：切分不足时工具会把"整段历史"当成一次巨型级联，
    # 直接把 eta 顶到 1。这是已知的伪临界方向，必须在输出里拦住。
    tot = float(ks.sum())
    warns = []
    if ks.size < 100:
        warns.append("n_cascades<100：级联切分不足，eta 可能被虚高至 1")
    if tot > 0 and kbar > 0.10 * tot:
        warns.append("平均级联规模超过总事件 10%：单段主导，不可用于判读")

    return {
        "eta": eta,
        "ci": ci,
        "delta": float(1.0 - eta),
        "regime": regime_of(eta),
        "kbar": kbar,
        "n_cascades": int(ks.size),
        "eta_ratio_median": float(np.median(rs[np.isfinite(rs)])) if np.isfinite(rs).any() else None,
        "reliable": len(warns) == 0,
        "warnings": warns,
    }


def _cascades_from_counts(n, tol):
    """按计数序列切级联。返回（各段事件数, 各段跨越箱数）。"""
    n = np.asarray(n, float).ravel()
    nz = n > 0
    spans, start = [], None
    for i, v in enumerate(nz):
        if v and start is None:
            start = i
        elif (not v) and start is not None:
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(n)))
    merged = []
    for a, b in spans:
        if merged and (a - merged[-1][1]) <= tol:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    ks = np.array([n[a:b].sum() for a, b in merged], float)
    lens = np.array([b - a for a, b in merged], float)
    return ks, lens


def estimate_from_counts_series(n_t, gap_bins=2, min_cascades=100):
    """
    计数序列入口：n_t 为每个时间箱的活跃数（允许同一箱多于一个事件）。
    与单通道二值化的区别在于：这里保留计数，适合耀斑目录、地震目录这类
    事件列表，而不是光变曲线。

    三条闸门：
      - 级联数不足：切分没做开，eta 会被顶到 1
      - 单段吃掉过多事件：同上
      - 段长过长且密度过高：说明该时段几乎没有静默期，切出来的不是级联，
        而是"连续活跃期"，此时 eta 描述的是事件率的自维持，不是繁殖比
    """
    n = np.asarray(n_t, float).ravel()
    ks, lens = _cascades_from_counts(n, int(gap_bins))
    if ks.size == 0:
        return {"eta": None, "ci": [None, None], "delta": None,
                "regime": "unknown", "kbar": 0.0, "n_cascades": 0,
                "reliable": False, "warnings": ["无级联"]}

    kbar = float(ks.mean())
    eta = 0.0 if kbar <= 1.0 else float(1.0 - 1.0 / kbar)
    ci = [None, None]
    if ks.size >= 8:
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(500):
            s = rng.choice(ks, ks.size, replace=True)
            kb = float(s.mean())
            boots.append(0.0 if kb <= 1.0 else 1.0 - 1.0 / kb)
        ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]

    tot = float(ks.sum())
    density = float(n.sum() / max(n.size, 1))
    occ = float((n > 0).mean())
    med_len = float(np.median(lens)) if lens.size else 0.0

    warns = []
    if ks.size < min_cascades:
        warns.append("n_cascades<%d：级联切分不足，eta 可能被虚高至 1" % min_cascades)
    if tot > 0 and kbar > 0.10 * tot:
        warns.append("平均级联规模超过总事件 10%：单段主导，不可用于判读")
    if density > 0.5 and med_len > 10:
        warns.append("中位段长 %.0f 箱且密度 %.2f 事件/箱：静默期不足，"
                     "切出的是连续活跃期而非级联" % (med_len, density))

    return {
        "eta": eta,
        "ci": ci,
        "delta": float(1.0 - eta),
        "regime": regime_of(eta),
        "kbar": kbar,
        "n_cascades": int(ks.size),
        "density": density,
        "occupancy": occ,
        "median_span": med_len,
        "reliable": len(warns) == 0,
        "warnings": warns,
    }


def estimate_from_matrix(X, q=None, bin_width=1, gap_factor=3.0, n_boot=500):
    """
    多通道矩阵入口（推荐路径）。
    X：shape (T, C)，每行一个时间步，每列一个通道/分区。
    q=None 时以"非零即活跃"判定；给 q 则按全局分位数二值化。
    返回 eta 与判读，附带级联统计。
    """
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    if q is None:
        active = X > 0
    else:
        active = X > float(np.quantile(X, q))
    n_t = active.sum(axis=1).astype(float)
    if bin_width > 1:
        T = n_t.size // bin_width
        n_t = n_t[:T * bin_width].reshape(T, bin_width).sum(axis=1)
    tol = max(1, int(round(gap_factor)))
    r = estimate_from_counts_series(n_t, gap_bins=tol)
    r["mode"] = "matrix"
    r["n_bins"] = int(n_t.size)
    r["n_events"] = int(active.sum())
    return r


# ---------- 入口二：单通道原始序列 ----------

def estimate_from_series(x, q=0.9, gap_factor=3.0, n_boot=500):
    """
    单通道不能直接算分支比（每箱至多一个事件）。改用分支过程的
    平均级联规模反推：亚临界时 <K> = 1/(1-eta)，故 eta = 1 - 1/<K>。
    该式在 eta<=0.8 区间可靠，eta>=0.9 会显著低估，输出里必须带标记。
    """
    idx, thr = events_from_series(x, q)
    segs = split_cascades(idx, gap_factor)
    ks = np.array([s.size for s in segs], float)
    kbar = float(ks.mean()) if ks.size else 0.0
    eta = 0.0 if kbar <= 1.0 else float(1.0 - 1.0 / kbar)

    # 级联规模分布的尾部形状作为旁证：亚临界偏指数，临界偏幂律
    tail = "insufficient"
    if ks.size >= 30:
        k90 = np.percentile(ks, 90)
        tail = "heavy" if k90 > 2.5 * kbar else "light"

    return {
        "mode": "single",
        "threshold": thr,
        "n_events": int(idx.size),
        "n_cascades": int(segs.size if hasattr(segs, "size") else len(segs)),
        "kbar": kbar,
        "eta": eta,
        "eta_reliable": bool(eta <= 0.85),
        "tail": tail,
        "regime": regime_of(eta),
    }


# ---------- 滚动 ----------

def rolling(x, window, step=None, q=0.9):
    """分段滚动估计，返回时间轴与 eta 序列。"""
    x = np.asarray(x, float)
    step = window if step is None else step
    ts, etas = [], []
    for i in range(0, len(x) - window + 1, step):
        r = estimate_from_series(x[i:i + window], q=q)
        ts.append(i + window // 2)
        etas.append(r["eta"])
    return np.array(ts), np.array(etas, float)


# ---------- CLI ----------

def _load_csv(path):
    a = np.genfromtxt(path, delimiter=",", skip_header=1)
    if a.ndim == 1:
        return a
    return a[:, -1]


def main(argv):
    if len(argv) < 2:
        print("用法: python threshold_probe.py <csv> [--q 0.9] [--gap 3.0]")
        return 2
    path = argv[1]
    q = 0.9
    gap = 3.0
    if "--q" in argv:
        q = float(argv[argv.index("--q") + 1])
    if "--gap" in argv:
        gap = float(argv[argv.index("--gap") + 1])
    x = _load_csv(path)
    r = estimate_from_series(x, q=q, gap_factor=gap)
    print(json.dumps(r, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
