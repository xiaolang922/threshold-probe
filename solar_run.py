# -*- coding: utf-8 -*-
"""
真实数据算例二：太阳耀斑（Plutino GOES 目录）。
爆发—静默型系统，检验工具前提在此是否成立。

CSV 字段：singleID, multipleID, tstart, tpeak, tend, fclass, BG_flux, peak_flux, flux_integral
"""

import csv
import json
from datetime import datetime

import numpy as np

from threshold_probe import estimate_from_counts_series


def load(path):
    ts = []
    cls = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) < 5:
                continue
            try:
                t = datetime.strptime(row[2], "%Y-%m-%d %H:%M:%S")
            except Exception:
                continue
            ts.append(t.timestamp())
            cls.append(row[5])
    return np.array(ts), np.array(cls)


def cascades_from_counts(n, tol):
    """按计数序列切级联：连续非零段，间隔<=tol 箱的相邻段合并。"""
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
    return np.array([n[a:b].sum() for a, b in merged], float)


def run(t, bin_s, tol_bins, label):
    t0 = t.min()
    T = int((t.max() - t0) / bin_s) + 1
    idx = ((t - t0) / bin_s).astype(int)
    n = np.bincount(idx, minlength=T).astype(float)
    r = estimate_from_counts_series(n, gap_bins=tol_bins)
    print("%-26s 箱=%6d 级联=%5d Kbar=%7.2f eta=%.3f 密度=%.2f 段长=%4.0f 可信=%s"
          % (label, T, r["n_cascades"], r["kbar"], r["eta"],
             r["density"], r["median_span"], r["reliable"]))
    for w in r["warnings"]:
        print("    ! " + w)
    r["label"] = label
    return r


t, cls = load("flare_2003_2020.csv")
print("事件数 %d   时段 %s → %s" % (
    t.size,
    datetime.fromtimestamp(t.min()).strftime("%Y-%m-%d"),
    datetime.fromtimestamp(t.max()).strftime("%Y-%m-%d")))
for c in "ABCMX":
    m = np.char.startswith(cls.astype(str), c)
    print("  class %s: %d" % (c, int(m.sum())))

print()
res = []
res.append(run(t, 3600.0, 2, "1小时箱/gap=2箱"))
res.append(run(t, 3600.0, 6, "1小时箱/gap=6箱"))
res.append(run(t, 21600.0, 2, "6小时箱/gap=2箱"))
res.append(run(t, 86400.0, 2, "1天箱/gap=2箱"))

# 只用较大耀斑（M 以上），看是否更接近离散爆发
m = np.char.startswith(cls.astype(str), "M") | np.char.startswith(cls.astype(str), "X")
print("\n只看 M/X 级（%d 个）:" % int(m.sum()))
res.append(run(t[m], 3600.0, 6, "M+ 1小时箱/gap=6箱"))
res.append(run(t[m], 86400.0, 3, "M+ 1天箱/gap=3箱"))

json.dump(res, open("flare_result.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)

# 阈值扫描：同一份数据，只抬高事件门槛，看 eta 怎么变
print("\n阈值扫描（1 小时箱 / gap=6 箱，逐级抬高门槛）:")
first = np.array([s[0] if s else "" for s in cls])
order = "ABCMX"
for i, c in enumerate(order):
    m = np.isin(first, list(order[i:]))
    run(t[m], 3600.0, 6, "%s+ (n=%d)" % (c, int(m.sum())))
