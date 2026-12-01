# -*- coding: utf-8 -*-
"""真实数据算例：USGS 加州地震目录 -> 时空活动矩阵 -> 分支因子。"""

import json
import numpy as np
from datetime import datetime

from threshold_probe import estimate_from_matrix

raw = json.load(open("quake_ca.json", encoding="utf-8"))
ev = raw["features"]
print("事件数:", len(ev))

t = np.array([e["properties"]["time"] for e in ev]) / 60000.0  # 分钟
lon = np.array([e["geometry"]["coordinates"][0] for e in ev])
lat = np.array([e["geometry"]["coordinates"][1] for e in ev])
mag = np.array([e["properties"]["mag"] for e in ev])
t0 = t.min()
print("时间跨度: %.0f 天" % ((t.max() - t0) / 1440.0))
print("震级 %.1f–%.1f  中位 %.1f" % (mag.min(), mag.max(), np.median(mag)))

for deg, bin_days, gap in ((0.5, 1.0, 3.0), (1.0, 0.25, 2.0), (0.25, 1.0, 4.0)):
    T = int((t.max() - t0) / (1440.0 * bin_days)) + 1
    ti = ((t - t0) / (1440.0 * bin_days)).astype(int)
    li = np.floor((lat - 32.0) / deg).astype(int)
    oi = np.floor((lon + 121.0) / deg).astype(int)
    C = (li.max() + 1) * (oi.max() + 1)
    ch = li * (oi.max() + 1) + oi

    X = np.zeros((T, C), dtype=int)
    np.add.at(X, (ti, ch), 1)

    # 单步活动计数（多通道以 C 个通道的合计代替，仅用于报告）
    r = estimate_from_matrix(X, q=None, bin_width=1, gap_factor=gap)
    print("\n[%s° / %s天箱 / gap=%s] C=%d T=%d 占用通道=%d"
          % (deg, bin_days, gap, C, T, int((X.sum(0) > 0).sum())))
    print("  eta=%.3f  ci=[%.3f, %.3f]  regime=%s  Kbar=%.2f  n_casc=%d  可信=%s"
          % (r["eta"], r["ci"][0], r["ci"][1], r["regime"], r["kbar"],
             r["n_cascades"], r["reliable"]))
    for w in r["warnings"]:
        print("    ! " + w)
