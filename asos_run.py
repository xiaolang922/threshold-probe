# -*- coding: utf-8 -*-
"""
真实数据算例四（风的第二条独立证据）：地面气象站阵风。
与龙卷（人工灾情报告）不同，这里用的是仪器实测，观测系统独立。

一次对流系统扫过多个站点，即"同一次扰动激起一串事件"。
矩阵 (时间箱 × 站)，阈值抬高 = 只保留更强的阵风。
"""

import csv
import json
from datetime import datetime

import numpy as np

from threshold_probe import estimate_from_matrix

EPOCH = datetime(2020, 1, 1)


def load(path):
    rows = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        r = csv.reader(f)
        for row in r:
            if len(row) < 3 or row[0].startswith("#") or row[0] == "station":
                continue
            st, tstr, g = row[0].strip(), row[1].strip(), row[2].strip()
            if not st or g in ("M", "", "T"):
                continue
            try:
                dt = datetime.strptime(tstr, "%Y-%m-%d %H:%M")
                val = float(g)
            except Exception:
                continue
            rows.append((st, (dt - EPOCH).total_seconds() / 60.0, val))
    return rows


def run(rows, thr, bin_min=10.0, gap=2):
    sel = [r for r in rows if r[2] >= thr]
    if len(sel) < 50:
        return None
    stations = sorted({r[0] for r in sel})
    t0 = min(r[1] for r in sel)
    T = int((max(r[1] for r in sel) - t0) / bin_min) + 1
    X = np.zeros((T, len(stations)), dtype=int)
    sidx = {s: i for i, s in enumerate(stations)}
    for st, t, v in sel:
        X[int((t - t0) / bin_min), sidx[st]] += 1
    r = estimate_from_matrix(X, q=None, bin_width=1, gap_factor=gap)
    return {"n": len(sel), "n_casc": r["n_cascades"], "kbar": r["kbar"],
            "eta": r["eta"], "reliable": r["reliable"],
            "density": r["density"]}


if __name__ == "__main__":
    rows = load("asos_alley.csv")
    vals = np.array([r[2] for r in rows])
    print("阵风记录 %d 条，6 站，2020-04 至 2020-07" % len(rows))
    print("阵风值分位：50%%=%.0f 75%%=%.0f 90%%=%.0f 97%%=%.0f 最大=%.0f"
          % (np.percentile(vals, 50), np.percentile(vals, 75),
             np.percentile(vals, 90), np.percentile(vals, 97), vals.max()))

    qs = (50, 75, 90, 97)
    out = []
    print()
    for i, q in enumerate(qs):
        thr = float(np.percentile(vals, q))
        r = run(rows, thr)
        if r is None:
            print("  Q%.0f 样本不足" % q)
            continue
        print("  Q%-3.0f (≥%.0f) 事件=%5d 级联=%4d Kbar=%5.2f eta=%.3f 密度=%.2f 可信=%s"
              % (q, thr, r["n"], r["n_casc"], r["kbar"], r["eta"],
                 r["density"], r["reliable"]))
        out.append({"label": "G%.0f" % q, "x": i, "eta": r["eta"],
                    "n": r["n"], "n_casc": r["n_casc"], "reliable": r["reliable"]})

    u = json.load(open("unified.json", encoding="utf-8"))
    u["wind2"] = out
    json.dump(u, open("unified.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n已并入 unified.json 的 wind2 系列")
