# -*- coding: utf-8 -*-
"""
三系统阈值扫描：地（地震震级）、火（耀斑等级）、水（河流流量分位）。
同一动作——抬高事件门槛，看 eta 怎么变。
输出 unified.json 供绘图与说明页使用。
"""

import csv
import json
from datetime import datetime

import numpy as np

from threshold_probe import estimate_from_counts_series, estimate_from_matrix


def flare_points():
    t, cls = [], []
    with open("flare_2003_2020.csv", encoding="utf-8", errors="ignore") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) < 6:
                continue
            try:
                t.append(datetime.strptime(row[2], "%Y-%m-%d %H:%M:%S").timestamp())
                cls.append(row[5][0])
            except Exception:
                pass
    t = np.array(t)
    first = np.array(cls)
    out = []
    order = "ABCMX"
    for i, c in enumerate(order):
        sel = np.isin(first, list(order[i:]))
        t0 = t[sel].min()
        T = int((t[sel].max() - t0) / 3600.0) + 1
        n = np.bincount(((t[sel] - t0) / 3600.0).astype(int), minlength=T).astype(float)
        r = estimate_from_counts_series(n, gap_bins=6)
        out.append({"label": "%s+" % c, "x": i, "eta": r["eta"],
                    "ci": r["ci"], "n": int(sel.sum()),
                    "n_casc": r["n_cascades"], "reliable": r["reliable"]})
    return out


def quake_points():
    raw = json.load(open("quake_ca.json", encoding="utf-8"))
    ev = raw["features"]
    t = np.array([e["properties"]["time"] for e in ev]) / 60000.0
    lon = np.array([e["geometry"]["coordinates"][0] for e in ev])
    lat = np.array([e["geometry"]["coordinates"][1] for e in ev])
    mag = np.array([e["properties"]["mag"] for e in ev])
    out = []
    for mmin in (2.5, 3.0, 3.5, 4.0):
        sel = mag >= mmin
        if sel.sum() < 50:
            continue
        t0, deg, bin_days, gap = t[sel].min(), 1.0, 0.25, 2
        T = int((t[sel].max() - t0) / (1440.0 * bin_days)) + 1
        ti = ((t[sel] - t0) / (1440.0 * bin_days)).astype(int)
        li = np.floor((lat[sel] - 32.0) / deg).astype(int)
        oi = np.floor((lon[sel] + 121.0) / deg).astype(int)
        ch = li * (oi.max() + 1) + oi
        X = np.zeros((T, (li.max() + 1) * (oi.max() + 1)), dtype=int)
        np.add.at(X, (ti, ch), 1)
        r = estimate_from_matrix(X, q=None, bin_width=1, gap_factor=gap)
        out.append({"label": "M≥%.1f" % mmin, "x": mmin, "eta": r["eta"],
                    "ci": r["ci"], "n": int(sel.sum()),
                    "n_casc": r["n_cascades"], "reliable": r["reliable"]})
    return out


def water_points():
    d = json.load(open("water_test.json", encoding="utf-8"))
    v = d["value"]["timeSeries"][0]["values"][0]["value"]
    x = np.array([float(t["value"]) for t in v if t["value"] not in ("", "-999999")])
    out = []
    for q in (0.90, 0.95, 0.99, 0.995):
        thr = float(np.quantile(x, q))
        ev = (x > thr).astype(float)
        r = estimate_from_counts_series(ev, gap_bins=1)
        out.append({"label": "Q%.1f" % (q * 100), "x": q, "eta": r["eta"],
                    "ci": r["ci"], "n": int(ev.sum()),
                    "n_casc": r["n_cascades"], "reliable": r["reliable"]})
    return out


if __name__ == "__main__":
    data = {"fire": flare_points(), "earth": quake_points(), "water": water_points()}
    for k, v in data.items():
        print("[%s]" % k)
        for p in v:
            print("  %-8s n=%6d 级联=%4d eta=%s 可信=%s"
                  % (p["label"], p["n"], p["n_casc"],
                     "None" if p["eta"] is None else "%.3f" % p["eta"],
                     p["reliable"]))
    json.dump(data, open("unified.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
