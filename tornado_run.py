# -*- coding: utf-8 -*-
"""
真实数据算例三（风）：SPC 龙卷目录 1950-2023。
一次母风暴激起多个龙卷，是天然的爆发—静默级联。

为避免"同一天多个独立风暴被并成一次级联"，按州分别切，
再把各州的级联规模合并估计——跨州并行因此被隔开。
"""

import csv
import json
from datetime import datetime, timedelta

import numpy as np

from threshold_probe import _cascades_from_counts

EPOCH = datetime(1950, 1, 1)


def load():
    rows = []
    with open("tornado_1950_2023.csv", encoding="utf-8", errors="ignore") as f:
        r = csv.DictReader(f)
        for d in r:
            try:
                dt = datetime.strptime(d["date"].strip() + " " + d["time"].strip(),
                                       "%Y-%m-%d %H:%M:%S")
            except Exception:
                continue
            try:
                mag = int(float(d["mag"]))
            except Exception:
                continue
            st = (d.get("st") or "").strip()
            if not st:
                continue
            rows.append(((dt - EPOCH).total_seconds(), st, mag))
    return rows


def scan(rows, mag_min, by_state=True, bin_s=3600.0, gap=2):
    sel = [(t, st) for t, st, m in rows if m >= mag_min]
    if not sel:
        return None
    groups = {}
    if by_state:
        for t, st in sel:
            groups.setdefault(st, []).append(t)
    else:
        groups["ALL"] = [t for t, _ in sel]

    ks_all = []
    for st, ts in groups.items():
        ts = np.sort(np.array(ts))
        t0 = ts.min()
        T = int((ts.max() - t0) / bin_s) + 1
        n = np.bincount(((ts - t0) / bin_s).astype(int), minlength=T).astype(float)
        ks, lens = _cascades_from_counts(n, gap)
        ks_all.append(ks)
    ks = np.concatenate(ks_all)
    kbar = float(ks.mean())
    eta = 0.0 if kbar <= 1 else 1.0 - 1.0 / kbar
    tot = float(ks.sum())
    reliable = ks.size >= 100 and kbar <= 0.10 * tot
    return {"n": len(sel), "n_casc": int(ks.size), "kbar": kbar,
            "eta": float(eta), "reliable": bool(reliable),
            "groups": len(groups)}


if __name__ == "__main__":
    rows = load()
    print("事件 %d   年份 %s → %s" % (
        len(rows),
        (EPOCH + timedelta(seconds=min(r[0] for r in rows))).strftime("%Y"),
        (EPOCH + timedelta(seconds=max(r[0] for r in rows))).strftime("%Y")))

    print("\n按州切（跨州并行被隔开）：")
    out = []
    for i, mm in enumerate((0, 1, 2, 3)):
        r = scan(rows, mm, by_state=True)
        print("  EF%d+ n=%5d 州=%2d 级联=%4d Kbar=%6.2f eta=%.3f 可信=%s"
              % (mm, r["n"], r["groups"], r["n_casc"], r["kbar"], r["eta"], r["reliable"]))
        out.append({"label": "EF%d+" % mm, "x": i, "eta": r["eta"],
                    "n": r["n"], "n_casc": r["n_casc"], "reliable": r["reliable"]})

    print("\n对照：全国合并切（预期被并行风暴污染，eta 虚高）：")
    for mm in (0, 2):
        r = scan(rows, mm, by_state=False)
        print("  ALL EF%d+ 级联=%4d Kbar=%6.2f eta=%.3f 可信=%s"
              % (mm, r["n_casc"], r["kbar"], r["eta"], r["reliable"]))

    u = json.load(open("unified.json", encoding="utf-8"))
    u["wind"] = out
    json.dump(u, open("unified.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n已并入 unified.json 的 wind 系列")
