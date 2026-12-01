# -*- coding: utf-8 -*-
"""
P2 check: does eta fall below 0.72 when only the top 5% of events are kept?

Usage:
    python predict_check.py events.csv [--time-col 0] [--value-col 1] [--q 0.95] [--gap 2]

CSV needs two columns: a timestamp and an intensity. Header row is optional.
If the q percentile is 0.95, the retained set is the top 5% by intensity.

Verdict "P2 holds" requires eta < 0.72 AND the built-in reliability gates to pass.
"""

import argparse
import csv
import json
from datetime import datetime

import numpy as np

from threshold_probe import estimate_from_counts_series

FMTS = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S")


def parse_time(s):
    s = s.strip()
    for f in FMTS:
        try:
            return datetime.strptime(s, f)
        except Exception:
            pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--time-col", type=int, default=0)
    ap.add_argument("--value-col", type=int, default=1)
    ap.add_argument("--q", type=float, default=0.95)
    ap.add_argument("--gap", type=int, default=2)
    a = ap.parse_args()

    rows = []
    with open(a.path, encoding="utf-8", errors="ignore") as f:
        r = csv.reader(f)
        for row in r:
            if len(row) <= max(a.time_col, a.value_col):
                continue
            dt = parse_time(row[a.time_col])
            if dt is None:
                continue
            try:
                v = float(row[a.value_col])
            except Exception:
                continue
            rows.append((dt, v))

    if len(rows) < 20:
        print(json.dumps({"error": "too few rows", "n": len(rows)}, ensure_ascii=False))
        return

    t = np.array([(dt - datetime(1900, 1, 1)).total_seconds() for dt, _ in rows])
    v = np.array([x for _, x in rows])

    thr = float(np.quantile(v, a.q))
    sel = v >= thr
    ts = np.sort(t[sel])
    if ts.size < 10:
        print(json.dumps({"error": "too few retained events", "n": int(ts.size)},
                         ensure_ascii=False))
        return

    dt_min = np.diff(ts)
    dt_min = dt_min[dt_min > 0]
    bin_s = float(np.median(dt_min)) if dt_min.size else 1.0
    T = int((ts.max() - ts[0]) / bin_s) + 1
    n = np.bincount(((ts - ts[0]) / bin_s).astype(int), minlength=T).astype(float)

    r = estimate_from_counts_series(n, gap_bins=a.gap)
    holds = r["eta"] is not None and r["eta"] < 0.72 and r["reliable"]
    out = {
        "file": a.path,
        "rows": len(rows),
        "quantile": a.q,
        "threshold": thr,
        "retained": int(sel.sum()),
        "bin_seconds": bin_s,
        "eta": r["eta"],
        "ci": r["ci"],
        "kbar": r["kbar"],
        "n_cascades": r["n_cascades"],
        "reliable": r["reliable"],
        "warnings": r["warnings"],
        "verdict": "P2 holds" if holds else
                   ("inconclusive: gates failed" if not r["reliable"] else "P2 violated"),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

