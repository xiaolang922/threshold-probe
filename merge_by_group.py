# -*- coding: utf-8 -*-
"""
merge_by_group —— 把"同一次物理爆发被记成多条"的目录记录合并成一个事件。

用途：任何带分组字段的事件目录（太阳耀斑的 flare_id、地震的 event id、
人工分组的 sympathetic 组等）在做级联/分支比统计前，先把同一组的记录合并。

规则（与《ASR 复跑》一致）：
  按 key 分组，每组保留时间最早的一条记录，其余丢弃。
  这会把"一次爆发的多个峰"折算成一个事件，使 <K> 与 eta 不被组内多条记录抬高。

用法：
  python merge_by_group.py input.csv --key flare_id --time tstart -o merged.csv
  python merge_by_group.py input.csv --key flare_id --time tstart --stats

不依赖第三方库，只用标准库。
"""

import argparse
import csv
from datetime import datetime


def parse_time(s):
    s = (s or "").strip()
    if len(s) > 19:
        s = s[:19]
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--key", required=True, help="分组字段名")
    ap.add_argument("--time", required=True, help="时间字段名，用于取组内最早一条")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()

    keep, rows = {}, []
    with open(a.path, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        fields = r.fieldnames
        for row in r:
            rows.append(row)
            try:
                t = parse_time(row.get(a.time))
            except Exception:
                continue  # 时间不可解析：不参与合并比较，但保留
            k = row.get(a.key) or ""
            if k not in keep or t < keep[k][0]:
                keep[k] = (t, len(rows) - 1)

    idx_keep = {v[1] for v in keep.values() if v[1] >= 0}
    merged, dropped = [], 0
    for i, row in enumerate(rows):
        try:
            parse_time(row.get(a.time))
        except Exception:
            merged.append(row)
            continue
        if i in idx_keep:
            merged.append(row)
        else:
            dropped += 1

    if a.stats:
        groups = {}
        for row in rows:
            groups.setdefault(row.get(a.key) or "", 0)
            groups[row.get(a.key) or ""] += 1
        multi = sum(1 for v in groups.values() if v >= 2)
        print("记录 %d -> 合并后 %d（丢弃 %d）" % (len(rows), len(merged), dropped))
        print("不同组 %d，其中 >=2 条的组 %d，组内最大 %d"
              % (len(groups), multi, max(groups.values())))

    if a.out:
        with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(merged)
        print("写出", a.out)


if __name__ == "__main__":
    main()
