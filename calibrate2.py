# -*- coding: utf-8 -*-
"""
校准 v2：走真实使用路径——多通道矩阵 -> 自动切级联 -> eta 估计。

合成数据：C 个通道上按 Galton-Watson 代际结构放置事件，
级联之间留空 30 个时间步。真实 m 已知，检验能否恢复。
"""

import json
import sys
import numpy as np

from threshold_probe import estimate_from_matrix


def gen_matrix(m, n_cascades, n_channels, rng, gap=30, max_gen=600, max_size=20000):
    """生成 (T, C) 的活动矩阵。"""
    rows = []
    cursor = 0
    for _ in range(n_cascades):
        counts = [1]
        total = 1
        while True:
            n = int(rng.poisson(m * counts[-1]))
            if n <= 0:
                break
            counts.append(n)
            total += n
            if len(counts) >= max_gen or total >= max_size:
                break
        length = len(counts) + 4
        block = np.zeros((length, n_channels))
        for gen, n in enumerate(counts):
            for _ in range(int(n)):
                ch = int(rng.integers(0, n_channels))
                t = gen + int(rng.integers(0, 2))
                if t < length:
                    block[t, ch] += 1
        if not rows:
            rows.append(block)
        else:
            rows.append(np.zeros((gap, n_channels)))
            rows.append(block)
Act = None


def build(m, n_cascades, n_channels, rng):
    blocks = []
    for i in range(n_cascades):
        counts = [1]
        total = 1
        while True:
            n = int(rng.poisson(m * counts[-1]))
            if n <= 0:
                break
            counts.append(n)
            total += n
            if len(counts) >= 600 or total >= 20000:
                break
        L = len(counts) + 4
        blk = np.zeros((L, n_channels))
        for gen, n in enumerate(counts):
            for _ in range(int(n)):
                ch = int(rng.integers(0, n_channels))
                blk[gen, ch] += 1
        if i:
            blocks.append(np.zeros((30, n_channels)))
        blocks.append(blk)
    return np.vstack(blocks)


def main():
    print("m\tn_casc\tC\teta_hat\tci_lo\tci_hi\tbias\tK_bar\tregime")
    rows = []
    for m, nc in ((0.3, 2000), (0.5, 2000), (0.7, 2000), (0.8, 1500),
                  (0.9, 1000), (1.0, 600), (1.1, 400)):
        rng = np.random.default_rng(11)
        X = build(m, nc, 16, rng)
        r = estimate_from_matrix(X, q=None, bin_width=1)
        lo, hi = r["ci"]
        bias = (r["eta"] - m) if r["eta"] is not None else None
        print("%.2f\t%d\t16\t%.3f\t%s\t%s\t%+.3f\t%.2f\t%s" % (
            m, nc, r["eta"], ("%.3f" % lo) if lo is not None else "-",
            ("%.3f" % hi) if hi is not None else "-", bias, r["kbar"], r["regime"]))
        rows.append({"m": m, "eta": r["eta"], "ci": r["ci"], "bias": bias,
                     "kbar": r["kbar"], "regime": r["regime"],
                     "n_cascades": r["n_cascades"]})

    json.dump(rows, open("calibration_v2.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    max_abs = max(abs(x["bias"]) for x in rows if x["bias"] is not None and x["m"] <= 1.0)
    print("\n|bias| max (m<=1.0): %.4f" % max_abs)
    print("PASS" if max_abs <= 0.05 else "FAIL")


if __name__ == "__main__":
    sys.exit(main())
