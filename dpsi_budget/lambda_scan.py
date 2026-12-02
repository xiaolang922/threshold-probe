#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarise the lambda scan: high-k plateau of nu_eff/nu vs the mean Psi level."""

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "dpsi_budget_out"

CASES = [("lam3e4", 3.0e-4), ("lam1e3", 1.0e-3), ("lam3e3", 3.0e-3)]

rows = []

for tag, lam in CASES:
    d = np.load(OUT / f"budget_{tag}.npz")
    with open(OUT / f"budget_{tag}.json", encoding="utf-8") as f:
        meta = json.load(f)
    k = d["k"]
    ratio = d["ratio"]
    plat = float(np.nanmedian(ratio[k >= 8]))
    psi_mean = meta["psi_mean"]
    psi_max = meta["psi_max"]
    sc = meta["supercritical"]
    rows.append({
        "tag": tag, "lambda": lam, "plateau": plat,
        "psi_mean": psi_mean, "psi_max": psi_max,
        "sc": sc,
        "plat_over_psimean": plat / (psi_mean / meta["nu"]),
        "plat_over_psimax": plat / (psi_max / meta["nu"]),
    })
    print(f"{tag}: lam={lam:.1e} plateau={plat:.3f} <Psi>={psi_mean:.3e} "
          f"Psi_max={psi_max:.3e} sup={sc:.3f} "
          f"plat/<Psi>={rows[-1]['plat_over_psimean']:.2f} "
          f"plat/Psi_max={rows[-1]['plat_over_psimax']:.2f}")

lam = np.array([r["lambda"] for r in rows])
plat = np.array([r["plateau"] for r in rows])
pm = np.array([r["psi_mean"] for r in rows])
pM = np.array([r["psi_max"] for r in rows])
nu = 1.0e-3

fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.9))

ax[0].semilogx(lam, np.abs(plat), "o-", color="C3",
               label=r"$\nu_{\rm eff}/\nu$ plateau")
ax[0].semilogx(lam, pm / nu, "s--", color="C0", label=r"$\langle\Psi\rangle/\nu$")
ax[0].semilogx(lam, pM / nu, "^--", color="C4", label=r"$\Psi_{\max}/\nu$")
ax[0].set_xlabel(r"$\lambda$")
ax[0].set_ylabel(r"$|P_\Psi|/|P_\nu|$")
ax[0].set_title("(a) plateau vs Psi level", fontsize=10)
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.25)

ax[1].loglog(pm / nu, np.abs(plat), "o", ms=8, color="C2",
             label=r"$\langle\Psi\rangle/\nu$")
ax[1].loglog(pM / nu, np.abs(plat), "^", ms=8, color="C4",
             label=r"$\Psi_{\max}/\nu$")
lo = np.array([0.25, 3.2])
ax[1].loglog(lo, lo, "k:", lw=1)
ax[1].set_xlim(0.25, 3.2)
ax[1].set_ylim(0.25, 3.2)
ax[1].set_xlabel("Psi level / nu")
ax[1].set_ylabel(r"$\nu_{\rm eff}/\nu$ plateau")
ax[1].set_title("(b) plateau against Psi level", fontsize=10)
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.25)

fig.tight_layout()
p = Path(__file__).resolve().parent / "figures" / "lambda_scan.png"
p.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(p, dpi=160)
print("figure ->", p)

with open(OUT / "lambda_scan.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)
