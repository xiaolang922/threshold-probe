#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot the shell-resolved feedback budget P_fb(k) against viscous P_nu(k).

Panels
  (a) fb/|nu| per shell: 1.0 means the feedback acts exactly like a second
      viscosity of the same strength; a "band" would be a local hump.
  (b) |P_fb| and |P_nu| on log-log: if the curves are parallel, the extra
      term is a k^2 operator with a k-independent coefficient.
  (c) mean Psi spectrum: shows where the feedback field lives.
"""

import os
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("BUDGET_OUT", str(HERE / "dpsi_budget_out")))
FIG = Path(os.environ.get("BUDGET_FIG", str(HERE / "figures" / "dpsi_budget_gap.png")))

SETS = [
    ("lam1e3", r"$48^3$, $\lambda=10^{-3}$", r"$48^3\ \lambda=10^{-3}$", "C3"),
    ("lam1e4", r"$48^3$, $\lambda=10^{-4}$", r"$48^3\ \lambda=10^{-4}$", "C0"),
    ("lam1e3_N128", r"$128^3$, $\lambda=10^{-3}$", r"$128^3\ \lambda=10^{-3}$", "C2"),
]

fig, ax = plt.subplots(1, 3, figsize=(13.6, 4.1))

summary = {}

for tag, label, label_s, c in SETS:
    d = np.load(OUT / f"budget_{tag}.npz")
    k = d["k"]
    fb = d["p_fb"]
    nu = d["p_nu"]
    e = d["e_w"]
    psi = d["psi_spec"]

    ratio = np.where(np.abs(nu) > 0, fb / np.abs(nu), np.nan)

    ax[0].semilogx(k, ratio, "o-", ms=3.2, lw=1.4, color=c, label=label)
    ax[1].loglog(k, np.abs(fb), "o-", ms=3.2, lw=1.4, color=c,
                 label=label_s)
    ax[1].loglog(k, np.abs(nu), "--", lw=1.1, color=c, alpha=0.55)

    ax[2].loglog(k, psi / psi.sum(), "o-", ms=3, lw=1.3, color=c,
                 label=label_s)

    # plateau = mean ratio over the upper half of the active band
    hi = k >= 8
    plateau = float(np.nanmedian(ratio[hi]))
    summary[tag] = {
        "plateau_fb_over_nu": plateau,
        "min_ratio": float(np.nanmin(ratio)),
        "max_ratio": float(np.nanmax(ratio)),
        "k_of_min": float(k[np.nanargmin(ratio)]),
        "k_of_max": float(k[np.nanargmax(ratio)]) ,
        "any_positive_shell": bool(np.any(fb > 0)),
    }

    ax[0].axhline(plateau, color=c, lw=0.7, ls=":", alpha=0.7)

ax[0].axhline(1.0, color="k", lw=0.9, ls=":")
ax[0].set_xlabel(r"$k$")
ax[0].set_ylabel(r"$P_\Psi(k)\,/\,|P_\nu(k)|$")
ax[0].set_title("(a) feedback work relative to viscous work", fontsize=10)
ax[0].legend(fontsize=8, loc="lower right")
ax[0].grid(alpha=0.25)

ax[1].set_xlabel(r"$k$")
ax[1].set_ylabel(r"$|P(k)|$")
ax[1].set_title("(b) absolute work, solid: feedback, dashed: viscous", fontsize=10)
ax[1].legend(fontsize=8, loc="lower left")
ax[1].grid(alpha=0.25)

ax[2].set_xlabel(r"$k$")
ax[2].set_ylabel(r"$\langle |\hat\Psi_k|^2\rangle / \sum$")
ax[2].set_title("(c) where the Psi field lives", fontsize=10)
ax[2].legend(fontsize=8, loc="lower left")
ax[2].grid(alpha=0.25)

for a in ax:
    a.set_xlim(0.9, 75)

fig.suptitle("48$^3$ and 128$^3$, lap feedback $+\\Psi\\nabla^2\\omega$, static $Q_c$ (p95), t=2-6",
             fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(FIG, dpi=160)
print("figure ->", FIG)

with open(OUT / "budget_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)

for tag, s in summary.items():
    print(tag, s)


