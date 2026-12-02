#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
D_Psi(k) budget: shell-resolved work done by the threshold feedback term
                on vorticity energy, versus viscous work.

omega equation (lap mode, sign already corrected):
    omega_t = curl(u x omega) + nu*lap(omega) + Psi*lap(omega)

For each shell k, define the instantaneous transfer rate
    P_fb(k) = sum_{|k'| in shell} Re[ conj(omega_hat) . F_hat ] / N^6
with F_hat the spectral feedback term.  Viscous counterpart
    P_nu(k) = sum_{|k'| in shell} (-nu k^2) |omega_hat|^2 / N^6 < 0.

Both are shell-resolved d/dt of 1/2|omega_hat|^2.  Negative P_fb on a
band means a genuine extra dissipation band; positive means injection.

Reuses the simulation module so the operator, mask, threshold and RK4
are exactly the ones used in the 48^3 / 128^3 campaigns.
"""

import os
import json
import time
import importlib.util
from pathlib import Path

import numpy as np

os.environ.setdefault("NSP_N", "48")
os.environ.setdefault("NSP_TFINAL", "6.0")

HERE = Path(__file__).resolve().parent

SRC = os.environ.get("NSP_SRC") or str(HERE / "gpt_ns_psi_colab.py")

spec = importlib.util.spec_from_file_location("nsmod", SRC)
ns = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ns)

xp = ns.xp

TAG = os.environ.get("BUDGET_TAG", "lam1e3")
SEED = int(os.environ.get("BUDGET_SEED", "20261201"))
T_STAT = float(os.environ.get("BUDGET_TSTAT", "2.0"))
EVERY = int(os.environ.get("BUDGET_EVERY", "20"))
OUTDIR = Path(os.environ.get("BUDGET_OUT", str(HERE / "dpsi_budget_out")))
OUTDIR.mkdir(parents=True, exist_ok=True)


def shell_index():
    kcpu = ns.to_cpu(ns.KABS).ravel()
    active = ns.to_cpu(ns.MASK).ravel() > 0
    kmax = int(round(float(kcpu[active].max())))
    idx = np.rint(kcpu).astype(np.int32)
    idx = np.clip(idx, 0, kmax + 1)
    # modes outside the 2/3 dealiasing mask are parked in an overflow bin
    idx = np.where(active, idx, kmax + 1)
    return idx, kmax


B, KMAX = shell_index()


def bin_shell(val):
    out = np.bincount(B, weights=val, minlength=KMAX + 2)
    return out[1:KMAX + 1]


def measure(w_hat, psi_hat, qc):
    w = ns.real_vector(w_hat)
    psi = ns.ifftn(psi_hat)

    q = xp.sum(w ** 2, axis=0)
    H = (q > qc).astype(xp.float64)

    lap_w = ns.real_vector(-ns.K2 * w_hat)
    F_hat = ns.spectral_vector(psi[None, ...] * lap_w)

    dot = xp.zeros_like(F_hat[0])
    for i in range(3):
        dot += xp.real(xp.conj(w_hat[i]) * F_hat[i])

    nu_dot = -ns.NU * ns.K2 * xp.sum(xp.abs(w_hat) ** 2, axis=0)

    p_fb = ns.to_cpu(xp.real(dot)).ravel() / ns.NORM_FFT
    p_nu = ns.to_cpu(nu_dot).ravel() / ns.NORM_FFT

    e_w = ns.to_cpu(xp.sum(xp.abs(w_hat) ** 2, axis=0)).ravel() / ns.NORM_FFT

    psi_hat_cpu = ns.to_cpu(psi_hat)

    # gradient-energy share inside the supercritical region:
    #   g = int_H |grad omega|^2 / int |grad omega|^2
    # and the conditional mean of Psi there.  These give the analytic
    # decomposition of the high-k plateau, see docs.
    grad_sq = xp.zeros_like(q)
    dw = []
    for i in range(3):
        row = []
        for kk in (ns.KX, ns.KY, ns.KZ):
            g = ns.ifftn(1j * kk * w_hat[i])
            row.append(g)
            grad_sq += g ** 2
        dw.append(row)

    # exact identity (Parseval + integration by parts):
    #   sum_k P_Psi(k) = -int Psi|grad w|^2  -  int w (grad Psi . grad w)
    # i.e. an AMPLITUDE term A and a GRADIENT-CROSS term C.  The plateau is
    # (A + C)/(nu int |grad w|^2); C is the fingerprint of the threshold
    # gate, which makes Psi non-smooth across the q = Qc surface.
    A_int = float(ns.to_cpu(xp.mean(psi * grad_sq)))
    # cross term evaluated with real-space finite differences (robust):
    #   C = - int w . (grad Psi . grad w)
    psi_np = ns.to_cpu(psi)
    w_np = ns.to_cpu(w)
    dps = np.gradient(psi_np)
    dws = [np.gradient(w_np[i]) for i in range(3)]
    C_int = 0.0
    for i in range(3):
        for j in range(3):
            C_int -= float(np.mean(w_np[i] * dps[j] * dws[i][j]))
    G_int = float(ns.to_cpu(xp.mean(grad_sq)))

    if os.environ.get("BUDGET_DBG"):
        ss = 0.0
        for i in range(3):
            w_i = ns.ifftn(w_hat[i])
            lp = ns.ifftn(-ns.K2 * w_hat[i])
            ss += float(ns.to_cpu(xp.mean(w_i * psi * lp)))
        tot = float(np.sum(p_fb)) / float(np.sum(p_nu))
        print(f"[DBG] mean(w*Psi*lapw)={ss:.4e} -(A+C)={-(A_int + C_int):.4e} "
              f"shell_ratio={tot:.4f} A+C over nuG={(A_int + C_int) / ns.NU / G_int:.4f}")

    g_share = float(ns.to_cpu(
        xp.mean(H * grad_sq) / (xp.mean(grad_sq) + 1e-30)))
    psi_H = float(ns.to_cpu(
        xp.mean(H * psi) / (xp.mean(H) + 1e-30)))
    psi_E = float(ns.to_cpu(
        xp.mean(psi * q) / (xp.mean(q) + 1e-30)))

    # the plateau is set by the Psi seen by the HIGH-k vorticity itself:
    # weight = |omega_{k>8}|^2 field.  This is the spectral-to-physical
    # counterpart of the shell-wise ratio and should reproduce it.
    kmag = xp.sqrt(ns.K2)
    hf = (kmag > 8.0)
    w_hf = xp.zeros_like(q)
    for i in range(3):
        w_hf += ns.ifftn(w_hat[i] * hf) ** 2
    psi_HF = float(ns.to_cpu(
        xp.mean(psi * w_hf) / (xp.mean(w_hf) + 1e-30)))

    return {
        "p_fb": bin_shell(p_fb),
        "p_nu": bin_shell(p_nu),
        "e_w": bin_shell(e_w),
        "psi_hat": psi_hat_cpu,
        "supercritical": float(ns.to_cpu(xp.mean(H))),
        "psi_max": float(ns.to_cpu(xp.max(xp.abs(psi)))),
        "psi_mean": float(ns.to_cpu(xp.mean(psi))),
        "g_share": g_share,
        "psi_H": psi_H,
        "psi_E": psi_E,
        "psi_HF": psi_HF,
        "A_int": A_int / (G_int + 1e-30),
        "num": A_int,
        "den": G_int,
        "C_int": C_int / (G_int + 1e-30),
        "winf": float(ns.to_cpu(xp.sqrt(xp.max(q)))),
    }


def psi_spectrum(psi_hat_cpu):
    val = np.abs(psi_hat_cpu.ravel()) ** 2
    return bin_shell(val)


def main():
    start = time.time()

    _, w_hat = ns.initial_condition(SEED)
    psi_hat = xp.zeros((ns.N, ns.N, ns.N), dtype=xp.complex128)

    w0 = ns.real_vector(w_hat)
    q0 = xp.sum(w0 ** 2, axis=0)
    qc = float(xp.percentile(q0, 95))

    print(f"[{TAG}] N={ns.N} lambda={ns.LAMBDA_PSI} mu={ns.MU_PSI} "
          f"D={ns.D_PSI} nu={ns.NU} qc={qc:.4f}")

    step = 0
    t = 0.0

    acc_fb = np.zeros(KMAX)
    acc_nu = np.zeros(KMAX)
    acc_e = np.zeros(KMAX)
    acc_psi = np.zeros(KMAX)
    acc_sc = 0.0
    acc_pmax = 0.0
    acc_pmean = 0.0
    acc_winf = 0.0
    acc_g = 0.0
    acc_psiH = 0.0
    acc_psiE = 0.0
    acc_psiHF = 0.0
    acc_A = 0.0
    acc_C = 0.0
    acc_num = 0.0
    acc_den = 0.0
    n_acc = 0
    dts = []

    while t < ns.T_FINAL:
        dt = ns.adaptive_dt(w_hat, psi_hat)
        dt = min(dt, ns.T_FINAL - t)
        w_hat, psi_hat = ns.rk4_step(w_hat, psi_hat, qc, dt, True)
        t += dt
        step += 1
        dts.append(dt)

        if t >= T_STAT and step % EVERY == 0:
            m = measure(w_hat, psi_hat, qc)
            acc_fb += m["p_fb"]
            acc_nu += m["p_nu"]
            acc_e += m["e_w"]
            acc_psi += psi_spectrum(m["psi_hat"])
            acc_sc += m["supercritical"]
            acc_pmax += m["psi_max"]
            acc_pmean += m["psi_mean"]
            acc_winf += m["winf"]
            acc_g += m["g_share"]
            acc_psiH += m["psi_H"]
            acc_psiE += m["psi_E"]
            acc_psiHF += m["psi_HF"]
            acc_A += m["A_int"]
            acc_C += m["C_int"]
            acc_num += m["num"]
            acc_den += m["den"]
            n_acc += 1

        if step % 200 == 0:
            print(f"[{TAG}] step={step} t={t:.3f} dt={dt:.2e} "
                  f"samples={n_acc}", flush=True)

    if n_acc == 0:
        raise RuntimeError("no samples in statistical window; lower BUDGET_TSTAT")

    fb = acc_fb / n_acc
    nu_s = acc_nu / n_acc
    e_w = acc_e / n_acc
    psi_s = acc_psi / n_acc

    k = np.arange(1, KMAX + 1, dtype=float)

    ratio = np.where(np.abs(nu_s) > 0, fb / np.abs(nu_s), np.nan)
    # local rate coefficient: P(k) / (2 E(k)) gives an effective damping rate
    rate_fb = np.where(e_w > 0, fb / (2.0 * e_w), np.nan)
    rate_nu = np.where(e_w > 0, nu_s / (2.0 * e_w), np.nan)

    data = {
        "tag": TAG,
        "N": ns.N,
        "lambda": ns.LAMBDA_PSI,
        "mu": ns.MU_PSI,
        "D": ns.D_PSI,
        "nu": ns.NU,
        "qc": qc,
        "seed": SEED,
        "t_stat": T_STAT,
        "t_final": t,
        "steps": step,
        "samples": n_acc,
        "k": k,
        "p_fb": fb,
        "p_nu": nu_s,
        "e_w": e_w,
        "ratio_fb_over_nu": ratio,
        "rate_fb": rate_fb,
        "rate_nu": rate_nu,
        "psi_spec": psi_s,
        "supercritical": acc_sc / n_acc,
        "psi_max": acc_pmax / n_acc,
        "psi_mean": acc_pmean / n_acc,
        "winf": acc_winf / n_acc,
        "g_share": acc_g / n_acc,
        "psi_H": acc_psiH / n_acc,
        "psi_E": acc_psiE / n_acc,
        "psi_HF": acc_psiHF / n_acc,
        "A_int": acc_A / n_acc,
        "C_int": acc_C / n_acc,
        "psi_W": acc_num / (acc_den + 1e-30),
        "dt_median": float(np.median(dts)),
        "elapsed_s": time.time() - start,
    }

    np.savez_compressed(OUTDIR / f"budget_{TAG}.npz",
                        k=k, p_fb=fb, p_nu=nu_s, e_w=e_w,
                        psi_spec=psi_s, ratio=ratio,
                        rate_fb=rate_fb, rate_nu=rate_nu)

    with open(OUTDIR / f"budget_{TAG}.json", "w", encoding="utf-8") as f:
        json.dump({kk: vv for kk, vv in data.items()
                   if not isinstance(vv, np.ndarray)}, f,
                  ensure_ascii=False, indent=1)

    # ---- report --------------------------------------------------
    print()
    print(f"[{TAG}] t_final={t:.2f} steps={step} samples={n_acc} "
          f"elapsed={data['elapsed_s']:.1f}s")
    print(f"[{TAG}] ||w||inf={data['winf']:.3f} psi_max={data['psi_max']:.3e} psi_mean={data['psi_mean']:.3e} "
          f"supercritical={data['supercritical']:.4f}")

    frac_pos = float(np.mean(fb > 0))
    print(f"[{TAG}] shells with positive (injecting) P_fb: {frac_pos:.2f}")

    print(f"[{'k':>3} {'P_fb':>12} {'P_nu':>12} {'fb/|nu|':>9} {'rate_fb':>10}")
    for i in range(1, KMAX):
        print(f"{int(k[i-1]):>3d} {fb[i-1]:>12.4e} {nu_s[i-1]:>12.4e} "
              f"{ratio[i-1]:>9.3f} {rate_fb[i-1]:>10.3e}")

    # band test: is there a k-interval where fb/|nu| exceeds both neighbours?
    r = ratio[1:-1]
    if np.all(np.isfinite(r)) and len(r) >= 3:
        peak = int(np.nanargmax(r)) + 1
        print(f"[{TAG}] ratio peak at k={peak}: {r[peak-1]:.3f}")

    print(f"[{TAG}] arrays -> {OUTDIR}")


if __name__ == "__main__":
    main()






