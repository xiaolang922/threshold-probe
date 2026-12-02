#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
3D Pseudo-spectral Navier-Stokes + Psi threshold feedback
versus pure Navier-Stokes.

Google Colab T4 / CuPy with NumPy fallback.
N=128, 2/3 dealiasing, RK4, adaptive CFL timestep.
Checkpoint / resume, 3 thresholds x 8 random-phase ensembles.
"""

import os
import json
import time
import argparse
import warnings
from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    plt = None
    HAS_MPL = False


# ============================================================
# Configuration
# ============================================================

N = int(os.environ.get("NSP_N", "128"))
L = 2.0 * np.pi

NU = float(os.environ.get("NSP_NU", "1.0e-3"))
D_PSI = float(os.environ.get("NSP_DPSI", "1.0e-2"))
R_PSI = float(os.environ.get("NSP_R", "1.0"))
MU_PSI = float(os.environ.get("NSP_MU", "0.1"))
BETA_PSI = float(os.environ.get("NSP_BETA", "1.0"))
LAMBDA_PSI = float(os.environ.get("NSP_LAMBDA", "0.1"))

# Feedback operator and threshold bookkeeping.
#   NSP_FBMODE = omega  ->  -Psi * omega          (original pointwise damping)
#                lap    ->  -Psi * lap(omega)      (k^2-weighted, spectral form)
#   NSP_QCMODE = static -> Q_c fixed at the initial |omega|^2 quantile
#                dynamic-> Q_c re-quantiled on the live field every NSP_QCEVERY steps
FEEDBACK_MODE = os.environ.get("NSP_FBMODE", "omega").lower()
QC_MODE = os.environ.get("NSP_QCMODE", "static").lower()
QC_EVERY = int(os.environ.get("NSP_QCEVERY", "20"))
FEEDBACK_CFL = float(os.environ.get("NSP_FBCFL", "0.5"))

CFL = 0.35
DIFFUSION_CFL = 2.0
DT_MAX = float(os.environ.get("NSP_DTMAX", "0.01"))
DT_MIN = 1.0e-7

T_FINAL = float(os.environ.get("NSP_TFINAL", "6.0"))
MAX_STEPS = 2_000_000

SAVE_EVERY = 50
CHECKPOINT_EVERY = 50

QUANTILES = tuple(int(v) for v in os.environ.get("NSP_QUANTILES", "85,95,99").split(","))
ENSEMBLES = int(os.environ.get("NSP_ENSEMBLES", "8"))

U_RMS = 1.0
INITIAL_K_MIN = 2.0
INITIAL_K_MAX = 5.0

OUTPUT_DIR = Path("ns_psi_results")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

SEED_BASE = 20261201


# ============================================================
# Backend
# ============================================================

try:
    import cupy as cp
    xp = cp
    GPU_AVAILABLE = True
    print("Backend: CuPy")
except Exception:
    xp = np
    cp = None
    GPU_AVAILABLE = False
    print("Backend: NumPy")


def to_cpu(a):
    if GPU_AVAILABLE and isinstance(a, cp.ndarray):
        return cp.asnumpy(a)
    return np.asarray(a)


def synchronize():
    if GPU_AVAILABLE:
        cp.cuda.Stream.null.synchronize()


def fftn(a):
    return xp.fft.fftn(a, axes=(-3, -2, -1))


def ifftn(a):
    return xp.fft.ifftn(a, axes=(-3, -2, -1)).real


# ============================================================
# Spectral grid
# ============================================================

def build_grid(n, length):

    k1 = 2.0 * np.pi * np.fft.fftfreq(n, d=length / n)

    kx, ky, kz = np.meshgrid(
        k1, k1, k1, indexing="ij"
    )

    kx = xp.asarray(kx)
    ky = xp.asarray(ky)
    kz = xp.asarray(kz)

    k2 = kx**2 + ky**2 + kz**2
    kabs = xp.sqrt(k2)

    mask = (
        (xp.abs(kx) <= n / 3.0)
        & (xp.abs(ky) <= n / 3.0)
        & (xp.abs(kz) <= n / 3.0)
    )

    mask = mask.astype(xp.float64)

    inv_k2 = xp.zeros_like(k2)
    inv_k2[k2 > 0] = 1.0 / k2[k2 > 0]

    return {
        "kx": kx,
        "ky": ky,
        "kz": kz,
        "k2": k2,
        "kabs": kabs,
        "inv_k2": inv_k2,
        "mask": mask,
        "dx": length / n,
    }


GRID = build_grid(N, L)

KX = GRID["kx"]
KY = GRID["ky"]
KZ = GRID["kz"]
K2 = GRID["k2"]
KABS = GRID["kabs"]
INV_K2 = GRID["inv_k2"]
MASK = GRID["mask"]
DX = GRID["dx"]

NORM_FFT = float(N**6)


# ============================================================
# Spectral operators
# ============================================================

def spectral_derivative(f_hat, k):
    return 1j * k * f_hat


def project_velocity(u_hat):

    div_hat = (
        KX * u_hat[0]
        + KY * u_hat[1]
        + KZ * u_hat[2]
    )

    # Here div_hat is k . u_hat (no factor of i), so the projection
    # subtracts k * (k . u) / |k|^2 with no phase factor.
    correction = div_hat * INV_K2

    u_hat[0] -= KX * correction
    u_hat[1] -= KY * correction
    u_hat[2] -= KZ * correction

    u_hat *= MASK

    return u_hat


def velocity_from_vorticity(w_hat):

    # Biot-Savart inversion in Fourier space.
    # u_hat = i*k x omega_hat / |k|^2

    u_hat = xp.empty_like(w_hat)

    u_hat[0] = 1j * (
        KY * w_hat[2] - KZ * w_hat[1]
    ) * INV_K2

    u_hat[1] = 1j * (
        KZ * w_hat[0] - KX * w_hat[2]
    ) * INV_K2

    u_hat[2] = 1j * (
        KX * w_hat[1] - KY * w_hat[0]
    ) * INV_K2

    return project_velocity(u_hat)


def vorticity_from_velocity(u_hat):

    w_hat = xp.empty_like(u_hat)

    w_hat[0] = 1j * (
        KY * u_hat[2] - KZ * u_hat[1]
    )

    w_hat[1] = 1j * (
        KZ * u_hat[0] - KX * u_hat[2]
    )

    w_hat[2] = 1j * (
        KX * u_hat[1] - KY * u_hat[0]
    )

    return w_hat * MASK


def real_vector(f_hat):
    return xp.stack([ifftn(f_hat[i]) for i in range(3)])


def spectral_vector(f):
    return fftn(f) * MASK


def curl_hat(f_hat):

    out = xp.empty_like(f_hat)

    out[0] = 1j * (
        KY * f_hat[2] - KZ * f_hat[1]
    )

    out[1] = 1j * (
        KZ * f_hat[0] - KX * f_hat[2]
    )

    out[2] = 1j * (
        KX * f_hat[1] - KY * f_hat[0]
    )

    return out


# ============================================================
# Initial condition: random-phase divergence-free field
# ============================================================

def initial_condition(seed):

    rng = np.random.default_rng(seed)

    u = rng.standard_normal((3, N, N, N))

    u_hat = spectral_vector(xp.asarray(u, dtype=xp.float64))

    u_hat = project_velocity(u_hat)

    shell = (
        (KABS >= INITIAL_K_MIN)
        & (KABS <= INITIAL_K_MAX)
    )

    u_hat *= shell

    # Remove the zero mode.
    u_hat[:, 0, 0, 0] = 0.0

    u = real_vector(u_hat)

    rms = xp.sqrt(xp.mean(u**2))

    u *= U_RMS / (rms + 1.0e-30)

    u_hat = spectral_vector(u)

    u_hat = project_velocity(u_hat)

    w_hat = vorticity_from_velocity(u_hat)

    return u_hat, w_hat


# ============================================================
# Psi threshold and initial state
# ============================================================

def initial_vorticity_energy(w_hat):

    w = real_vector(w_hat)

    q = xp.sum(w**2, axis=0)

    return w, q


def get_thresholds(q):

    q_cpu = to_cpu(q)

    return {
        p: float(np.percentile(q_cpu, p))
        for p in QUANTILES
    }


# ============================================================
# Coupled equations
# ============================================================

def rhs(w_hat, psi_hat, qc, feedback=True, H=None):

    w = real_vector(w_hat)

    u_hat = velocity_from_vorticity(w_hat)
    u = real_vector(u_hat)

    psi = ifftn(psi_hat)

    q = xp.sum(w**2, axis=0)

    if H is None:
        H = (q > qc).astype(xp.float64)

    # Vorticity equation:
    #
    # omega_t = curl(u x omega) + nu*lap(omega) - Psi*omega
    #
    # The feedback is implemented directly in vorticity form.
    #
    # Normalization:
    # If the alternative convention is
    #     -Psi*|omega|^2
    # as a scalar dissipation density, the corresponding
    # vector vorticity damping is -Psi*omega.
    #
    # Its contraction with omega gives
    #     omega . (-Psi*omega) = -Psi*|omega|^2.
    #
    # No extra curl(Psi) cross u term is introduced.

    uxw = xp.empty_like(w)

    uxw[0] = u[1] * w[2] - u[2] * w[1]
    uxw[1] = u[2] * w[0] - u[0] * w[2]
    uxw[2] = u[0] * w[1] - u[1] * w[0]

    nonlinear_hat = curl_hat(spectral_vector(uxw))

    dw_hat = nonlinear_hat - NU * K2 * w_hat

    if feedback:
        if FEEDBACK_MODE == "lap":
            # omega_t += Psi*lap(omega).  This is a viscous-type damping whose
            # coefficient is the threshold-activated field instead of a constant:
            # rate = Psi k^2, so low k is barely touched and high k is cut.
            # Note the sign: -Psi*lap(omega) would be an anti-damping term.
            lap_w = real_vector(-K2 * w_hat)
            dw_hat += spectral_vector(psi[None, ...] * lap_w)
        else:
            # -Psi*omega: a wavenumber-independent local damping rate.
            dw_hat -= spectral_vector(psi[None, ...] * w)

    dw_hat *= MASK

    # Psi equation:
    #
    # Psi_t = D*lap(Psi)
    #       + r*H*Psi - mu*Psi
    #       - beta*Psi^3 + lambda*H

    dpsi = (
        -D_PSI * K2 * psi_hat
        + R_PSI * fftn(H * psi)
        - MU_PSI * psi_hat
        - BETA_PSI * fftn(psi**3)
        + LAMBDA_PSI * fftn(H)
    )

    dpsi *= MASK

    if not feedback:
        # Pure NS comparison: Psi is identically zero.
        dpsi[...] = 0.0

    return dw_hat, dpsi


# ============================================================
# RK4
# ============================================================

def rk4_step(w_hat, psi_hat, qc, dt, feedback):

    # Freeze the threshold indicator at the start of the step.  H = 1(q>qc)
    # is discontinuous, so re-evaluating it inside every RK4 stage reduces
    # the local order to ~1 across the threshold surface and lets cells
    # chatter around q = qc.
    q0 = xp.sum(real_vector(w_hat) ** 2, axis=0)
    H0 = (q0 > qc).astype(xp.float64)

    k1w, k1p = rhs(w_hat, psi_hat, qc, feedback, H0)

    k2w, k2p = rhs(
        w_hat + 0.5 * dt * k1w,
        psi_hat + 0.5 * dt * k1p,
        qc,
        feedback,
        H0,
    )

    k3w, k3p = rhs(
        w_hat + 0.5 * dt * k2w,
        psi_hat + 0.5 * dt * k2p,
        qc,
        feedback,
        H0,
    )

    k4w, k4p = rhs(
        w_hat + dt * k3w,
        psi_hat + dt * k3p,
        qc,
        feedback,
        H0,
    )

    w_new = w_hat + (dt / 6.0) * (
        k1w + 2.0 * k2w + 2.0 * k3w + k4w
    )

    p_new = psi_hat + (dt / 6.0) * (
        k1p + 2.0 * k2p + 2.0 * k3p + k4p
    )

    w_new *= MASK
    p_new *= MASK

    # The damping -Psi*w can inject a nonzero mean vorticity: mean(Psi*w) is
    # generically nonzero, while k=0 vorticity is not representable as curl
    # of a periodic velocity.  velocity_from_vorticity ignores k=0, but q and
    # the threshold mask use the full field, so the drift would silently
    # contaminate H.
    w_new[:, 0, 0, 0] = 0.0

    return w_new, p_new


# ============================================================
# Adaptive timestep
# ============================================================

def adaptive_dt(w_hat, psi_hat):

    u_hat = velocity_from_vorticity(w_hat)
    u = real_vector(u_hat)

    umax = float(to_cpu(xp.max(xp.sqrt(xp.sum(u**2, axis=0)))))

    dt_cfl = CFL * DX / max(umax, 1.0e-12)

    max_diff = max(NU, D_PSI)

    kmax2 = float(to_cpu(xp.max(K2 * MASK)))

    dt_diff = (
        DIFFUSION_CFL / (max_diff * kmax2 + 1.0e-30)
    )

    psi_max = float(to_cpu(xp.max(xp.abs(ifftn(psi_hat)))))

    # Explicit RK4 reaction stability guard.  The vorticity equation carries
    # an extra local damping rate max|Psi| from the -Psi*w term; without it the
    # step is stable in the Psi equation but not in omega once Psi grows.
    reaction_rate = (
        abs(R_PSI) + abs(MU_PSI)
        + 3.0 * abs(BETA_PSI) * psi_max**2
        + psi_max
    )

    dt_reaction = (
        1.0 / max(reaction_rate, 1.0e-12)
    )

    # Explicit stability guard for the feedback term in the vorticity equation.
    # -Psi*w    -> rate = max|Psi|
    # -Psi*lap(w) -> rate = max|Psi| * k_max^2  (this is what blows up first)
    fb_rate = psi_max * (kmax2 if FEEDBACK_MODE == "lap" else 1.0)

    dt_feedback = FEEDBACK_CFL / max(fb_rate, 1.0e-12)

    dt = min(
        DT_MAX,
        dt_cfl,
        dt_diff,
        dt_reaction,
        dt_feedback,
    )

    return max(DT_MIN, dt)


# ============================================================
# Diagnostics
# ============================================================

def energy_spectrum(w_hat):

    u_hat = velocity_from_vorticity(w_hat)

    e_mode = 0.5 * xp.sum(xp.abs(u_hat)**2, axis=0) / NORM_FFT

    k_cpu = to_cpu(KABS).ravel()
    e_cpu = to_cpu(e_mode).ravel()

    # Bin every active mode.  The old clip to N//2+1 then sliced [:N//2+1]
    # silently dropped the overflow bin, and under 2/3 dealiasing the active
    # modes reach |k| ~ 0.577N > N/2, so the spectral tail was undercounted.
    kmax = int(round(float(to_cpu(xp.max(KABS * MASK)))))

    bins = np.rint(k_cpu).astype(np.int32)
    bins = np.clip(bins, 0, kmax)

    spectrum = np.bincount(
        bins,
        weights=e_cpu,
        minlength=kmax + 1,
    )

    return spectrum[:kmax + 1]


def diagnostics(w_hat, psi_hat, qc):

    w = real_vector(w_hat)
    psi = ifftn(psi_hat)

    q = xp.sum(w**2, axis=0)

    winf = float(
        to_cpu(xp.max(xp.sqrt(q)))
    )

    correlation = float(
        to_cpu(xp.mean(psi * q))
    )

    supercritical = float(
        to_cpu(xp.mean(q > qc))
    )

    spectrum = energy_spectrum(w_hat)

    return {
        "spectrum": spectrum,
        "winf": winf,
        "psi_w2": correlation,
        "supercritical": supercritical,
    }


# ============================================================
# Checkpointing
# ============================================================

def checkpoint_path(name):
    return CHECKPOINT_DIR / f"{name}.npz"


def save_checkpoint(
    name,
    w_hat,
    psi_hat,
    step,
    t,
    history,
):

    synchronize()

    path = checkpoint_path(name)
    tmp = path.with_suffix(".tmp.npz")

    np.savez_compressed(
        tmp,
        w_hat=to_cpu(w_hat),
        psi_hat=to_cpu(psi_hat),
        step=np.int64(step),
        t=np.float64(t),
        history=np.array(history, dtype=object),
    )

    os.replace(tmp, path)


def load_checkpoint(name):

    path = checkpoint_path(name)

    if not path.exists():
        return None

    data = np.load(path, allow_pickle=True)

    return (
        xp.asarray(data["w_hat"]),
        xp.asarray(data["psi_hat"]),
        int(data["step"]),
        float(data["t"]),
        list(data["history"]),
    )


# ============================================================
# Trajectory runner
# ============================================================

def run_trajectory(
    name,
    seed,
    qc,
    feedback,
    qc_percentile=None,
):

    resumed = load_checkpoint(name)

    if resumed is None:

        _, w_hat = initial_condition(seed)

        psi_hat = xp.zeros(
            (N, N, N),
            dtype=xp.complex128,
        )

        step = 0
        t = 0.0
        history = []

    else:

        w_hat, psi_hat, step, t, history = resumed

        print(
            f"Resume {name}: step={step}, t={t:.6f}"
        )

    start_time = time.time()

    while t < T_FINAL and step < MAX_STEPS:

        if (
            QC_MODE == "dynamic"
            and feedback
            and qc_percentile is not None
            and step > 0
            and step % QC_EVERY == 0
        ):
            q_now = xp.sum(real_vector(w_hat) ** 2, axis=0)
            qc = float(xp.percentile(q_now, qc_percentile))

        dt = adaptive_dt(w_hat, psi_hat)

        dt = min(dt, T_FINAL - t)

        w_hat, psi_hat = rk4_step(
            w_hat,
            psi_hat,
            qc,
            dt,
            feedback,
        )

        t += dt
        step += 1

        if not bool(to_cpu(xp.isfinite(xp.max(xp.abs(w_hat))))) or not bool(
            to_cpu(xp.isfinite(xp.max(xp.abs(psi_hat))))
        ):
            raise FloatingPointError(
                f"Non-finite state: {name} at step {step}"
            )

        if step % SAVE_EVERY == 0:

            d = diagnostics(w_hat, psi_hat, qc)

            history.append({
                "step": step,
                "time": t,
                "dt": dt,
                "spectrum": d["spectrum"],
                "winf": d["winf"],
                "psi_w2": d["psi_w2"],
                "supercritical": d["supercritical"],
            })

            print(
                f"{name} | step={step:7d} "
                f"t={t:.5f} dt={dt:.3e} "
                f"||w||inf={d['winf']:.5e} "
                f"<Psi*w2>={d['psi_w2']:.5e} "
                f"supercritical={d['supercritical']:.5f}"
            )

        if step % CHECKPOINT_EVERY == 0:

            save_checkpoint(
                name,
                w_hat,
                psi_hat,
                step,
                t,
                history,
            )

    save_checkpoint(
        name,
        w_hat,
        psi_hat,
        step,
        t,
        history,
    )

    elapsed = time.time() - start_time

    print(
        f"Finished {name}: "
        f"steps={step}, t={t:.6f}, "
        f"elapsed={elapsed:.1f}s"
    )

    return history


# ============================================================
# Export trajectory
# ============================================================

def export_history(name, history):

    if not history:
        warnings.warn(f"No diagnostics available: {name}")
        return

    path = OUTPUT_DIR / f"{name}.npz"

    times = np.array([x["time"] for x in history])
    steps = np.array([x["step"] for x in history])
    dts = np.array([x["dt"] for x in history])

    spectra = np.stack([
        x["spectrum"] for x in history
    ])

    winf = np.array([
        x["winf"] for x in history
    ])

    psi_w2 = np.array([
        x["psi_w2"] for x in history
    ])

    supercritical = np.array([
        x["supercritical"] for x in history
    ])

    np.savez_compressed(
        path,
        times=times,
        steps=steps,
        dt=dts,
        E_k=spectra,
        winf=winf,
        psi_w2=psi_w2,
        supercritical_fraction=supercritical,
    )


# ============================================================
# Ensemble orchestration
# ============================================================

def run_all():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = {
        "N": N,
        "L": L,
        "nu": NU,
        "D_PSI": D_PSI,
        "r_PSI": R_PSI,
        "mu_PSI": MU_PSI,
        "beta_PSI": BETA_PSI,
        "lambda_PSI": LAMBDA_PSI,
        "quantiles": QUANTILES,
        "ensembles": ENSEMBLES,
        "gpu": GPU_AVAILABLE,
    }

    with open(
        OUTPUT_DIR / "manifest.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(manifest, f, indent=2)

    all_histories = {}

    for ensemble in range(ENSEMBLES):

        seed = SEED_BASE + ensemble

        print("\n" + "=" * 70)
        print(f"ENSEMBLE {ensemble + 1}/{ENSEMBLES}")
        print("=" * 70)

        u_hat, w_hat = initial_condition(seed)

        w, q = initial_vorticity_energy(w_hat)

        thresholds = get_thresholds(q)

        print("Thresholds:", thresholds)

        # Pure NS is shared across all three threshold groups.
        pure_name = f"pure_seed_{ensemble:02d}"

        pure_history = run_trajectory(
            name=pure_name,
            seed=seed,
            qc=0.0,
            feedback=False,
        )

        export_history(pure_name, pure_history)

        all_histories[pure_name] = pure_history

        del u_hat, w_hat, w, q

        if GPU_AVAILABLE:
            cp.get_default_memory_pool().free_all_blocks()

        for percentile in QUANTILES:

            qc = thresholds[percentile]

            name = (
                f"feedback_q{percentile}_"
                f"seed_{ensemble:02d}"
            )

            _, w_hat = initial_condition(seed)

            feedback_history = run_trajectory(
                name=name,
                seed=seed,
                qc=qc,
                feedback=True,
                qc_percentile=percentile,
            )

            export_history(name, feedback_history)

            all_histories[name] = feedback_history

            del w_hat

            if GPU_AVAILABLE:
                cp.get_default_memory_pool().free_all_blocks()

    return all_histories


# ============================================================
# Aggregation
# ============================================================

def load_export(name):

    path = OUTPUT_DIR / f"{name}.npz"

    if not path.exists():
        return None

    return dict(np.load(path))


def ensemble_mean_spectrum(names):

    arrays = []

    for name in names:

        data = load_export(name)

        if data is None:
            continue

        arrays.append(data["E_k"])

    if not arrays:
        return None

    min_steps = min(len(x) for x in arrays)

    arrays = np.stack([
        x[:min_steps] for x in arrays
    ])

    return np.mean(arrays, axis=0)


def final_spectrum(names):

    arrays = []

    for name in names:

        data = load_export(name)

        if data is None or len(data["E_k"]) == 0:
            continue

        arrays.append(data["E_k"][-1])

    if not arrays:
        return None

    return np.mean(np.stack(arrays), axis=0)


def peak_wavenumber(spectrum):

    if spectrum is None or len(spectrum) < 2:
        return np.nan

    return int(np.argmax(spectrum[1:]) + 1)


def k_star_from_ratio(feedback, pure, cut=0.75, k_min=2):

    # First wavenumber at or above k_min whose ratio drops below `cut`.
    # This is the dip onset the prediction is written about, not the peak.

    if feedback is None or pure is None:
        return np.nan

    n = min(len(feedback), len(pure))

    ratio = feedback[:n] / np.maximum(pure[:n], 1.0e-30)

    for k in range(k_min, n):
        if ratio[k] < cut:
            return int(k)

    return np.nan


# ============================================================
# Plot 1: E(k), log-log
# ============================================================

def plot_energy_spectra():

    plt.figure(figsize=(10, 7))

    pure_names = [
        f"pure_seed_{i:02d}"
        for i in range(ENSEMBLES)
    ]

    pure = final_spectrum(pure_names)

    if pure is not None:

        k = np.arange(len(pure))

        plt.loglog(
            k[1:],
            pure[1:],
            linewidth=2.5,
            label="Pure NS",
        )

    for percentile in QUANTILES:

        names = [
            f"feedback_q{percentile}_seed_{i:02d}"
            for i in range(ENSEMBLES)
        ]

        spec = final_spectrum(names)

        if spec is None:
            continue

        k = np.arange(len(spec))

        plt.loglog(
            k[1:],
            spec[1:],
            linewidth=2,
            label=f"Psi feedback Q{percentile}",
        )

    plt.xlabel("Wavenumber k")
    plt.ylabel("E(k)")
    plt.title("3D Navier-Stokes Energy Spectrum")
    plt.grid(True, which="both", alpha=0.25)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "01_energy_spectrum.png",
        dpi=180,
    )

    plt.close()


# ============================================================
# Plot 2: feedback / pure NS ratio
# ============================================================

def plot_spectrum_ratios():

    plt.figure(figsize=(10, 7))

    pure_names = [
        f"pure_seed_{i:02d}"
        for i in range(ENSEMBLES)
    ]

    pure = final_spectrum(pure_names)

    if pure is None:
        return

    k = np.arange(len(pure))

    for percentile in QUANTILES:

        names = [
            f"feedback_q{percentile}_seed_{i:02d}"
            for i in range(ENSEMBLES)
        ]

        feedback = final_spectrum(names)

        if feedback is None:
            continue

        ratio = feedback / np.maximum(pure, 1.0e-30)

        plt.semilogy(
            k[1:],
            ratio[1:],
            linewidth=2,
            label=f"Q{percentile}",
        )

    plt.axhline(
        1.0,
        linestyle="--",
        linewidth=1,
        color="black",
    )

    plt.xlabel("Wavenumber k")
    plt.ylabel("E_feedback(k) / E_pureNS(k)")
    plt.title("Spectral Energy Ratio")
    plt.grid(True, which="both", alpha=0.25)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "02_spectrum_ratio.png",
        dpi=180,
    )

    plt.close()


# ============================================================
# Plot 3: k* table
# ============================================================

def make_kstar_table():

    rows = []

    pure_names = [
        f"pure_seed_{i:02d}"
        for i in range(ENSEMBLES)
    ]

    pure = final_spectrum(pure_names)

    rows.append({
        "Qc_percentile": "Pure NS",
        "k_star": peak_wavenumber(pure),
    })

    for percentile in QUANTILES:

        names = [
            f"feedback_q{percentile}_seed_{i:02d}"
            for i in range(ENSEMBLES)
        ]

        spectrum = final_spectrum(names)

        rows.append({
            "Qc_percentile": str(percentile),
            "k_star": k_star_from_ratio(spectrum, pure),
        })

    with open(
        OUTPUT_DIR / "kstar_table.csv",
        "w",
        encoding="utf-8",
    ) as f:

        f.write("Qc_percentile,k_dip\n")

        for row in rows:
            f.write(
                f"{row['Qc_percentile']},"
                f"{row['k_star']}\n"
            )

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.axis("off")

    table = ax.table(
        cellText=[
            [r["Qc_percentile"], r["k_star"]]
            for r in rows
        ],
        colLabels=["Qc percentile", "k_dip"],
        loc="center",
        cellLoc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.4, 1.8)

    ax.set_title(
        "Dip Onset Wavenumber k_dip",
        pad=20,
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "03_kstar_table.png",
        dpi=180,
    )

    plt.close()


# ============================================================
# Main
# ============================================================

def main():

    global OUTPUT_DIR, CHECKPOINT_DIR

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=str(OUTPUT_DIR),
    )

    args = parser.parse_args()

    OUTPUT_DIR = Path(args.output)
    CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("3D NS + Psi Threshold Feedback")
    print("=" * 70)
    print(f"N                 : {N}")
    print(f"Dealiasing        : 2/3 rule")
    print(f"Time integrator   : RK4")
    print(f"GPU               : {GPU_AVAILABLE}")
    print(f"Quantiles         : {QUANTILES}")
    print(f"Ensembles         : {ENSEMBLES}")
    print(f"Final time        : {T_FINAL}")
    print(f"Feedback mode     : {FEEDBACK_MODE}  (Psi*omega | Psi*lap(omega))")
    print(f"Qc mode           : {QC_MODE}  (every {QC_EVERY} steps if dynamic)")
    print(f"Psi params        : nu={NU:g} D={D_PSI:g} r={R_PSI:g} mu={MU_PSI:g} beta={BETA_PSI:g} lambda={LAMBDA_PSI:g}")
    print(f"Output            : {OUTPUT_DIR}")
    print("=" * 70)

    run_all()

    if HAS_MPL:
        plot_energy_spectra()
        plot_spectrum_ratios()
        make_kstar_table()
    else:
        print("matplotlib unavailable: figures and k* table skipped.")

    print("\nAll trajectories and figures completed.")
    print(f"Results: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
