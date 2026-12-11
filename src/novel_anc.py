"""Subband and robust variable-step FxLMS algorithms for ANC."""

from __future__ import annotations

import time
from typing import Any, Sequence

import numba
import numpy as np
from scipy import signal

from config import FS
from src.adaptive_core import siapkan_masukan_anc


@numba.njit(cache=True)
def loop_subband_numba(
    d: np.ndarray,
    h_s: np.ndarray,
    x1: np.ndarray,
    x2: np.ndarray,
    x3: np.ndarray,
    xp1: np.ndarray,
    xp2: np.ndarray,
    xp3: np.ndarray,
    m1: int,
    m2: int,
    m3: int,
    mu1: float,
    mu2: float,
    mu3: float,
    normalized: bool,
) -> tuple[np.ndarray, ...]:
    """Run the sample-wise three-band FxLMS update loop."""
    n_samples = len(d)
    w1 = np.zeros(m1, dtype=np.float64)
    w2 = np.zeros(m2, dtype=np.float64)
    w3 = np.zeros(m3, dtype=np.float64)
    xb1 = np.zeros(m1, dtype=np.float64)
    xb2 = np.zeros(m2, dtype=np.float64)
    xb3 = np.zeros(m3, dtype=np.float64)
    xpb1 = np.zeros(m1, dtype=np.float64)
    xpb2 = np.zeros(m2, dtype=np.float64)
    xpb3 = np.zeros(m3, dtype=np.float64)
    sec_buf = np.zeros(len(h_s), dtype=np.float64)
    y = np.full(n_samples, np.nan, dtype=np.float64)
    y_sec = np.full(n_samples, np.nan, dtype=np.float64)
    e = np.full(n_samples, np.nan, dtype=np.float64)
    w_norm_hist = np.full(n_samples, np.nan, dtype=np.float64)
    diverged = False

    for n in range(n_samples):
        for i in range(m1 - 1, 0, -1):
            xb1[i], xpb1[i] = xb1[i - 1], xpb1[i - 1]
        for i in range(m2 - 1, 0, -1):
            xb2[i], xpb2[i] = xb2[i - 1], xpb2[i - 1]
        for i in range(m3 - 1, 0, -1):
            xb3[i], xpb3[i] = xb3[i - 1], xpb3[i - 1]
        xb1[0], xpb1[0] = x1[n], xp1[n]
        xb2[0], xpb2[0] = x2[n], xp2[n]
        xb3[0], xpb3[0] = x3[n], xp3[n]

        y[n] = np.dot(w1, xb1) + np.dot(w2, xb2) + np.dot(w3, xb3)
        for i in range(len(sec_buf) - 1, 0, -1):
            sec_buf[i] = sec_buf[i - 1]
        sec_buf[0] = y[n]
        y_sec[n] = 0.0
        for i in range(len(h_s)):
            y_sec[n] += h_s[i] * sec_buf[i]
        e[n] = d[n] - y_sec[n]

        if not np.isfinite(e[n]) or abs(e[n]) > 10.0:
            w_norm_hist[n] = np.sqrt(np.dot(w1, w1) + np.dot(w2, w2) + np.dot(w3, w3))
            diverged = True
            break

        # A unit energy floor avoids excessive gain while quiet bands are filling.
        step1, step2, step3 = mu1, mu2, mu3
        if normalized:
            step1 /= 1.0 + np.dot(xpb1, xpb1)
            step2 /= 1.0 + np.dot(xpb2, xpb2)
            step3 /= 1.0 + np.dot(xpb3, xpb3)
        for i in range(m1):
            w1[i] += step1 * e[n] * xpb1[i]
        for i in range(m2):
            w2[i] += step2 * e[n] * xpb2[i]
        for i in range(m3):
            w3[i] += step3 * e[n] * xpb3[i]

        norm_sq = np.dot(w1, w1) + np.dot(w2, w2) + np.dot(w3, w3)
        w_norm_hist[n] = np.sqrt(norm_sq)
        if not np.isfinite(w_norm_hist[n]):
            diverged = True
            break

    return e, y, y_sec, w1, w2, w3, w_norm_hist, diverged


@numba.njit(cache=True)
def loop_fxlms_robust_numba(
    d: np.ndarray,
    h_s: np.ndarray,
    x: np.ndarray,
    x_prime: np.ndarray,
    m: int,
    mu_max: float,
    mu_min: float,
    gamma: float,
    tau_c: float,
    beta: float,
    alpha: float,
    normalized: bool,
) -> tuple[np.ndarray, ...]:
    """Run the sample-wise robust VSS-Leaky FxLMS update loop."""
    n_samples = len(d)
    w = np.zeros(m, dtype=np.float64)
    x_buf = np.zeros(m, dtype=np.float64)
    xp_buf = np.zeros(m, dtype=np.float64)
    sec_buf = np.zeros(len(h_s), dtype=np.float64)
    e = np.full(n_samples, np.nan, dtype=np.float64)
    y = np.full(n_samples, np.nan, dtype=np.float64)
    y_sec = np.full(n_samples, np.nan, dtype=np.float64)
    w_norm_hist = np.full(n_samples, np.nan, dtype=np.float64)
    sigma_e2 = 0.0
    sigma_xp2 = 0.0
    diverged = False

    for n in range(n_samples):
        for i in range(m - 1, 0, -1):
            x_buf[i] = x_buf[i - 1]
            xp_buf[i] = xp_buf[i - 1]
        x_buf[0] = x[n]
        xp_buf[0] = x_prime[n]
        y[n] = np.dot(w, x_buf)

        for i in range(len(sec_buf) - 1, 0, -1):
            sec_buf[i] = sec_buf[i - 1]
        sec_buf[0] = y[n]
        y_sec[n] = 0.0
        for i in range(len(h_s)):
            y_sec[n] += h_s[i] * sec_buf[i]
        e[n] = d[n] - y_sec[n]

        if not np.isfinite(e[n]) or abs(e[n]) > 10.0:
            w_norm_hist[n] = np.sqrt(np.dot(w, w))
            diverged = True
            break

        sigma_e2 = beta * sigma_e2 + (1.0 - beta) * e[n] ** 2
        sigma_xp2 = beta * sigma_xp2 + (1.0 - beta) * x_prime[n] ** 2
        mu_n = mu_max / (1.0 + alpha * sigma_e2 / (sigma_xp2 + 1e-8))
        mu_n = min(max(mu_n, mu_min), mu_max)
        psi_e = tau_c * np.tanh(e[n] / tau_c)
        step = mu_n
        if normalized:
            step /= 1.0 + np.dot(xp_buf, xp_buf)
        for i in range(m):
            w[i] = gamma * w[i] + step * psi_e * xp_buf[i]
        w_norm_hist[n] = np.sqrt(np.dot(w, w))
        if not np.isfinite(w_norm_hist[n]):
            diverged = True
            break

    return e, y, y_sec, w, w_norm_hist, diverged


def jalankan_fxlms_subband(
    x: np.ndarray,
    d: np.ndarray,
    h_s: np.ndarray,
    h_s_hat: np.ndarray,
    M_bands: Sequence[int] = (128, 64, 32),
    mu_bands: Sequence[float] = (0.005, 0.01, 0.005),
    numtaps_fb: int = 129,
    fs: int = FS,
    **params: Any,
) -> dict[str, Any]:
    """Run three-band FxLMS; ``normalized=False`` selects the raw LMS update.

    The lower low-band step limits steady-state misadjustment on colored noise,
    at the cost of a slower initial transient. Pass ``mu_bands`` to tune the tradeoff.
    """
    started = time.perf_counter()
    x_arr, d_arr, hs_arr, hhat_arr = siapkan_masukan_anc(x, d, h_s, h_s_hat)
    lengths, steps = tuple(map(int, M_bands)), tuple(map(float, mu_bands))
    if len(lengths) != 3 or len(steps) != 3 or min(lengths) <= 0:
        raise ValueError("M_bands and mu_bands must each contain three values")
    if not np.all(np.isfinite(steps)) or min(steps) < 0.0:
        raise ValueError("mu_bands must contain finite non-negative step sizes")

    taps = int(numtaps_fb)
    if taps < 3:
        raise ValueError("numtaps_fb must be at least 3")
    if taps % 2 == 0:
        taps += 1
    h1 = signal.firwin(taps, 500.0, fs=fs, window="blackman")
    h_lp2 = signal.firwin(taps, 2000.0, fs=fs, window="blackman")
    h2 = h_lp2 - h1
    delta = np.zeros(taps, dtype=np.float64)
    delta[taps // 2] = 1.0
    h3 = delta - h_lp2
    x_prime = signal.lfilter(hhat_arr, [1.0], x_arr)
    bands_x = [signal.lfilter(h, [1.0], x_arr) for h in (h1, h2, h3)]
    bands_xp = [signal.lfilter(h, [1.0], x_prime) for h in (h1, h2, h3)]

    e, y, y_sec, w1, w2, w3, w_norm_hist, diverged = loop_subband_numba(
        d_arr,
        hs_arr,
        *bands_x,
        *bands_xp,
        *lengths,
        *steps,
        bool(params.get("normalized", True)),
    )
    return {
        "name": "Subband-FxLMS",
        "e": e,
        "y": y,
        "y_sec": y_sec,
        "w_final": np.concatenate((w1, w2, w3)),
        "w_norm_hist": w_norm_hist,
        "mse_inst": e**2,
        "runtime_sec": float(time.perf_counter() - started),
        "diverged": bool(diverged),
    }


def jalankan_fxlms_vss_robust(
    x: np.ndarray,
    d: np.ndarray,
    h_s: np.ndarray,
    h_s_hat: np.ndarray,
    M: int = 64,
    mu_max: float = 0.02,
    mu_min: float = 1e-5,
    gamma: float = 0.9995,
    tau_c: float = 0.4,
    beta: float = 0.99,
    alpha: float = 2.0,
    **params: Any,
) -> dict[str, Any]:
    """Run robust FxLMS; ``normalized=False`` selects the raw leaky update."""
    started = time.perf_counter()
    x_arr, d_arr, hs_arr, hhat_arr = siapkan_masukan_anc(x, d, h_s, h_s_hat)
    m = int(M)
    if m <= 0 or not np.all(np.isfinite([mu_max, mu_min, gamma, tau_c, beta, alpha])):
        raise ValueError("M must be positive and adaptation parameters must be finite")
    if not 0.0 <= mu_min <= mu_max or tau_c <= 0.0 or alpha < 0.0:
        raise ValueError("Require 0 <= mu_min <= mu_max, tau_c > 0, and alpha >= 0")
    if not 0.0 <= beta < 1.0 or not 0.0 < gamma <= 1.0:
        raise ValueError("Require beta in [0, 1) and gamma in (0, 1]")

    x_prime = signal.lfilter(hhat_arr, [1.0], x_arr)
    e, y, y_sec, w, w_norm_hist, diverged = loop_fxlms_robust_numba(
        d_arr,
        hs_arr,
        x_arr,
        x_prime,
        m,
        float(mu_max),
        float(mu_min),
        float(gamma),
        float(tau_c),
        float(beta),
        float(alpha),
        bool(params.get("normalized", True)),
    )
    return {
        "name": "Robust-VSS-Leaky-FxLMS",
        "e": e,
        "y": y,
        "y_sec": y_sec,
        "w_final": w,
        "w_norm_hist": w_norm_hist,
        "mse_inst": e**2,
        "runtime_sec": float(time.perf_counter() - started),
        "diverged": bool(diverged),
    }


# Alias kompatibilitas mundur untuk nama Inggris lama (notebook/app lama)
run_subband_fxlms = jalankan_fxlms_subband
run_robust_vss_fxlms = jalankan_fxlms_vss_robust
