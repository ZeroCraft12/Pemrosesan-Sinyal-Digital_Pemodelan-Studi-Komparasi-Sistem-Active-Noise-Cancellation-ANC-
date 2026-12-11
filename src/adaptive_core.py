"""Numba-accelerated adaptive ANC algorithms: LMS, NLMS, RLS, and FxLMS."""

from __future__ import annotations

import time
from typing import Any

import numba
import numpy as np
from scipy import signal


@numba.njit(cache=True)
def loop_lms_numba(
    x: np.ndarray,
    d: np.ndarray,
    h_s: np.ndarray,
    x_update: np.ndarray,
    taps: int,
    mu: float,
    normalized: bool,
) -> tuple[np.ndarray, ...]:
    """Run LMS/NLMS or FxLMS, including the physical secondary path."""
    n_samples = len(d)
    w = np.zeros(taps, dtype=np.float64)
    x_buf = np.zeros(taps, dtype=np.float64)
    update_buf = np.zeros(taps, dtype=np.float64)
    sec_buf = np.zeros(len(h_s), dtype=np.float64)
    # Unprocessed samples must not look like perfect cancellation after a guard stops the loop.
    e = np.full(n_samples, np.nan, dtype=np.float64)
    y = np.full(n_samples, np.nan, dtype=np.float64)
    y_sec = np.full(n_samples, np.nan, dtype=np.float64)
    w_norm_hist = np.full(n_samples, np.nan, dtype=np.float64)
    diverged = False

    for n in range(n_samples):
        for i in range(taps - 1, 0, -1):
            x_buf[i] = x_buf[i - 1]
            update_buf[i] = update_buf[i - 1]
        x_buf[0] = x[n]
        update_buf[0] = x_update[n]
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

        step = mu
        if normalized:
            step /= np.dot(update_buf, update_buf) + 1e-8
        for i in range(taps):
            w[i] += step * e[n] * update_buf[i]
        w_norm_hist[n] = np.sqrt(np.dot(w, w))
        if not np.isfinite(w_norm_hist[n]):
            diverged = True
            break

    return e, y, y_sec, w, w_norm_hist, diverged


@numba.njit(cache=True)
def loop_rls_numba(
    x: np.ndarray,
    d: np.ndarray,
    h_s: np.ndarray,
    taps: int,
    forgetting_factor: float,
    delta: float,
) -> tuple[np.ndarray, ...]:
    """Run RLS updates with a diagonal initial inverse-correlation matrix."""
    n_samples = len(d)
    w = np.zeros(taps, dtype=np.float64)
    P = np.eye(taps, dtype=np.float64) / delta
    x_buf = np.zeros(taps, dtype=np.float64)
    sec_buf = np.zeros(len(h_s), dtype=np.float64)
    e = np.full(n_samples, np.nan, dtype=np.float64)
    y = np.full(n_samples, np.nan, dtype=np.float64)
    y_sec = np.full(n_samples, np.nan, dtype=np.float64)
    w_norm_hist = np.full(n_samples, np.nan, dtype=np.float64)
    px = np.zeros(taps, dtype=np.float64)
    gain = np.zeros(taps, dtype=np.float64)
    xp = np.zeros(taps, dtype=np.float64)
    diverged = False

    for n in range(n_samples):
        for i in range(taps - 1, 0, -1):
            x_buf[i] = x_buf[i - 1]
        x_buf[0] = x[n]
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

        for i in range(taps):
            px[i] = 0.0
            for j in range(taps):
                px[i] += P[i, j] * x_buf[j]
        denom = forgetting_factor + np.dot(x_buf, px)
        if not np.isfinite(denom) or denom <= 1e-12:
            w_norm_hist[n] = np.sqrt(np.dot(w, w))
            diverged = True
            break
        for i in range(taps):
            gain[i] = px[i] / denom
            # Standard RLS uses the a-priori identification error, before the secondary path.
            w[i] += gain[i] * (d[n] - y[n])
        for j in range(taps):
            xp[j] = 0.0
            for i in range(taps):
                xp[j] += x_buf[i] * P[i, j]
        for i in range(taps):
            for j in range(taps):
                P[i, j] = (P[i, j] - gain[i] * xp[j]) / forgetting_factor

        w_norm_hist[n] = np.sqrt(np.dot(w, w))
        if not np.isfinite(w_norm_hist[n]):
            diverged = True
            break

    return e, y, y_sec, w, w_norm_hist, diverged


def siapkan_masukan_anc(
    x: np.ndarray,
    d: np.ndarray,
    h_s: np.ndarray | None,
    h_s_hat: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert ANC inputs to float64 vectors and validate compatible lengths."""
    x_arr = np.asarray(x, dtype=np.float64)
    d_arr = np.asarray(d, dtype=np.float64)
    hs_arr = np.array([1.0], dtype=np.float64) if h_s is None else np.asarray(h_s, dtype=np.float64)
    hhat_arr = hs_arr.copy() if h_s_hat is None else np.asarray(h_s_hat, dtype=np.float64)
    if any(arr.ndim != 1 for arr in (x_arr, d_arr, hs_arr, hhat_arr)):
        raise ValueError("ANC inputs must be one-dimensional arrays")
    if x_arr.size == 0 or x_arr.size != d_arr.size:
        raise ValueError("x and d must have equal, non-zero lengths")
    if hs_arr.size == 0 or hhat_arr.size == 0:
        raise ValueError("h_s and h_s_hat must be non-empty")
    return x_arr, d_arr, hs_arr, hhat_arr


def buat_hasil_anc(
    name: str,
    started: float,
    outputs: tuple[np.ndarray, ...],
) -> dict[str, Any]:
    """Package adaptive-loop arrays into the exact nine-field ANC contract."""
    e, y, y_sec, w, w_norm_hist, diverged = outputs
    return {
        "name": name,
        "e": e,
        "y": y,
        "y_sec": y_sec,
        "w_final": w,
        "w_norm_hist": w_norm_hist,
        "mse_inst": e**2,
        "runtime_sec": float(time.perf_counter() - started),
        "diverged": bool(diverged),
    }


def jalankan_lms(
    x: np.ndarray,
    d: np.ndarray,
    h_s: np.ndarray | None = None,
    h_s_hat: np.ndarray | None = None,
    M: int = 64,
    mu: float = 0.01,
    **params: Any,
) -> dict[str, Any]:
    """Run LMS with the update ``w += 2 * mu * e * x_buf``."""
    started = time.perf_counter()
    x_arr, d_arr, hs_arr, _ = siapkan_masukan_anc(x, d, h_s, h_s_hat)
    taps, step = int(M), float(mu)
    if taps <= 0 or not np.isfinite(step) or step < 0.0:
        raise ValueError("M must be positive and mu must be finite and non-negative")
    outputs = loop_lms_numba(x_arr, d_arr, hs_arr, x_arr, taps, 2.0 * step, False)
    return buat_hasil_anc("LMS", started, outputs)


def jalankan_nlms(
    x: np.ndarray,
    d: np.ndarray,
    h_s: np.ndarray | None = None,
    h_s_hat: np.ndarray | None = None,
    M: int = 64,
    mu: float = 0.5,
    **params: Any,
) -> dict[str, Any]:
    """Run normalized LMS with per-sample input-energy normalization."""
    started = time.perf_counter()
    x_arr, d_arr, hs_arr, _ = siapkan_masukan_anc(x, d, h_s, h_s_hat)
    taps, step = int(M), float(mu)
    if taps <= 0 or not np.isfinite(step) or step < 0.0:
        raise ValueError("M must be positive and mu must be finite and non-negative")
    outputs = loop_lms_numba(x_arr, d_arr, hs_arr, x_arr, taps, step, True)
    return buat_hasil_anc("NLMS", started, outputs)


def jalankan_fxlms(
    x: np.ndarray,
    d: np.ndarray,
    h_s: np.ndarray | None = None,
    h_s_hat: np.ndarray | None = None,
    M: int = 64,
    mu: float = 5e-4,
    **params: Any,
) -> dict[str, Any]:
    """Run filtered-x LMS using the estimated secondary path for adaptation."""
    started = time.perf_counter()
    x_arr, d_arr, hs_arr, hhat_arr = siapkan_masukan_anc(x, d, h_s, h_s_hat)
    taps, step = int(M), float(mu)
    if taps <= 0 or not np.isfinite(step) or step < 0.0:
        raise ValueError("M must be positive and mu must be finite and non-negative")
    x_prime = signal.lfilter(hhat_arr, [1.0], x_arr)
    outputs = loop_lms_numba(x_arr, d_arr, hs_arr, x_prime, taps, step, False)
    return buat_hasil_anc("FxLMS", started, outputs)


def jalankan_rls(
    x: np.ndarray,
    d: np.ndarray,
    h_s: np.ndarray | None = None,
    h_s_hat: np.ndarray | None = None,
    M: int = 16,
    forgetting_factor: float = 0.999,
    delta: float = 1.0,
    **params: Any,
) -> dict[str, Any]:
    """Run RLS with 16–64 taps, a forgetting factor, and initial loading."""
    started = time.perf_counter()
    x_arr, d_arr, hs_arr, _ = siapkan_masukan_anc(x, d, h_s, h_s_hat)
    taps = int(M)
    if taps != M or not 16 <= taps <= 64:
        raise ValueError("RLS M must be an integer in [16, 64]")
    if (
        not np.isfinite(forgetting_factor)
        or not 0.0 < forgetting_factor <= 1.0
        or not np.isfinite(delta)
        or delta <= 0.0
    ):
        raise ValueError("delta must be positive and forgetting_factor in (0, 1]")
    outputs = loop_rls_numba(x_arr, d_arr, hs_arr, taps, float(forgetting_factor), float(delta))
    return buat_hasil_anc("RLS", started, outputs)


# Alias kompatibilitas mundur untuk nama Inggris lama (notebook/app lama)
run_lms = jalankan_lms
run_nlms = jalankan_nlms
run_fxlms = jalankan_fxlms
run_rls = jalankan_rls
