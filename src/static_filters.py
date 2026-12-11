"""Static FIR/IIR filter design and analysis utilities for ANC."""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
from scipy import signal

from config import FS


def design_fir_filter(
    filter_type: str,
    cutoff: float | list[float] | tuple[float, ...],
    numtaps: int = 129,
    window: str = "hamming",
    fs: int = FS,
) -> tuple[np.ndarray, np.ndarray]:
    """Design a windowed FIR filter and return its numerator and denominator."""
    kind = filter_type.lower()
    if kind not in {"lowpass", "bandpass", "bandstop"}:
        raise ValueError(f"Unsupported FIR filter_type: {filter_type}")

    windows = {
        "rectangular": "boxcar",
        "hann": "hann",
        "hamming": "hamming",
        "blackman": "blackman",
    }
    window_name = window.lower()
    if window_name not in windows:
        raise ValueError(f"Unsupported FIR window: {window}")

    taps = int(numtaps)
    if taps <= 0 or taps != numtaps:
        raise ValueError("numtaps must be a positive integer")
    if kind in {"bandpass", "bandstop"} and taps % 2 == 0:
        taps += 1
    b = signal.firwin(
        taps,
        cutoff,
        window=windows[window_name],
        pass_zero=kind != "bandpass",
        fs=fs,
    )
    return np.asarray(b, dtype=np.float64), np.array([1.0], dtype=np.float64)


def design_iir_filter(
    iir_type: str,
    filter_type: str,
    cutoff: float | list[float] | tuple[float, ...],
    order: int = 4,
    rp: float = 1.0,
    rs: float = 40.0,
    fs: int = FS,
) -> tuple[np.ndarray, np.ndarray]:
    """Design a Butterworth, Chebyshev-I, or elliptic IIR filter."""
    kind = filter_type.lower()
    if kind not in {"lowpass", "bandpass", "bandstop"}:
        raise ValueError(f"Unsupported IIR filter_type: {filter_type}")

    design = iir_type.lower()
    if design == "butter":
        b, a = signal.butter(order, cutoff, btype=kind, fs=fs)
    elif design == "cheby1":
        b, a = signal.cheby1(order, rp, cutoff, btype=kind, fs=fs)
    elif design == "ellip":
        b, a = signal.ellip(order, rp, rs, cutoff, btype=kind, fs=fs)
    else:
        raise ValueError(f"Unsupported IIR type: {iir_type}")
    return np.asarray(b, dtype=np.float64), np.asarray(a, dtype=np.float64)


def analyze_filter(
    b: np.ndarray,
    a: np.ndarray,
    fs: int = FS,
    worN: int = 2048,
) -> dict[str, Any]:
    """Return real-valued responses and complex pole-zero coordinates."""
    b_arr = np.asarray(b, dtype=np.float64)
    a_arr = np.asarray(a, dtype=np.float64)
    freqs, h = signal.freqz(b_arr, a_arr, worN=worN, fs=fs)
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore")
        delay_freqs, group_delay = signal.group_delay((b_arr, a_arr), w=worN, fs=fs)
    group_delay = np.nan_to_num(group_delay, nan=0.0, posinf=0.0, neginf=0.0)
    with warnings.catch_warnings():
        # FIR edge taps may be roundoff-sized zeros that tf2zpk legitimately trims.
        if a_arr.size == 1:
            warnings.filterwarnings("ignore", category=signal.BadCoefficients)
        zeros, poles, gain = signal.tf2zpk(b_arr, a_arr)

    return {
        "freqs": np.asarray(freqs, dtype=np.float64),
        "mag_db": np.asarray(20.0 * np.log10(np.abs(h) + 1e-12), dtype=np.float64),
        "phase_rad": np.asarray(np.unwrap(np.angle(h)), dtype=np.float64),
        "group_delay_freqs": np.asarray(delay_freqs, dtype=np.float64),
        "group_delay": np.asarray(group_delay, dtype=np.float64),
        "zeros": zeros,
        "poles": poles,
        "gain": gain,
        "is_stable": bool(np.all(np.abs(poles) < 1.0)) if poles.size else True,
    }


def run_static_filter(
    x: np.ndarray,
    d: np.ndarray,
    h_s: np.ndarray | None = None,
    h_s_hat: np.ndarray | None = None,
    **params: Any,
) -> dict[str, Any]:
    """Filter ``d`` and return its result in the nine-field ANC contract."""
    started = time.perf_counter()
    design = params.get("design", "fir").lower()
    filter_type = params.get("filter_type", "bandstop").lower()
    cutoff = params.get("cutoff", [100.0, 500.0])
    fs = params.get("fs", FS)
    if design == "fir":
        b, a = design_fir_filter(
            filter_type,
            cutoff,
            numtaps=params.get("numtaps", 129),
            window=params.get("window", "hamming"),
            fs=fs,
        )
        default_name = f"Static-FIR-{filter_type}"
    elif design == "iir":
        iir_type = params.get("iir_type", "butter")
        b, a = design_iir_filter(
            iir_type,
            filter_type,
            cutoff,
            order=params.get("order", 4),
            rp=params.get("rp", 1.0),
            rs=params.get("rs", 40.0),
            fs=fs,
        )
        default_name = f"Static-IIR-{iir_type}-{filter_type}"
    else:
        raise ValueError(f"Unsupported design: {design}")

    d_arr = np.asarray(d, dtype=np.float64)
    e = np.asarray(signal.lfilter(b, a, d_arr), dtype=np.float64)
    y = np.asarray(d_arr - e, dtype=np.float64)
    return {
        "name": params.get("name") or default_name,
        "e": e,
        "y": y,
        "y_sec": y.copy(),
        "w_final": b.copy(),
        "w_norm_hist": np.full(len(d_arr), np.linalg.norm(b), dtype=np.float64),
        "mse_inst": np.asarray(e**2, dtype=np.float64),
        "runtime_sec": float(time.perf_counter() - started),
        "diverged": bool(not np.all(np.isfinite(e)) or np.max(np.abs(e), initial=0.0) > 10.0),
    }


# Backwards-compatible Indonesian aliases for benchmark, visualizer & Streamlit modules
rancang_filter_fir = design_fir_filter
rancang_filter_iir = design_iir_filter
analisis_filter = analyze_filter
jalankan_filter_statis = run_static_filter
