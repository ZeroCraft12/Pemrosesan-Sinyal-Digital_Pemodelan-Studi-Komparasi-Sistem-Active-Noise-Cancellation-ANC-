"""Acoustic path preparation, convolution, RT60, and phase/delay perturbations."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal

from src.audio_loader import muat_audio_mentah


def selesaikan_array_rir(rir: str | Path | np.ndarray, fs: int = 16000) -> tuple[np.ndarray, int]:
    """Load an RIR from disk or coerce an existing array to 1D float64."""
    if isinstance(rir, (str, Path)):
        return muat_audio_mentah(rir, fs=fs)
    return np.asarray(rir, dtype=np.float64).ravel(), int(fs)


def siapkan_rir(
    rir_wav: str | Path | np.ndarray,
    n_taps: int = 128,
    pre_delay_samples: int = 0,
    fs: int = 16000,
) -> np.ndarray:
    """Align a Room Impulse Response to its direct-path peak with causal pre-delay.

    Slices ``n_taps - pre_delay_samples`` starting at ``argmax(|h|)``, flips sign
    if the peak is negative, prepends ``pre_delay_samples`` zeros, and normalizes
    to unit L2 energy.
    """
    n_taps_int = int(n_taps)
    pre_delay_int = int(pre_delay_samples)
    if n_taps_int <= 0:
        raise ValueError(f"n_taps must be positive, got {n_taps}")
    if pre_delay_int < 0 or pre_delay_int >= n_taps_int:
        raise ValueError(f"pre_delay_samples must be in [0, n_taps), got {pre_delay_samples}")

    h, _ = selesaikan_array_rir(rir_wav, fs=fs)
    if h.size == 0 or float(np.max(np.abs(h))) == 0.0:
        raise ValueError("RIR signal is empty or identically zero.")

    idx_peak = int(np.argmax(np.abs(h)))
    if h[idx_peak] < 0.0:
        h = -h

    body_len = n_taps_int - pre_delay_int
    body = h[idx_peak : idx_peak + body_len]
    if len(body) < body_len:
        body = np.pad(body, (0, body_len - len(body)), mode="constant", constant_values=0.0)

    out = np.concatenate(
        [np.zeros(pre_delay_int, dtype=np.float64), np.asarray(body, dtype=np.float64)]
    )
    energy = float(np.sum(out**2))
    if energy > 0.0:
        out = out / np.sqrt(energy)

    return np.asarray(out, dtype=np.float64)


def estimasi_rt60(rir: str | Path | np.ndarray, fs: int = 16000) -> float:
    """Estimate RT60 (seconds) via Schroeder backward energy integration."""
    h, sr = selesaikan_array_rir(rir, fs=fs)
    if h.size < 2 or float(np.sum(h**2)) == 0.0:
        return 0.0

    idx_peak = int(np.argmax(np.abs(h)))
    tail = h[idx_peak:]
    energy = tail**2
    total_energy = float(np.sum(energy))
    if total_energy <= 0.0:
        return 0.0

    edc = np.cumsum(energy[::-1])[::-1] / total_energy
    edc_db = 10.0 * np.log10(np.maximum(edc, 1e-12))
    times = np.arange(len(edc_db), dtype=np.float64) / float(sr)

    for low_db, high_db in ((-35.0, -5.0), (-25.0, -5.0), (-20.0, -2.0)):
        mask = (edc_db <= high_db) & (edc_db >= low_db)
        if np.count_nonzero(mask) >= 2 and times[mask][-1] > times[mask][0]:
            slope, _ = np.polyfit(times[mask], edc_db[mask], 1)
            if slope < -1e-9:
                return float(-60.0 / slope)

    active = (edc_db < -0.5) & (edc_db > -60.0)
    if np.count_nonzero(active) >= 2 and times[active][-1] > times[active][0]:
        slope, _ = np.polyfit(times[active], edc_db[active], 1)
        if slope < -1e-9:
            return float(-60.0 / slope)

    return float(len(tail) / float(sr))


def terapkan_lintasan_akustik(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Filter signal ``x`` through causal FIR acoustic path ``h``."""
    return np.asarray(
        scipy.signal.lfilter(
            np.asarray(h, dtype=np.float64),
            [1.0],
            np.asarray(x, dtype=np.float64),
        ),
        dtype=np.float64,
    )


def konvolusi_manual(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Compute causal discrete convolution sum ``y[n] = sum_{k=0}^{L-1} h[k] x[n-k]``."""
    x_arr = np.asarray(x, dtype=np.float64)
    h_arr = np.asarray(h, dtype=np.float64)
    n_samples = len(x_arr)
    n_taps = len(h_arr)
    y = np.zeros(n_samples, dtype=np.float64)

    for k in range(min(n_taps, n_samples)):
        hk = h_arr[k]
        if hk != 0.0:
            y[k:] += hk * x_arr[: n_samples - k]

    return y


def suntik_galat_fasa(
    h_s: np.ndarray,
    phase_deg: float,
    hilbert_half_order: int = 15,
    kaiser_beta: float = 5.0,
) -> np.ndarray:
    """Rotate the phase of ``h_s`` by ``phase_deg`` degrees preserving energy.

    Uses a Type-III Kaiser-windowed FIR Hilbert transformer when causal pre-delay
    is sufficient (``argmax(|h_s|) >= 4``), falling back to non-circular zero-padded
    FFT rotation otherwise.
    """
    h_arr = np.asarray(h_s, dtype=np.float64).ravel()
    if float(phase_deg) % 360.0 == 0.0:
        return h_arr.copy()

    theta = np.deg2rad(float(phase_deg))
    idx_peak = int(np.argmax(np.abs(h_arr))) if h_arr.size > 0 else 0

    if idx_peak < 4:
        warnings.warn(
            "h_s has insufficient causal pre-delay (argmax < 4); using zero-padded FFT rotation.",
            RuntimeWarning,
            stacklevel=2,
        )
        n_fft = max(2048, 2 * len(h_arr))
        spec = np.fft.rfft(h_arr, n=n_fft)
        rot_factor = np.empty_like(spec)
        rot_factor[0] = np.cos(theta)
        rot_factor[1:-1] = np.exp(1j * theta)
        rot_factor[-1] = np.cos(theta)
        h_rot = np.fft.irfft(spec * rot_factor, n=n_fft)[: len(h_arr)]
    else:
        half_k = int(hilbert_half_order)
        n = np.arange(-half_k, half_k + 1, dtype=np.float64)
        g = np.zeros(2 * half_k + 1, dtype=np.float64)
        odd = n % 2 != 0
        g[odd] = 2.0 / (np.pi * n[odd])
        g *= scipy.signal.windows.kaiser(2 * half_k + 1, beta=float(kaiser_beta))

        # -g yields a +90 degree phase shift in the DTFT domain.
        h_quad = scipy.signal.convolve(h_arr, -g, mode="same")
        h_rot = np.cos(theta) * h_arr + np.sin(theta) * h_quad

    norm_in = float(np.linalg.norm(h_arr))
    norm_rot = float(np.linalg.norm(h_rot))
    if norm_in > 0.0 and norm_rot > 0.0:
        h_rot = h_rot * (norm_in / norm_rot)

    return np.asarray(h_rot, dtype=np.float64)


def suntik_tunda(
    h_s: np.ndarray,
    delay_samples: int,
    preserve_length: bool = True,
) -> np.ndarray:
    """Right-shift ``h_s`` by ``delay_samples`` zeros and re-normalize energy."""
    delay = int(delay_samples)
    if delay < 0:
        raise ValueError(f"delay_samples must be non-negative, got {delay_samples}")

    h_arr = np.asarray(h_s, dtype=np.float64).ravel()
    if delay == 0:
        return h_arr.copy()

    shifted = np.concatenate([np.zeros(delay, dtype=np.float64), h_arr])
    out = shifted[: len(h_arr)] if preserve_length else shifted

    norm_in = float(np.linalg.norm(h_arr))
    norm_out = float(np.linalg.norm(out))
    if norm_in > 0.0 and norm_out > 0.0:
        out = out * (norm_in / norm_out)

    return np.asarray(out, dtype=np.float64)


def hitung_margin_stabilitas_fasa(
    h_s: np.ndarray,
    h_s_hat: np.ndarray,
    fs: int = 16000,
    fmin: float = 200.0,
    fmax: float = 7200.0,
    worN: int = 2048,
) -> dict[str, Any]:
    """Evaluate FxLMS secondary-path phase error and strict stability margin."""
    h_arr = np.asarray(h_s, dtype=np.float64).ravel()
    h_hat_arr = np.asarray(h_s_hat, dtype=np.float64).ravel()

    freqs_hz, h_spec = scipy.signal.freqz(h_arr, worN=int(worN), fs=float(fs))
    _, h_hat_spec = scipy.signal.freqz(h_hat_arr, worN=int(worN), fs=float(fs))

    mask = (freqs_hz >= float(fmin)) & (freqs_hz <= float(fmax))
    if not np.any(mask):
        raise ValueError(f"No frequency bins fall inside [{fmin}, {fmax}] Hz.")

    h_m = h_spec[mask]
    h_hat_m = h_hat_spec[mask]

    phase_diff_deg = np.rad2deg(np.angle(h_hat_m * np.conj(h_m)))
    re_cross = np.real(h_m * np.conj(h_hat_m))

    return {
        "mean_phase_deg": float(np.mean(phase_diff_deg)),
        "std_phase_deg": float(np.std(phase_diff_deg)),
        "min_phase_deg": float(np.min(phase_diff_deg)),
        "max_phase_deg": float(np.max(phase_diff_deg)),
        "min_re_cross": float(np.min(re_cross)),
        "max_re_cross": float(np.max(re_cross)),
        "is_stable": bool(np.all(re_cross > 0.0)),
    }


# Alias kompatibilitas mundur untuk nama Inggris lama (notebook/app lama)
prepare_rir = siapkan_rir
estimate_rt60 = estimasi_rt60
apply_acoustic_path = terapkan_lintasan_akustik
convolve_manual = konvolusi_manual
inject_phase_error = suntik_galat_fasa
inject_delay = suntik_tunda
compute_phase_stability_margin = hitung_margin_stabilitas_fasa
