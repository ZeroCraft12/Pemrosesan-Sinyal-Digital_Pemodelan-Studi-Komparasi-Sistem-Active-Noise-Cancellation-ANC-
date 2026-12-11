"""ADC quantization and downsampling/aliasing simulator for ANC stress testing."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import scipy.signal

_EPS = 1e-18


def rekonstruksi_ke_panjang(x_dec: np.ndarray, factor: int, target_len: int) -> np.ndarray:
    """Upsample a decimated signal by ``factor`` and match ``target_len``."""
    x_rec = np.asarray(scipy.signal.resample_poly(x_dec, factor, 1), dtype=np.float64)
    if len(x_rec) >= target_len:
        return x_rec[:target_len]
    return np.pad(x_rec, (0, target_len - len(x_rec)), mode="constant", constant_values=0.0)


def kuantisasi_sinyal(x: np.ndarray, bits: int, full_scale: float = 1.0) -> dict[str, Any]:
    """Simulate uniform mid-tread ADC quantization and measure SQNR.

    Validates ``int(bits) >= 2`` and computes measured, theoretical sinusoidal,
    and crest-factor-adjusted SQNR metrics in dB.
    """
    bits_int = int(bits)
    if bits_int < 2:
        raise ValueError(f"Bit depth must be >= 2, got {bits}")
    fs_amp = float(full_scale)
    if fs_amp <= 0.0:
        raise ValueError(f"full_scale must be positive, got {full_scale}")

    x_arr = np.asarray(x, dtype=np.float64)
    delta = (2.0 * fs_amp) / (2**bits_int)
    q_min = -(2 ** (bits_int - 1))
    q_max = (2 ** (bits_int - 1)) - 1

    x_q = np.clip(np.round(x_arr / delta), q_min, q_max) * delta
    quant_error = x_q - x_arr

    sig_energy = float(np.sum(x_arr**2))
    err_energy = float(np.sum(quant_error**2))
    sqnr_measured_db = float(10.0 * np.log10(sig_energy / (err_energy + _EPS)))
    sqnr_theoretical_db = float(6.020599913279624 * bits_int + 1.7609125905568124)

    rms_x = float(np.sqrt(np.mean(x_arr**2)))
    peak_x = float(np.max(np.abs(x_arr)))
    crest_factor_db = float(20.0 * np.log10((peak_x + _EPS) / (rms_x + _EPS)))
    sqnr_crest_adjusted_db = float(
        6.020599913279624 * bits_int + 4.771212547196624 - 20.0 * np.log10(fs_amp / (rms_x + _EPS))
    )

    return {
        "x_quantized": np.asarray(x_q, dtype=np.float64),
        "quant_error": np.asarray(quant_error, dtype=np.float64),
        "bits": bits_int,
        "delta": float(delta),
        "sqnr_measured_db": sqnr_measured_db,
        "sqnr_theoretical_db": sqnr_theoretical_db,
        "sqnr_crest_adjusted_db": sqnr_crest_adjusted_db,
        "crest_factor_db": crest_factor_db,
    }


def simulasi_turunkan_laju(
    x: np.ndarray,
    fs_in: int = 16000,
    fs_out: int = 4000,
    use_antialiasing: bool = True,
) -> dict[str, Any]:
    """Simulate decimation with or without anti-aliasing and reconstruct to ``fs_in``.

    Computes ``inband_aliasing_ratio_db`` in ``[0, fs_out / 2)`` against an
    anti-aliased reference reconstruction.
    """
    fs_in_int = int(fs_in)
    fs_out_int = int(fs_out)
    if fs_in_int <= 0 or fs_out_int <= 0:
        raise ValueError(f"Sampling rates must be positive, got fs_in={fs_in}, fs_out={fs_out}")
    if fs_in_int < fs_out_int or fs_in_int % fs_out_int != 0:
        raise ValueError(f"fs_in ({fs_in}) must be an integer multiple of fs_out ({fs_out})")

    x_arr = np.asarray(x, dtype=np.float64)
    n_samples = len(x_arr)
    factor = fs_in_int // fs_out_int
    nyquist_out_hz = 0.5 * fs_out_int

    if factor == 1:
        x_dec = x_arr.copy()
        x_processed = x_arr.copy()
        x_ref = x_arr.copy()
    else:
        x_ref_dec = np.asarray(
            scipy.signal.decimate(x_arr, factor, ftype="fir", zero_phase=True),
            dtype=np.float64,
        )
        x_ref = rekonstruksi_ke_panjang(x_ref_dec, factor=factor, target_len=n_samples)

        if use_antialiasing:
            x_dec = x_ref_dec
            x_processed = x_ref.copy()
        else:
            x_dec = np.asarray(x_arr[::factor], dtype=np.float64)
            x_processed = rekonstruksi_ke_panjang(x_dec, factor=factor, target_len=n_samples)

    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs_in_int)
    inband_mask = freqs < nyquist_out_hz
    spec_proc = np.fft.rfft(x_processed)
    spec_ref = np.fft.rfft(x_ref)
    spec_x = np.fft.rfft(x_arr)

    diff_power = float(np.sum(np.abs(spec_proc[inband_mask] - spec_ref[inband_mask]) ** 2))
    ref_inband_power = float(np.sum(np.abs(spec_ref[inband_mask]) ** 2))
    total_x_power = float(np.sum(np.abs(spec_x) ** 2))

    # Fall back to total input power when the ideal signal has negligible in-band energy
    # (e.g., a pure out-of-band tone used to demonstrate aliasing).
    denom = ref_inband_power if ref_inband_power > 1e-12 * max(total_x_power, _EPS) else total_x_power
    inband_aliasing_ratio_db = float(10.0 * np.log10((diff_power + _EPS) / (denom + _EPS)))

    return {
        "x_processed": np.asarray(x_processed, dtype=np.float64),
        "x_decimated": np.asarray(x_dec, dtype=np.float64),
        "fs_in": fs_in_int,
        "fs_out": fs_out_int,
        "factor": factor,
        "nyquist_out_hz": float(nyquist_out_hz),
        "use_antialiasing": bool(use_antialiasing),
        "inband_aliasing_ratio_db": inband_aliasing_ratio_db,
    }


def jalankan_diagnostik_adc(
    x: np.ndarray,
    bit_depths: Sequence[int] | None = None,
    fs_in: int = 16000,
) -> list[dict[str, Any]]:
    """Run ``kuantisasi_sinyal`` across a sequence of ADC bit depths."""
    depths = [16, 12, 8, 6, 4] if bit_depths is None else list(bit_depths)
    _ = int(fs_in)
    x_arr = np.asarray(x, dtype=np.float64)
    return [kuantisasi_sinyal(x_arr, bits=int(b)) for b in depths]


# Alias kompatibilitas mundur untuk nama Inggris lama (notebook/app lama)
quantize_signal = kuantisasi_sinyal
simulate_downsampling = simulasi_turunkan_laju
run_adc_diagnostics = jalankan_diagnostik_adc
