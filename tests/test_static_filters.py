"""Tests for static FIR/IIR filter design, analysis, and contract output."""

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.static_filters import (  # noqa: E402
    analisis_filter,
    rancang_filter_fir,
    rancang_filter_iir,
    jalankan_filter_statis,
)


@pytest.mark.parametrize("kind", ["lowpass", "bandpass", "bandstop"])
def test_fir_design_has_float64_coefficients(kind: str) -> None:
    cutoff = 1000.0 if kind == "lowpass" else [500.0, 2000.0]
    b, a = rancang_filter_fir(kind, cutoff, numtaps=128, window="rectangular")
    assert b.dtype == a.dtype == np.float64
    assert len(b) == (128 if kind == "lowpass" else 129)
    assert np.array_equal(a, np.array([1.0], dtype=np.float64))


@pytest.mark.parametrize("kind", ["butter", "cheby1", "ellip"])
def test_iir_design_and_analysis(kind: str) -> None:
    b, a = rancang_filter_iir(kind, "bandstop", [100.0, 500.0])
    assert b.dtype == a.dtype == np.float64
    result = analisis_filter(b, a, worN=128)
    assert result["freqs"].dtype == result["mag_db"].dtype == np.float64
    assert result["phase_rad"].dtype == result["group_delay"].dtype == np.float64
    assert result["is_stable"] is True


def test_static_filter_returns_exact_contract_fields() -> None:
    d = np.linspace(-0.5, 0.5, 64, dtype=np.float64)
    result = jalankan_filter_statis(np.zeros_like(d), d, numtaps=9)
    assert set(result) == {
        "name", "e", "y", "y_sec", "w_final", "w_norm_hist",
        "mse_inst", "runtime_sec", "diverged",
    }
    for key in ("e", "y", "y_sec", "w_final", "w_norm_hist", "mse_inst"):
        assert result[key].dtype == np.float64
    assert result["e"].shape == d.shape


@pytest.mark.parametrize("window", ["rectangular", "hann", "hamming", "blackman"])
def test_fir_lowpass_response_and_delay(window: str) -> None:
    """All supported windows preserve DC and yield the specified linear-phase delay."""
    b, a = rancang_filter_fir("lowpass", 1000.0, window=window)
    result = analisis_filter(b, a)
    passband = result["freqs"] < 500.0
    assert result["is_stable"] is True
    assert abs(result["mag_db"][0]) < 1e-8
    np.testing.assert_allclose(result["group_delay"][passband], 64.0, atol=1e-7)


@pytest.mark.parametrize("kind", ["butter", "cheby1", "ellip"])
def test_iir_bandstop_attenuates_inband_frequency(kind: str) -> None:
    """The designed stopband attenuates 300 Hz while passing 2 kHz."""
    from scipy import signal

    b, a = rancang_filter_iir(kind, "bandstop", [100.0, 500.0])
    _, h = signal.freqz(b, a, worN=np.array([300.0, 2000.0]), fs=16000)
    assert 20.0 * np.log10(abs(h[0])) < -15.0
    assert 20.0 * np.log10(abs(h[1])) > -2.0
