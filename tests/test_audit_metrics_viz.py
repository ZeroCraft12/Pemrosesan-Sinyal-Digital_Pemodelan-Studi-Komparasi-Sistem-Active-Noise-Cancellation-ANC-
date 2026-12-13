"""Unit tests for audit fixes in src/metrics.py (Items 2 & 3) and src/visualizer.py (Item 12)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import evaluasi_hasil_anc, hitung_waktu_konvergensi_ms  # noqa: E402
from src.visualizer import gambar_spektrogram  # noqa: E402


def _make_scenario(n: int = 16000, fs: int = 16000) -> dict:
    t = np.arange(n, dtype=np.float64) / float(fs)
    x = 0.5 * np.sin(2.0 * np.pi * 200.0 * t)
    d = 0.4 * np.sin(2.0 * np.pi * 200.0 * t)
    s = np.zeros(n, dtype=np.float64)
    meta = {"scenario": "audit_unit", "source_type": "synthetic", "snr_in_db": 0.0}
    return {
        "x": x,
        "s": s,
        "d": d,
        "fs": fs,
        "meta": json.dumps(meta),
        "name": "audit_unit",
    }


def _make_result(e: np.ndarray, *, diverged: bool = False, name: str = "TestANC") -> dict:
    n = e.size
    return {
        "name": name,
        "e": e,
        "y": np.zeros(n, dtype=np.float64),
        "y_sec": np.zeros(n, dtype=np.float64),
        "w_final": np.ones(16, dtype=np.float64),
        "w_norm_hist": np.linspace(0.0, 1.0, max(2, n // 10), dtype=np.float64),
        "mse_inst": e**2,
        "runtime_sec": 0.12,
        "diverged": diverged,
    }


def test_evaluasi_hasil_anc_reports_valid_duration_complete_and_diverged() -> None:
    """Item 2: complete and diverged runs report valid_samples, total_samples, valid_duration_sec."""
    fs = 16000
    n = 10 * fs  # 10.0 s clip
    skenario = _make_scenario(n=n, fs=fs)

    # Complete finite run
    e_ok = 0.1 * skenario["d"]
    row_ok = evaluasi_hasil_anc(_make_result(e_ok, diverged=False), skenario)
    assert row_ok["valid_samples"] == n
    assert isinstance(row_ok["valid_samples"], int)
    assert row_ok["total_samples"] == n
    assert isinstance(row_ok["total_samples"], int)
    assert row_ok["valid_duration_sec"] == pytest.approx(10.0, abs=1e-9)
    assert isinstance(row_ok["valid_duration_sec"], float)

    # Diverged run: NaN starting at 2.5 s (even if finite values appear later, stop at first non-finite)
    cutoff = int(2.5 * fs)
    e_div = 0.2 * skenario["d"].copy()
    e_div[cutoff:] = np.nan
    e_div[-10:] = 0.0  # trailing finite values after first NaN must not count
    row_div = evaluasi_hasil_anc(_make_result(e_div, diverged=True), skenario)
    assert row_div["diverged"] is True
    assert row_div["valid_samples"] == cutoff
    assert row_div["total_samples"] == n
    assert row_div["valid_duration_sec"] == pytest.approx(2.5, abs=1e-9)

    # Immediate divergence at sample 0
    e_inf = skenario["d"].copy()
    e_inf[0] = np.inf
    row_zero = evaluasi_hasil_anc(_make_result(e_inf, diverged=True), skenario)
    assert row_zero["valid_samples"] == 0
    assert row_zero["total_samples"] == n
    assert row_zero["valid_duration_sec"] == pytest.approx(0.0, abs=1e-9)


def test_t90_ignores_transient_dip_and_reports_sustained_drop() -> None:
    """Item 3: transient dip at t=2s is ignored; sustained drop at t=8s is reported."""
    fs = 1000
    n = 10 * fs  # 10 s
    mse = np.ones(n, dtype=np.float64)

    # Transient dip for 20 ms at t=2.0 s (< default 50 ms hold_ms)
    mse[2000:2020] = 0.01
    # Sustained drop starting at t=8.0 s
    mse[8000:] = 0.01

    t90 = hitung_waktu_konvergensi_ms(mse, fs=fs, smooth_ms=1.0)
    assert np.isfinite(t90)
    assert 7980.0 <= t90 <= 8020.0

    # With hold_ms=0.0 (no hold), the transient dip at 2.0 s triggers
    t90_no_hold = hitung_waktu_konvergensi_ms(mse, fs=fs, smooth_ms=1.0, hold_ms=0.0)
    assert 1990.0 <= t90_no_hold <= 2020.0


def test_t90_returns_inf_when_never_held_or_signal_shorter_than_hold() -> None:
    """Item 3 edge cases: repeated brief dips never held, and signal shorter than hold_ms."""
    fs = 1000
    n = 5000
    mse = np.ones(n, dtype=np.float64)
    # 10 ms dips scattered across the signal, plus a steady low tail shorter than 50 ms
    for start in (500, 1500, 2500, 3500):
        mse[start : start + 15] = 0.0
    mse[-30:] = 0.0
    # Lower the steady tail enough that level_tunak < level_awal, yet no 50 ms continuous run exists
    mse[-450:-420] = 0.0
    mse[-380:-350] = 0.0
    mse[-310:-280] = 0.0
    mse[-240:-210] = 0.0
    mse[-170:-140] = 0.0
    mse[-100:-70] = 0.0

    assert np.isinf(hitung_waktu_konvergensi_ms(mse, fs=fs, smooth_ms=1.0, hold_ms=50.0))

    # Signal shorter than hold_ms (30 ms < 50 ms)
    short_mse = np.concatenate([np.ones(10), np.full(20, 0.01)])
    assert np.isinf(hitung_waktu_konvergensi_ms(short_mse, fs=fs, smooth_ms=1.0, hold_ms=50.0))


def test_spectrogram_uses_shared_colormap_and_db_limits(tmp_path: Path) -> None:
    """Item 12: Before and After spectrogram axes share identical cmap and vmin/vmax."""
    fs = 16000
    n = 8000
    rng = np.random.default_rng(12)
    t = np.arange(n, dtype=np.float64) / float(fs)
    d = 0.5 * np.sin(2.0 * np.pi * 300.0 * t) + 0.05 * rng.standard_normal(n)
    # After signal is 30 dB quieter than Before
    e = d * 10.0 ** (-30.0 / 20.0)

    out_png = tmp_path / "shared_spec.png"
    fig = gambar_spektrogram(d, e, fs=fs, simpan_ke=out_png)
    try:
        assert out_png.exists()
        # First two axes are Before (d) and After (e); additional axes are colorbars
        ax_before, ax_after = fig.axes[0], fig.axes[1]
        mesh_before = ax_before.collections[0]
        mesh_after = ax_after.collections[0]

        assert mesh_before.cmap.name == mesh_after.cmap.name
        clim_before = mesh_before.get_clim()
        clim_after = mesh_after.get_clim()
        assert clim_before == pytest.approx(clim_after)
        assert clim_before[1] > clim_before[0]
        # Dynamic range should be capped to <= 80 dB (matching Plotly spectrogram)
        assert (clim_before[1] - clim_before[0]) <= 80.0 + 1e-6
    finally:
        plt.close(fig)


def test_spectrogram_handles_zero_signals_without_degenerate_clim() -> None:
    """Item 12 edge case: all-zero signals still produce valid shared finite limits."""
    zeros = np.zeros(1024, dtype=np.float64)
    fig = gambar_spektrogram(zeros, zeros, fs=16000)
    try:
        mesh_before = fig.axes[0].collections[0]
        mesh_after = fig.axes[1].collections[0]
        assert mesh_before.cmap.name == mesh_after.cmap.name
        clim_before = mesh_before.get_clim()
        clim_after = mesh_after.get_clim()
        assert clim_before == clim_after
        assert np.all(np.isfinite(clim_before))
        assert clim_before[1] > clim_before[0]
    finally:
        plt.close(fig)
