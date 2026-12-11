"""Synthetic-signal acceptance tests for ANC algorithms."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REQUIRED_KEYS = {
    "name", "e", "y", "y_sec", "w_final", "w_norm_hist",
    "mse_inst", "runtime_sec", "diverged",
}


def generate_dummy_anc_stress_scenario(
    fs: int = 16000, duration: float = 10.0, seed: int = 42
) -> dict[str, np.ndarray]:
    """Keep the original high-amplitude stress signal, outside Kontrak 2 bounds."""
    n = int(fs * duration)
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / fs
    b, a = signal.butter(2, 900.0, fs=fs)
    colored = signal.lfilter(b, a, rng.standard_normal(n))
    x = 0.45 * np.sin(2 * np.pi * 150 * t) + 0.25 * np.sin(2 * np.pi * 400 * t) + 0.015 * colored / np.std(colored)
    x *= 0.8 / np.max(np.abs(x))
    h_p = np.exp(-np.arange(128, dtype=np.float64) / 24.0)
    h_p /= np.linalg.norm(h_p)
    h_s = np.exp(-np.arange(64, dtype=np.float64) / 12.0)
    h_s /= np.linalg.norm(h_s)
    impulse = np.zeros(n, dtype=np.float64)
    impulse[int(5 * fs):int(5 * fs) + 50] = 2.5
    d = signal.lfilter(h_p, [1.0], x) + impulse
    return {"x": x, "d": d, "h_p": h_p, "h_s": h_s, "h_s_hat": h_s.copy(), "impulse": impulse}


def generate_dummy_anc_scenario(
    fs: int = 16000, duration: float = 10.0, seed: int = 42
) -> dict[str, np.ndarray]:
    """Return a Kontrak 2 package; the impulse enters x before the primary path."""
    stress = generate_dummy_anc_stress_scenario(fs, duration, seed)
    x = stress["x"] + stress["impulse"]
    d = signal.lfilter(stress["h_p"], [1.0], x)
    # A shared gain preserves d = h_p * x and the unit-energy acoustic paths.
    scale = min(0.9 / np.max(np.abs(x)), 1.0 / np.max(np.abs(d)))
    return {
        "x": x * scale,
        "s": np.zeros_like(x),
        "h_p": stress["h_p"],
        "h_s": stress["h_s"],
        "h_s_hat": stress["h_s_hat"],
        "d": d * scale,
        "fs": np.array(fs, dtype=np.int64),
        "meta": np.array(json.dumps({
            "scenario": "dummy_anc",
            "source_type": "synthetic",
            "sources": ["150 Hz sine", "400 Hz sine", "colored noise", "5 s impulse"],
            "seed": seed,
            "scale": float(scale),
            "impulse_location": "reference_before_primary_path",
        })),
    }


def convergence_time(
    reference: np.ndarray,
    residual: np.ndarray,
    fs: int = 16000,
    attenuation_db: float = 15.0,
    block_sec: float = 0.01,
    hold_sec: float = 0.1,
) -> float:
    """Return the end of the first sustained attenuation interval, or inf.

    Every non-overlapping block in the hold interval must reach the same power
    reduction relative to the unfiltered reference. Silence, nonfinite runs,
    and traces too short for a complete hold interval cannot prove convergence.
    """
    reference, residual = np.asarray(reference), np.asarray(residual)
    if reference.ndim != 1 or reference.shape != residual.shape:
        raise ValueError("reference and residual must be matching one-dimensional signals")
    if fs <= 0 or block_sec <= 0.0 or hold_sec <= 0.0:
        raise ValueError("fs, block_sec, and hold_sec must be positive")
    block = max(1, int(round(fs * block_sec)))
    hold_blocks = max(1, int(np.ceil(hold_sec * fs / block)))
    count = len(reference) // block
    if count < hold_blocks or not np.all(np.isfinite(reference)) or not np.all(np.isfinite(residual)):
        return float("inf")
    ref_power = np.mean(reference[:count * block].reshape(count, block) ** 2, axis=1)
    err_power = np.mean(residual[:count * block].reshape(count, block) ** 2, axis=1)
    reached = (ref_power > 0.0) & (err_power <= ref_power * 10.0 ** (-attenuation_db / 10.0))
    holds = np.convolve(reached.astype(int), np.ones(hold_blocks, dtype=int), mode="valid")
    matches = np.flatnonzero(holds == hold_blocks)
    return float((matches[0] + hold_blocks) * block / fs) if matches.size else float("inf")


@pytest.fixture(scope="module")
def scenario() -> dict[str, np.ndarray]:
    """Preserve the original stress inputs and acceptance thresholds."""
    return generate_dummy_anc_stress_scenario()


def test_dummy_package_matches_kontrak2(tmp_path: Path) -> None:
    """Check schema, physical identity, bounds, and pickle-free serialization."""
    from config import N_SAMPLES, SCENARIO_REQUIRED_KEYS

    package = generate_dummy_anc_scenario()
    assert set(package) == set(SCENARIO_REQUIRED_KEYS)
    for key in ("x", "s", "d"):
        assert package[key].shape == (N_SAMPLES,)
        assert package[key].dtype == np.float64
        assert np.all(np.isfinite(package[key]))
    assert np.max(np.abs(package["x"])) <= 0.9
    assert np.max(np.abs(package["d"])) <= 1.0
    assert np.all(package["s"] == 0.0)
    for key, taps in (("h_p", 128), ("h_s", 64), ("h_s_hat", 64)):
        assert package[key].shape == (taps,)
        assert package[key].dtype == np.float64
        assert np.isclose(np.sum(package[key] ** 2), 1.0, atol=1e-6)
    np.testing.assert_allclose(
        package["d"], signal.lfilter(package["h_p"], [1.0], package["x"]) + package["s"], atol=1e-12
    )
    assert package["fs"].dtype == np.int64 and package["fs"].shape == ()
    assert package["fs"].item() == 16000
    meta = json.loads(package["meta"].item())
    assert {"scenario", "source_type", "sources"} <= set(meta)
    assert meta["source_type"] == "synthetic"
    path = tmp_path / "dummy.npz"
    np.savez(path, **package)
    with np.load(path, allow_pickle=False) as loaded:
        for key, expected in package.items():
            np.testing.assert_array_equal(loaded[key], expected)


def test_convergence_time_requires_a_sustained_reduction() -> None:
    """An isolated low block or a stopped run must not masquerade as convergence."""
    reference = np.ones(1000)
    residual = reference.copy()
    residual[10:20] = 0.01  # Only 10 ms: shorter than the required 100 ms hold.
    residual[300:] = 0.1
    assert convergence_time(reference, residual, fs=1000) == pytest.approx(0.4)
    assert np.isinf(convergence_time(reference, reference, fs=1000))
    assert np.isinf(convergence_time(np.zeros(1000), np.zeros(1000), fs=1000))
    assert np.isinf(convergence_time(reference[:50], residual[:50], fs=1000))
    residual[-1] = np.nan
    assert np.isinf(convergence_time(reference, residual, fs=1000))


def _attenuation_db(reference: np.ndarray, residual: np.ndarray) -> float:
    """Return power reduction in decibels for matching signal slices."""
    return float(10.0 * np.log10(np.mean(reference**2) / (np.mean(residual**2) + 1e-18)))


@pytest.mark.parametrize("algorithm", [
    "jalankan_filter_statis", "jalankan_lms", "jalankan_nlms", "jalankan_rls", "jalankan_fxlms",
    "jalankan_fxlms_subband", "jalankan_fxlms_vss_robust",
])
def test_contract_compliance(scenario: dict[str, np.ndarray], algorithm: str) -> None:
    """Check all seven algorithm outputs against Kontrak 3 keys, types, and shapes."""
    from src.adaptive_core import jalankan_fxlms, jalankan_lms, jalankan_nlms, jalankan_rls
    from src.novel_anc import jalankan_fxlms_vss_robust, jalankan_fxlms_subband
    from src.static_filters import jalankan_filter_statis

    x, d, h_s, h_s_hat = (scenario[k] for k in ("x", "d", "h_s", "h_s_hat"))
    runners = {fn.__name__: fn for fn in (
        jalankan_filter_statis, jalankan_lms, jalankan_nlms, jalankan_rls, jalankan_fxlms,
        jalankan_fxlms_subband, jalankan_fxlms_vss_robust,
    )}
    results = (runners[algorithm](x, d, h_s, h_s_hat),)
    n = len(d)
    for result in results:
        assert isinstance(result, dict) and set(result) == REQUIRED_KEYS
        assert isinstance(result["name"], str) and result["name"]
        assert isinstance(result["diverged"], (bool, np.bool_))
        assert isinstance(result["runtime_sec"], float)
        assert np.isfinite(result["runtime_sec"]) and result["runtime_sec"] >= 0.0
        for key in ("e", "y", "y_sec", "mse_inst"):
            assert result[key].shape == (n,) and result[key].dtype == np.float64
        assert isinstance(result["w_final"], np.ndarray)
        assert result["w_final"].ndim == 1 and result["w_final"].size > 0
        assert result["w_final"].dtype == np.float64
        assert result["w_norm_hist"].dtype == np.float64
        assert result["w_norm_hist"].ndim == 1
        assert 1 <= len(result["w_norm_hist"]) <= n
        np.testing.assert_allclose(result["mse_inst"], result["e"] ** 2, equal_nan=True)
        if not result["diverged"]:
            for key in ("e", "y", "y_sec", "w_final", "w_norm_hist", "mse_inst"):
                assert np.all(np.isfinite(result[key])), (algorithm, key)
            np.testing.assert_allclose(result["e"], d - result["y_sec"], atol=1e-12)


def test_static_filter_zplane() -> None:
    """Verify FIR stability and finite frequency/group-delay analysis."""
    from src.static_filters import analisis_filter, rancang_filter_fir

    b, a = rancang_filter_fir("lowpass", 1000.0)
    result = analisis_filter(b, a)
    assert result["is_stable"] is True
    assert result["poles"].size == 0 or np.allclose(result["poles"], 0.0)
    assert result["mag_db"].shape == result["freqs"].shape
    assert result["group_delay"].shape == result["group_delay_freqs"].shape
    assert np.all(np.isfinite(result["mag_db"]))
    assert np.all(np.isfinite(result["group_delay"]))


def test_fxlms_attenuation_and_speed(scenario: dict[str, np.ndarray]) -> None:
    """Require FxLMS to attenuate the stationary segment within the runtime budget."""
    from src.adaptive_core import jalankan_fxlms

    jalankan_fxlms(scenario["x"][:256], scenario["d"][:256], scenario["h_s"], scenario["h_s_hat"])
    result = jalankan_fxlms(scenario["x"], scenario["d"], scenario["h_s"], scenario["h_s_hat"])
    fs = 16000
    stationary = slice(2 * fs, int(4.5 * fs))
    assert result["diverged"] is False
    assert _attenuation_db(scenario["d"][stationary], result["e"][stationary]) > 15.0
    assert result["runtime_sec"] < 1.5


def test_subband_faster_convergence(scenario: dict[str, np.ndarray]) -> None:
    """Compare early MSE and final attenuation of Subband FxLMS against FxLMS."""
    from src.adaptive_core import jalankan_fxlms
    from src.novel_anc import jalankan_fxlms_subband

    x, d, h_s, h_s_hat = (scenario[k] for k in ("x", "d", "h_s", "h_s_hat"))
    baseline = jalankan_fxlms(x, d, h_s, h_s_hat)
    subband = jalankan_fxlms_subband(x, d, h_s, h_s_hat)
    fs = 16000
    early = slice(int(0.1 * fs), int(0.6 * fs))
    final = slice(7 * fs, int(9.5 * fs))
    assert baseline["diverged"] is False
    assert subband["diverged"] is False
    assert np.mean(subband["mse_inst"][early]) < np.mean(baseline["mse_inst"][early])
    assert _attenuation_db(d[final], subband["e"][final]) > 15.0


@pytest.mark.parametrize("seed", [7, 42, 123])
def test_subband_reaches_sustained_15db_sooner_on_kontrak2_dummy(seed: int) -> None:
    """Measure elapsed time to the same 15 dB target before the impulse at 5 s."""
    from src.adaptive_core import jalankan_fxlms
    from src.novel_anc import jalankan_fxlms_subband

    package = generate_dummy_anc_scenario(seed=seed)
    x, d, h_s, h_s_hat = (package[k] for k in ("x", "d", "h_s", "h_s_hat"))
    baseline = jalankan_fxlms(x, d, h_s, h_s_hat)
    subband = jalankan_fxlms_subband(x, d, h_s, h_s_hat)
    assert baseline["diverged"] is False
    assert subband["diverged"] is False
    fs = int(package["fs"].item())
    before_impulse = slice(0, 5 * fs)
    baseline_time = convergence_time(d[before_impulse], baseline["e"][before_impulse], fs)
    subband_time = convergence_time(d[before_impulse], subband["e"][before_impulse], fs)
    assert np.isfinite(baseline_time) and np.isfinite(subband_time)
    assert subband_time < baseline_time, (subband_time, baseline_time)


def test_robust_vss_impulse_stability(scenario: dict[str, np.ndarray]) -> None:
    """Check robust FxLMS remains stable and attenuates noise after the impulse."""
    from src.novel_anc import jalankan_fxlms_vss_robust

    result = jalankan_fxlms_vss_robust(
        scenario["x"], scenario["d"], scenario["h_s"], scenario["h_s_hat"],
    )
    tail = slice(int(5.5 * 16000), int(9.5 * 16000))
    assert result["diverged"] is False
    assert _attenuation_db(scenario["d"][tail], result["e"][tail]) > 15.0


def test_divergence_guard_phase_error(scenario: dict[str, np.ndarray]) -> None:
    """Verify a 180-degree secondary-path estimate error trips FxLMS divergence guard."""
    from src.adaptive_core import jalankan_fxlms

    result = jalankan_fxlms(
        scenario["x"], scenario["d"], scenario["h_s"], -scenario["h_s"]
    )
    assert result["diverged"] is True
    assert np.isnan(result["e"][-1]), "Unprocessed residual must not be reported as zero"
