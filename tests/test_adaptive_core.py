"""Regression checks for physical paths, RLS identification, and stopped runs."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive_core import jalankan_fxlms, jalankan_lms, jalankan_nlms, jalankan_rls  # noqa: E402
from src.novel_anc import jalankan_fxlms_vss_robust, jalankan_fxlms_subband  # noqa: E402


@pytest.mark.parametrize("runner", [jalankan_lms, jalankan_nlms, jalankan_rls, jalankan_fxlms,
                                    jalankan_fxlms_subband, jalankan_fxlms_vss_robust])
@pytest.mark.parametrize("bad_sample", [11.0, np.nan, np.inf])
def test_diverged_runs_mark_unprocessed_samples(runner, bad_sample: float) -> None:
    """A failed run cannot accidentally pass attenuation checks on its zero tail."""
    x = np.ones(128, dtype=np.float64)
    d = np.full_like(x, bad_sample)
    result = runner(x, d, np.ones(1), np.ones(1))
    assert result["diverged"] is True
    if np.isnan(bad_sample):
        assert np.isnan(result["e"][0])
    else:
        assert result["e"][0] == bad_sample
    assert np.all(np.isnan(result["e"][1:]))
    assert np.all(np.isnan(result["mse_inst"][1:]))
    assert np.all(np.isnan(result["y"][1:]))
    assert np.all(np.isnan(result["y_sec"][1:]))


def test_fxlms_uses_actual_secondary_path() -> None:
    """The physical secondary output must equal causal convolution of anti-noise."""
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 0.1, 2048)
    h_s = np.array([0.0, 0.7, 0.2])
    d = signal.lfilter([0.0, 0.0, 0.4], [1.0], x)
    result = jalankan_fxlms(x, d, h_s, h_s, mu=1e-3)
    assert not result["diverged"]
    np.testing.assert_allclose(result["y_sec"], signal.lfilter(h_s, [1.0], result["y"]), atol=1e-12)
    np.testing.assert_allclose(result["e"], d - result["y_sec"], atol=1e-12)


@pytest.mark.parametrize("order", [16, 64])
def test_rls_identifies_a_known_fir(order: int) -> None:
    """RLS should learn known coefficients with an identity secondary path."""
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 0.2, 4096)
    expected = np.zeros(order)
    expected[:4] = [0.4, -0.2, 0.1, 0.05]
    d = signal.lfilter(expected, [1.0], x)
    result = jalankan_rls(x, d, M=order)
    assert not result["diverged"]
    np.testing.assert_allclose(result["w_final"], expected, atol=5e-4)
    assert np.mean(result["e"][-512:] ** 2) < 1e-8


@pytest.mark.parametrize("runner, expected_weight", [
    (jalankan_lms, 0.0004),
    (jalankan_fxlms, 0.0002),
    (jalankan_nlms, 0.01 * 0.1 * 0.2 / (0.2**2 + 1e-8)),
])
def test_adaptation_step_conventions(runner, expected_weight: float) -> None:
    """LMS includes the factor two; FxLMS and NLMS keep their own conventions."""
    result = runner(np.array([0.2]), np.array([0.1]), M=1, mu=0.01)
    np.testing.assert_allclose(result["w_final"], [expected_weight], rtol=1e-12)


@pytest.mark.parametrize("order", [0, 4, 15, 65, 16.5])
def test_rls_rejects_orders_outside_budget(order: float) -> None:
    """Reject invalid orders instead of silently truncating or allocating large matrices."""
    with pytest.raises(ValueError, match="16.*64"):
        jalankan_rls(np.ones(16), np.ones(16), M=order)


@pytest.mark.parametrize("runner", [jalankan_lms, jalankan_nlms, jalankan_rls, jalankan_fxlms,
                                    jalankan_fxlms_subband, jalankan_fxlms_vss_robust])
def test_rejects_mismatched_signal_lengths(runner) -> None:
    """Reject incompatible buffers before entering unchecked Numba kernels."""
    with pytest.raises(ValueError, match="equal"):
        runner(np.ones(10), np.ones(11), np.ones(1), np.ones(1))


@pytest.mark.parametrize("scenario_path", sorted((PROJECT_ROOT / "data/scenarios").glob("*.npz")),
                         ids=lambda path: path.stem)
def test_default_fxlms_variants_on_real_scenarios(scenario_path: Path) -> None:
    """Exercise the actual six scenario packages, beyond the synthetic acceptance signal."""
    with np.load(scenario_path, allow_pickle=False) as data:
        x, d, h_s, h_s_hat = (data[k] for k in ("x", "d", "h_s", "h_s_hat"))
    for runner in (jalankan_fxlms, jalankan_fxlms_subband, jalankan_fxlms_vss_robust):
        result = runner(x, d, h_s, h_s_hat)
        assert result["diverged"] is False, (scenario_path.name, runner.__name__)
        assert np.all(np.isfinite(result["e"]))
        np.testing.assert_allclose(result["y_sec"], signal.lfilter(h_s, [1.0], result["y"]), atol=1e-12)
        np.testing.assert_allclose(result["e"], d - result["y_sec"], atol=1e-12)
