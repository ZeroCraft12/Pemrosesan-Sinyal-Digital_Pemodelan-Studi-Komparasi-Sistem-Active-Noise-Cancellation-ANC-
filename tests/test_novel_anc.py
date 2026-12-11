"""Focused contract and dtype tests for the novel ANC algorithms."""

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.novel_anc import jalankan_fxlms_vss_robust, jalankan_fxlms_subband  # noqa: E402


REQUIRED_KEYS = {
    "name", "e", "y", "y_sec", "w_final", "w_norm_hist",
    "mse_inst", "runtime_sec", "diverged",
}


def test_novel_algorithms_return_contract3_float64_arrays() -> None:
    n = 96
    x = np.sin(2.0 * np.pi * 440.0 * np.arange(n) / 16000.0).astype(np.float64)
    d = (0.1 * x).astype(np.float64)
    path = np.array([1.0], dtype=np.float64)
    results = (
        jalankan_fxlms_subband(x, d, path, path, M_bands=(8, 6, 4)),
        jalankan_fxlms_vss_robust(x, d, path, path, M=8),
    )
    for result in results:
        assert set(result) == REQUIRED_KEYS
        for key in ("e", "y", "y_sec", "w_final", "w_norm_hist", "mse_inst"):
            assert result[key].dtype == np.float64
        assert result["e"].shape == result["y"].shape == (n,)
        assert result["w_norm_hist"].shape == (n,)


def test_robust_raw_update_matches_first_sample_formula() -> None:
    """Keep the original VSS/leak formula available without normalization."""
    x, d = np.array([0.2]), np.array([0.1])
    result = jalankan_fxlms_vss_robust(x, d, np.ones(1), np.ones(1), M=1, normalized=False)
    sigma_e2 = 0.01 * 0.1**2
    sigma_xp2 = 0.01 * 0.2**2
    mu = np.clip(0.02 / (1.0 + 2.0 * sigma_e2 / (sigma_xp2 + 1e-8)), 1e-5, 0.02)
    expected = mu * 0.4 * np.tanh(0.1 / 0.4) * 0.2
    np.testing.assert_allclose(result["w_final"], [expected], rtol=1e-12)
