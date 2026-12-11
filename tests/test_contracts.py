"""Kontrak 1-3 validation suite for scenarios, curated data, and algorithm outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.acoustic_paths import terapkan_lintasan_akustik  # noqa: E402

CORE_SCENARIOS = (
    "S1_stationary_office.npz",
    "S1_stationary_car.npz",
    "S2_transition_office_to_traffic.npz",
    "S3_impulsive_horn_speech.npz",
    "S4_phase_error_base.npz",
    "S5_adc_stress_base.npz",
)

KONTRAK3_REQUIRED_KEYS = (
    "name",
    "e",
    "y",
    "y_sec",
    "w_final",
    "w_norm_hist",
    "mse_inst",
    "runtime_sec",
    "diverged",
)


def validate_algorithm_result(res: dict[str, Any], expected_len: int = config.N_SAMPLES) -> bool:
    """Validate an ANC algorithm output dictionary against Kontrak 3.

    Raises ``AssertionError`` if any required field, shape, dtype, or numeric
    invariant is violated, and returns ``True`` when valid.
    """
    assert isinstance(res, dict), f"Result must be a dict, got {type(res).__name__}"

    missing = [key for key in KONTRAK3_REQUIRED_KEYS if key not in res]
    assert not missing, f"Missing Kontrak 3 keys: {missing}"

    assert isinstance(res["name"], str) and len(res["name"].strip()) > 0, (
        "Field 'name' must be a non-empty str"
    )
    assert isinstance(res["diverged"], (bool, np.bool_)), (
        f"Field 'diverged' must be bool, got {type(res['diverged']).__name__}"
    )
    assert isinstance(res["runtime_sec"], (int, float, np.floating)), (
        f"Field 'runtime_sec' must be numeric, got {type(res['runtime_sec']).__name__}"
    )
    runtime_val = float(res["runtime_sec"])
    assert np.isfinite(runtime_val) and runtime_val >= 0.0, (
        f"Field 'runtime_sec' must be finite and >= 0, got {runtime_val}"
    )

    diverged = bool(res["diverged"])
    for key in ("e", "y", "y_sec", "mse_inst"):
        arr = res[key]
        assert isinstance(arr, np.ndarray), f"Field '{key}' must be np.ndarray"
        assert arr.shape == (expected_len,), (
            f"Field '{key}' must have shape ({expected_len},), got {arr.shape}"
        )
        assert np.issubdtype(arr.dtype, np.number), (
            f"Field '{key}' must have numeric dtype, got {arr.dtype}"
        )
        if not diverged:
            assert np.all(np.isfinite(arr)), f"Field '{key}' contains NaN/Inf while diverged=False"

    if not diverged:
        assert np.all(res["mse_inst"] >= 0.0), "Field 'mse_inst' must be non-negative"

    w_final = res["w_final"]
    if isinstance(w_final, np.ndarray):
        assert w_final.ndim == 1 and w_final.size > 0, "1D non-empty w_final required"
        if not diverged:
            assert np.all(np.isfinite(w_final)), "w_final contains NaN/Inf"
    elif isinstance(w_final, (list, tuple)):
        assert len(w_final) > 0, "Subband w_final list/tuple must be non-empty"
        for idx, sub_w in enumerate(w_final):
            assert isinstance(sub_w, np.ndarray) and sub_w.ndim == 1 and sub_w.size > 0, (
                f"w_final[{idx}] must be a non-empty 1D np.ndarray"
            )
            if not diverged:
                assert np.all(np.isfinite(sub_w)), f"w_final[{idx}] contains NaN/Inf"
    else:
        raise AssertionError(
            f"Field 'w_final' must be np.ndarray or list/tuple of np.ndarray, got {type(w_final).__name__}"
        )

    w_hist = res["w_norm_hist"]
    assert isinstance(w_hist, np.ndarray) and w_hist.ndim == 1, (
        "Field 'w_norm_hist' must be a 1D np.ndarray"
    )
    assert 1 <= len(w_hist) <= expected_len, (
        f"Field 'w_norm_hist' length must be in [1, {expected_len}], got {len(w_hist)}"
    )
    if not diverged:
        assert np.all(np.isfinite(w_hist)) and np.all(w_hist >= 0.0), (
            "Field 'w_norm_hist' must be finite and non-negative"
        )

    return True


def _discover_scenario_files() -> list[Path]:
    if not config.DATA_SCENARIOS_DIR.exists():
        return []
    return sorted(config.DATA_SCENARIOS_DIR.glob("*.npz"), key=lambda p: p.name)


SCENARIO_FILES = _discover_scenario_files()


def test_core_scenarios_exist() -> None:
    """Ensure all 6 required core S1-S5 scenario files exist in data/scenarios/."""
    existing = {p.name for p in _discover_scenario_files()}
    missing = [name for name in CORE_SCENARIOS if name not in existing]
    assert not missing, f"Missing core scenario .npz files: {missing}"


@pytest.mark.parametrize(
    "npz_path",
    SCENARIO_FILES if SCENARIO_FILES else [pytest.param(None, marks=pytest.mark.skip(reason="No .npz files found"))],
    ids=lambda p: p.name if p is not None else "missing",
)
def test_scenario_npz_kontrak2(npz_path: Path) -> None:
    """Verify Kontrak 2 schema, dtypes, shapes, bounds, energy, and physical convolution."""
    with np.load(npz_path, allow_pickle=False) as data:
        missing_keys = [k for k in config.SCENARIO_REQUIRED_KEYS if k not in data.files]
        assert not missing_keys, f"{npz_path.name} missing keys: {missing_keys}"

        x = data["x"]
        s = data["s"]
        d = data["d"]
        h_p = data["h_p"]
        h_s = data["h_s"]
        h_s_hat = data["h_s_hat"]
        fs = data["fs"]
        meta_raw = data["meta"]

    for name, arr in (("x", x), ("s", s), ("d", d)):
        assert arr.shape == (config.N_SAMPLES,), f"{npz_path.name} {name}.shape={arr.shape}"
        assert arr.dtype == np.float64, f"{npz_path.name} {name}.dtype={arr.dtype}"
        assert np.all(np.isfinite(arr)), f"{npz_path.name} {name} contains NaN/Inf"

    assert h_p.shape == (config.PRIMARY_PATH_TAPS,), f"{npz_path.name} h_p.shape={h_p.shape}"
    assert h_s.shape == (config.SECONDARY_PATH_TAPS,), f"{npz_path.name} h_s.shape={h_s.shape}"
    assert h_s_hat.shape == (config.SECONDARY_PATH_TAPS,), (
        f"{npz_path.name} h_s_hat.shape={h_s_hat.shape}"
    )

    for name, h in (("h_p", h_p), ("h_s", h_s), ("h_s_hat", h_s_hat)):
        assert h.dtype == np.float64, f"{npz_path.name} {name}.dtype={h.dtype}"
        assert np.all(np.isfinite(h)), f"{npz_path.name} {name} contains NaN/Inf"
        energy = float(np.sum(h**2))
        assert np.isclose(energy, 1.0, atol=1e-6), (
            f"{npz_path.name} {name} unit energy violated: {energy}"
        )

    assert float(np.max(np.abs(x))) <= 0.9001, f"{npz_path.name} max(|x|) exceeded 0.9001"
    assert float(np.max(np.abs(d))) <= 1.0, f"{npz_path.name} max(|d|) exceeded 1.0"

    expected_d = terapkan_lintasan_akustik(x, h_p) + s
    assert np.allclose(d, expected_d, atol=1e-10), (
        f"{npz_path.name} physical convolution identity d == terapkan_lintasan_akustik(x, h_p) + s failed"
    )

    assert int(np.asarray(fs).item()) == config.FS, f"{npz_path.name} fs != {config.FS}"

    meta_str = str(np.asarray(meta_raw).item()) if np.asarray(meta_raw).ndim == 0 else str(meta_raw)
    meta = json.loads(meta_str)
    assert isinstance(meta, dict), f"{npz_path.name} meta is not a JSON object"
    for req_meta_key in ("scenario", "source_type", "sources"):
        assert req_meta_key in meta, f"{npz_path.name} meta missing '{req_meta_key}'"


def test_secondary_curated_under_8mb() -> None:
    """Ensure data/secondary_curated/ stays compact (< 8 MB) for GitHub submission."""
    assert config.DATA_CURATED_DIR.exists(), "data/secondary_curated/ does not exist"
    files = [p for p in config.DATA_CURATED_DIR.rglob("*") if p.is_file()]
    assert files, "data/secondary_curated/ contains no files"
    total_bytes = sum(p.stat().st_size for p in files)
    assert total_bytes < 8 * 1024 * 1024, (
        f"data/secondary_curated/ size {total_bytes / (1024 * 1024):.2f} MB exceeds 8 MB limit"
    )


def test_validate_algorithm_result_mock() -> None:
    """Unit test Kontrak 3 validator on valid and invalid mock algorithm results."""
    n = 1600
    valid_res = {
        "name": "Mock-Subband-FxLMS",
        "e": np.zeros(n, dtype=np.float64),
        "y": np.zeros(n, dtype=np.float64),
        "y_sec": np.zeros(n, dtype=np.float64),
        "w_final": [np.zeros(32, dtype=np.float64), np.zeros(32, dtype=np.float64)],
        "w_norm_hist": np.zeros(n // 16, dtype=np.float64),
        "mse_inst": np.zeros(n, dtype=np.float64),
        "runtime_sec": 0.015,
        "diverged": False,
    }
    assert validate_algorithm_result(valid_res, expected_len=n) is True

    missing_key_res = dict(valid_res)
    del missing_key_res["y_sec"]
    with pytest.raises(AssertionError):
        validate_algorithm_result(missing_key_res, expected_len=n)

    bad_shape_res = dict(valid_res)
    bad_shape_res["e"] = np.zeros(n - 1, dtype=np.float64)
    with pytest.raises(AssertionError):
        validate_algorithm_result(bad_shape_res, expected_len=n)

    nan_undiverged_res = dict(valid_res)
    nan_undiverged_res["e"] = np.full(n, np.nan, dtype=np.float64)
    with pytest.raises(AssertionError):
        validate_algorithm_result(nan_undiverged_res, expected_len=n)
