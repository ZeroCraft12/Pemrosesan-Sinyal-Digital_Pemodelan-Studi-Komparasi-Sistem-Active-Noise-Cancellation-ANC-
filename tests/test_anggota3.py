"""Tes penerimaan Anggota 3: mesin tiruan, metrik, visualizer, dan benchmark."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure
from scipy import signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.mock_engine import jalankan_mesin_tiruan  # noqa: E402
from experiments.run_benchmark import (  # noqa: E402
    cari_file_skenario,
    jalankan_benchmark,
    muat_skenario,
)
from src.metrics import (  # noqa: E402
    evaluasi_hasil_anc,
    hitung_delta_snr,
    hitung_kualitas_suara,
    hitung_redaman,
    hitung_redaman_psd_pita,
    hitung_waktu_konvergensi_ms,
)
from src.visualizer import (  # noqa: E402
    gambar_degradasi_adc,
    gambar_filter_bank_3pita,
    gambar_galat_fasa,
    gambar_gelombang,
    gambar_heatmap_kegagalan,
    gambar_kurva_belajar,
    gambar_pole_zero,
    gambar_psd,
    gambar_respons_filter,
    gambar_spektrogram,
)
from tests.test_contracts import validate_algorithm_result  # noqa: E402


def _sinyal_dummy(n: int = 4000, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Pasangan sinyal target dan residual yang sudah diredam 10x."""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / 16000.0
    d = 0.4 * np.sin(2 * np.pi * 150 * t) + 0.05 * rng.standard_normal(n)
    return d, 0.1 * d


def test_mock_engine_matches_kontrak3_and_decays() -> None:
    """Mesin tiruan lolos validator Kontrak 3 dan MSE-nya menurun."""
    d, _ = _sinyal_dummy()
    hasil = jalankan_mesin_tiruan(np.zeros_like(d), d, M=32, seed=7)
    assert validate_algorithm_result(hasil, expected_len=len(d)) is True

    awal = float(np.mean(hasil["mse_inst"][: len(d) // 10]))
    akhir = float(np.mean(hasil["mse_inst"][-len(d) // 10:]))
    assert akhir < awal

    # mode divergen: sisa sampel NaN dan riwayat bobot dipotong di titik henti
    divergen = jalankan_mesin_tiruan(np.zeros_like(d), d, M=32, seed=7, diverged=True)
    assert divergen["diverged"] is True
    assert np.isnan(divergen["e"][-1])
    assert len(divergen["w_norm_hist"]) == len(d) // 2


def test_noise_attenuation_identity_and_speech_removal() -> None:
    """Redaman 20 dB untuk residual 0.1x, termasuk saat ada ucapan yang dibuang."""
    d, e = _sinyal_dummy()
    assert hitung_redaman(d, 0.1 * d) == pytest.approx(20.0, abs=1e-6)

    s = 0.3 * np.sin(2 * np.pi * 220 * np.arange(d.size) / 16000.0)
    bising_masuk = d
    bising_keluar = 0.1 * d
    assert hitung_redaman(s + bising_masuk, s + bising_keluar, s) == pytest.approx(
        20.0, abs=1e-6
    )

    # daya nol tidak terdefinisi -> NaN, bukan error
    assert np.isnan(hitung_redaman(np.zeros(64), np.zeros(64)))


def test_delta_snr_and_bandwise() -> None:
    """ΔSNR dan redaman PSD per pita masuk akal pada sinyal ucapan+bising."""
    n = 8000
    t = np.arange(n) / 16000.0
    s = 0.3 * np.sin(2 * np.pi * 300 * t)
    bising = 0.05 * np.random.default_rng(2).standard_normal(n)

    delta = hitung_delta_snr(s, s + bising, s + 0.1 * bising)
    assert delta == pytest.approx(20.0, abs=0.2)

    # ucapan dikurangkan dulu supaya pita low tidak didominasi nada ucapan
    pita = hitung_redaman_psd_pita(s + bising, s + 0.1 * bising, s=s)
    assert set(pita) == {"atten_low_db", "atten_mid_db", "atten_high_db"}
    assert pita["atten_low_db"] > 10.0

    assert np.isnan(hitung_delta_snr(np.zeros(n), np.zeros(n), np.zeros(n)))


def test_convergence_time_t90() -> None:
    """T90 mendekati waktu transisi dan inf bila tidak ada penurunan."""
    fs = 1000
    n = 2000
    mse = np.ones(n)
    mse[n // 2:] = 0.01  # turun tajam pada detik ke-1

    t90 = hitung_waktu_konvergensi_ms(mse, fs=fs, smooth_ms=1.0)
    assert np.isfinite(t90)
    assert 900.0 <= t90 <= 1100.0

    assert np.isinf(hitung_waktu_konvergensi_ms(np.ones(100), fs=fs))
    assert np.isinf(hitung_waktu_konvergensi_ms(np.full(100, np.nan), fs=fs))


def test_speech_quality_returns_stoi_and_lsd() -> None:
    """Kualitas ucapan mengembalikan STOI dan LSD; sinyal kosong -> NaN."""
    n = 8000
    rng = np.random.default_rng(3)
    t = np.arange(n) / 16000.0
    s = 0.3 * np.sin(2 * np.pi * 440 * t) * (1.0 + 0.2 * np.sin(2 * np.pi * 3 * t))
    e = s + 0.02 * rng.standard_normal(n)

    kualitas = hitung_kualitas_suara(s, e, fs=16000)
    assert set(kualitas) == {"stoi", "lsd_db"}
    assert np.isfinite(kualitas["lsd_db"])
    if np.isfinite(kualitas["stoi"]):
        assert -1.0 <= kualitas["stoi"] <= 1.0

    assert np.isnan(hitung_kualitas_suara(np.zeros(n), np.zeros(n))["stoi"])


def _skenario_tiny(n: int = 2048) -> dict:
    """Skenario Kontrak 2 kecil buat uji integrasi benchmark."""
    rng = np.random.default_rng(11)
    t = np.arange(n) / 16000.0
    x = 0.5 * np.sin(2 * np.pi * 200 * t) + 0.03 * rng.standard_normal(n)

    h_p = np.zeros(128)
    h_p[10] = 0.8
    h_p[11] = 0.6
    h_p /= np.linalg.norm(h_p)

    h_s = np.zeros(64)
    h_s[5] = 1.0

    s = np.zeros(n)
    d = signal.lfilter(h_p, [1.0], x) + s
    meta = {"scenario": "tiny", "source_type": "secondary", "sources": {"noise": "synthetic"}}

    return {
        "x": x,
        "s": s,
        "d": d,
        "h_p": h_p,
        "h_s": h_s,
        "h_s_hat": h_s.copy(),
        "fs": 16000,
        "meta": json.dumps(meta),
        "meta_dict": meta,
        "name": "tiny",
    }


def test_evaluate_all_row_shape() -> None:
    """evaluasi_hasil_anc mengembalikan semua kolom metrik yang dipakai tabel."""
    skenario = _skenario_tiny()
    hasil = jalankan_mesin_tiruan(skenario["x"], skenario["d"], M=16)
    baris = evaluasi_hasil_anc(hasil, skenario)

    kolom_wajib = {
        "scenario", "method", "runtime_sec", "diverged",
        "noise_attenuation_db", "delta_snr_db", "t90_ms", "stoi", "lsd_db",
        "final_mse_db", "atten_low_db", "atten_mid_db", "atten_high_db",
    }
    assert kolom_wajib <= set(baris)
    assert baris["scenario"] == "tiny"
    assert baris["method"] == "Mock-ANC"
    assert np.isfinite(baris["noise_attenuation_db"])


@pytest.mark.parametrize("with_nan", [False, True])
def test_metrics_tolerate_diverged_tail(with_nan: bool) -> None:
    """Metrik tidak boleh crash saat residual punya ekor NaN karena divergen."""
    d, e = _sinyal_dummy(n=2000)
    if with_nan:
        e = e.copy()
        e[1000:] = np.nan

    assert np.isfinite(hitung_redaman(d, e))
    t90 = hitung_waktu_konvergensi_ms((d - np.nan_to_num(e)) ** 2)
    assert isinstance(t90, float) and not np.isnan(t90)


def test_visualizers_return_figures(tmp_path: Path) -> None:
    """Tiap fungsi gambar mengembalikan Figure dan menulis PNG bila diminta."""
    d, e = _sinyal_dummy(n=3000)
    hasil = jalankan_mesin_tiruan(np.zeros_like(d), d, M=16, seed=2)
    results = [hasil]
    h = np.ones(8) / np.sqrt(8)
    zeros = np.array([1.0 + 0.0j])

    gambar = {
        "waveform": gambar_gelombang(d, e, simpan_ke=tmp_path / "waveform.png"),
        "psd": gambar_psd(d, results, simpan_ke=tmp_path / "psd.png"),
        "spectrogram": gambar_spektrogram(d, e, simpan_ke=tmp_path / "spectrogram.png"),
        "learning": gambar_kurva_belajar(results, simpan_ke=tmp_path / "learning.png"),
        "polezero": gambar_pole_zero(zeros, np.array([], dtype=complex), simpan_ke=tmp_path / "pz.png"),
        "phase": gambar_galat_fasa([0, 45, 90], [20.0, 5.0, -3.0], simpan_ke=tmp_path / "phase.png"),
        "adc": gambar_degradasi_adc([16, 8, 4], [90, 45, 20], [20, 16, 8], simpan_ke=tmp_path / "adc.png"),
        "heatmap": gambar_heatmap_kegagalan(
            np.array([[10.0, 5.0], [8.0, -2.0]]),
            ["S1", "S2"], ["A", "B"], simpan_ke=tmp_path / "heat.png",
        ),
        "filter": gambar_respons_filter(h, np.array([1.0]), simpan_ke=tmp_path / "fir.png"),
        "bandbank": gambar_filter_bank_3pita(simpan_ke=tmp_path / "bank.png"),
    }

    berkas_diharapkan = {
        "waveform": "waveform.png",
        "psd": "psd.png",
        "spectrogram": "spectrogram.png",
        "learning": "learning.png",
        "polezero": "pz.png",
        "phase": "phase.png",
        "adc": "adc.png",
        "heatmap": "heat.png",
        "filter": "fir.png",
        "bandbank": "bank.png",
    }

    for nama, fig in gambar.items():
        assert isinstance(fig, Figure), nama
        assert (tmp_path / berkas_diharapkan[nama]).exists()
    assert len(gambar) >= 7


def test_benchmark_helpers_and_light_run(tmp_path: Path) -> None:
    """Skenario kecil bisa disimpan, dimuat, dan dijalankan satu metode via runner."""
    skenario = _skenario_tiny()
    npz_path = tmp_path / "tiny.npz"
    np.savez_compressed(
        npz_path,
        x=skenario["x"],
        s=skenario["s"],
        d=skenario["d"],
        h_p=skenario["h_p"],
        h_s=skenario["h_s"],
        h_s_hat=skenario["h_s_hat"],
        fs=np.int64(16000),
        meta=skenario["meta"],
    )

    dimuat = muat_skenario(npz_path)
    assert dimuat["name"] == "tiny"
    assert dimuat["fs"] == 16000
    assert cari_file_skenario(dir_data=tmp_path) == [npz_path]

    frame = jalankan_benchmark(
        [npz_path],
        ["FxLMS"],
        dir_keluaran=tmp_path / "results",
        simpan_gambar=False,
        simpan_audio=False,
        jalankan_failure=False,
    )
    assert len(frame) == 1
    assert frame.iloc[0]["method"] == "FxLMS"
    assert frame.iloc[0]["scenario"] == "tiny"
    assert (tmp_path / "results" / "benchmark_summary.csv").exists()


def test_failure_diagnostics_outputs(tmp_path: Path) -> None:
    """Sapuan fasa dan ADC menghasilkan CSV serta gambar kegagalan."""
    skenario = _skenario_tiny()
    npz_path = tmp_path / "tiny.npz"
    np.savez_compressed(
        npz_path,
        x=skenario["x"],
        s=skenario["s"],
        d=skenario["d"],
        h_p=skenario["h_p"],
        h_s=skenario["h_s"],
        h_s_hat=skenario["h_s_hat"],
        fs=np.int64(16000),
        meta=skenario["meta"],
    )

    frame = jalankan_benchmark(
        [npz_path],
        ["FxLMS"],
        dir_keluaran=tmp_path / "results",
        simpan_gambar=True,
        simpan_audio=False,
        jalankan_failure=True,
    )
    assert (tmp_path / "results" / "failure_mode_phase.csv").exists()
    assert (tmp_path / "results" / "failure_mode_adc.csv").exists()
    assert (tmp_path / "results" / "figures" / "phase_failure_curve.png").exists()
    assert not frame.empty


@pytest.mark.parametrize('wrap', [str, np.asarray])
def test_metadata_supports_uploaded_and_npz_scenarios(wrap):
    from src.metrics import urai_meta_json
    meta = {'source_type': 'speech_noise_mix', 'snr_in_db': -5.0}
    assert urai_meta_json(wrap(json.dumps(meta))) == meta


def test_default_benchmark_exports_audio(tmp_path):
    import soundfile as sf
    scenario = _skenario_tiny()
    path = tmp_path / 'tiny.npz'
    np.savez_compressed(path, **{k: scenario[k] for k in ('x', 's', 'd', 'h_p', 'h_s', 'h_s_hat', 'fs', 'meta')})
    jalankan_benchmark([path], ['FxLMS'], dir_keluaran=tmp_path / 'out',
                       simpan_gambar=False, jalankan_failure=False)
    before, fs = sf.read(tmp_path / 'out/audio/tiny__before.wav')
    after, fs_after = sf.read(tmp_path / 'out/audio/tiny__FxLMS__after.wav')
    assert fs == fs_after == scenario['fs']
    assert before.shape == after.shape == scenario['d'].shape
    np.testing.assert_allclose(before, np.clip(scenario['d'], -1, 1), atol=4e-5)


def test_adc_sweep_keeps_original_acoustic_target(monkeypatch):
    import experiments.run_benchmark as runner
    scenario = _skenario_tiny()
    inputs = []
    def capture(x, d, h_s, h_s_hat, **params):
        inputs.append(x.copy())
        np.testing.assert_array_equal(d, scenario['d'])
        return {'e': d.copy(), 'diverged': False}
    monkeypatch.setitem(runner.REGISTRI_METODE, 'capture', (capture, {}))
    frame = runner.sweep_adc(scenario, 'capture')
    assert len(frame) == len(inputs) == 9
    assert not np.array_equal(inputs[4], scenario['x'])


def test_t90_requires_sustained_reduction():
    mse = np.ones(10000)
    mse[100:105] = 0
    mse[9000:] = 0.1
    t90 = hitung_waktu_konvergensi_ms(mse, fs=1000, smooth_ms=1)
    assert 9099 <= t90 <= 9100


def test_t90_does_not_bridge_invalid_samples():
    mse = np.ones(10000)
    mse[9000:9050] = 0.1
    mse[9050] = np.nan
    mse[9051:] = 0.1
    assert np.isinf(hitung_waktu_konvergensi_ms(mse, fs=1000, smooth_ms=1))


def test_benchmark_routes_adc_to_s5(tmp_path, monkeypatch):
    import experiments.run_benchmark as runner
    paths = []
    for name in ('S4_phase', 'S5_adc'):
        scenario = _skenario_tiny()
        scenario['meta'] = json.dumps({'scenario': name})
        path = tmp_path / f'{name}.npz'
        np.savez_compressed(path, **{k: scenario[k] for k in ('x', 's', 'd', 'h_p', 'h_s', 'h_s_hat', 'fs', 'meta')})
        paths.append(path)
    calls = []
    def capture(scenario, **kwargs):
        calls.append((scenario['name'], kwargs['skenario_adc']['name']))
    monkeypatch.setattr(runner, 'diagnostik_kegagalan', capture)
    runner.jalankan_benchmark(paths, ['FxLMS'], dir_keluaran=tmp_path / 'out',
                             simpan_gambar=False, simpan_audio=False)
    assert calls == [('S4_phase', 'S5_adc')]
