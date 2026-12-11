"""Unit and DSP verification tests for Anggota 1 modules and acoustic scenarios."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.signal
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.acoustic_paths import (  # noqa: E402
    terapkan_lintasan_akustik,
    hitung_margin_stabilitas_fasa,
    konvolusi_manual,
    suntik_tunda,
    suntik_galat_fasa,
)
from src.adc_simulator import kuantisasi_sinyal, simulasi_turunkan_laju  # noqa: E402
from src.audio_loader import (  # noqa: E402
    muat_dan_standarkan_audio,
    muat_folder_primer,
    muat_audio_mentah,
    simpan_wav,
)


def test_audio_loader_resample_and_mono(tmp_path: Path) -> None:
    """Verify stereo-to-mono averaging and 44.1 kHz -> 16 kHz resampling."""
    sr_in = 44100
    dur = 2.0
    t = np.arange(int(sr_in * dur), dtype=np.float64) / sr_in
    ch_left = 0.6 * np.sin(2.0 * np.pi * 440.0 * t)
    ch_right = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.column_stack([ch_left, ch_right])

    wav_path = tmp_path / "stereo_44k.wav"
    sf.write(str(wav_path), stereo, sr_in, subtype="FLOAT")

    y, fs_out = muat_audio_mentah(wav_path, fs=config.FS)
    assert fs_out == config.FS
    assert y.ndim == 1
    assert y.dtype == np.float64
    assert abs(len(y) - int(round(dur * config.FS))) <= 2

    # Expected mono average amplitude is (0.6 + 0.2) / 2 = 0.4
    assert np.isclose(np.max(np.abs(y)), 0.4, atol=0.01)

    freqs = np.fft.rfftfreq(len(y), d=1.0 / config.FS)
    peak_freq = freqs[int(np.argmax(np.abs(np.fft.rfft(y))))]
    assert abs(peak_freq - 440.0) <= 1.0


def test_audio_loader_standardize_dc_peak_loop_zero_center_trim(tmp_path: Path) -> None:
    """Verify DC removal, 0.9 peak normalization, loop/zero padding, and center trim."""
    sr = config.FS

    # 1) Short 2.5s clip with large DC offset -> loop and zero padding to 160000
    t_short = np.arange(int(2.5 * sr), dtype=np.float64) / sr
    short_sig = 0.35 + 0.25 * np.sin(2.0 * np.pi * 250.0 * t_short)
    short_wav = tmp_path / "short_dc.wav"
    simpan_wav(short_wav, short_sig, fs=sr, subtype="FLOAT")

    y_loop = muat_dan_standarkan_audio(
        short_wav, fs=sr, duration=config.DURATION, peak_norm=config.PEAK_NORM, pad_mode="loop"
    )
    y_zero = muat_dan_standarkan_audio(
        short_wav, fs=sr, duration=config.DURATION, peak_norm=config.PEAK_NORM, pad_mode="zero"
    )

    for arr in (y_loop, y_zero):
        assert arr.shape == (config.N_SAMPLES,)
        assert arr.dtype == np.float64
        assert abs(float(np.mean(arr))) < 1e-12
        assert np.isclose(float(np.max(np.abs(arr))), config.PEAK_NORM, atol=1e-9)

    # Loop padding keeps energy in the second half; zero padding leaves a flat tail.
    assert float(np.std(y_loop[80000:])) > 0.1
    assert float(np.std(y_zero[80000:])) < 1e-9

    # 2) Long 14s clip: quiet edges, active 500 Hz tone in the middle 10s -> center trim
    t_long = np.arange(int(14.0 * sr), dtype=np.float64) / sr
    long_sig = np.zeros_like(t_long)
    mid_slice = slice(int(2.0 * sr), int(12.0 * sr))
    long_sig[mid_slice] = 0.5 * np.sin(2.0 * np.pi * 500.0 * t_long[mid_slice])
    long_wav = tmp_path / "long_center.wav"
    simpan_wav(long_wav, long_sig, fs=sr, subtype="FLOAT")

    y_center = muat_dan_standarkan_audio(
        long_wav, fs=sr, duration=config.DURATION, trim_mode="center"
    )
    assert y_center.shape == (config.N_SAMPLES,)
    assert float(np.mean(y_center[:8000] ** 2)) > 0.1
    assert float(np.mean(y_center[-8000:] ** 2)) > 0.1


def test_audio_loader_primary_fallback_and_scan(tmp_path: Path) -> None:
    """Verify graceful fallback on missing/empty dirs and classification on populated dir."""
    missing_res = muat_folder_primer(tmp_path / "does_not_exist")
    assert missing_res == {"available": False, "noise": {}, "speech": {}, "other": {}, "files": []}

    empty_dir = tmp_path / "empty_primary"
    empty_dir.mkdir()
    empty_res = muat_folder_primer(empty_dir)
    assert empty_res == {"available": False, "noise": {}, "speech": {}, "other": {}, "files": []}

    pop_dir = tmp_path / "populated_primary"
    pop_dir.mkdir()
    t = np.arange(config.FS * 2, dtype=np.float64) / config.FS
    tone = 0.5 * np.sin(2.0 * np.pi * 300.0 * t)
    simpan_wav(pop_dir / "noise_ac_kipas.wav", tone, fs=config.FS)
    simpan_wav(pop_dir / "speech_id_test.wav", tone, fs=config.FS)
    simpan_wav(pop_dir / "ambient_clip.wav", tone, fs=config.FS)

    res = muat_folder_primer(pop_dir, fs=config.FS, duration=config.DURATION)
    assert res["available"] is True
    assert res["files"] == ["ambient_clip.wav", "noise_ac_kipas.wav", "speech_id_test.wav"]
    assert "noise_ac_kipas" in res["noise"]
    assert "speech_id_test" in res["speech"]
    assert "ambient_clip" in res["other"]

    for arr in (
        res["noise"]["noise_ac_kipas"],
        res["speech"]["speech_id_test"],
        res["other"]["ambient_clip"],
    ):
        assert arr.shape == (config.N_SAMPLES,)
        assert abs(float(np.mean(arr))) < 1e-12
        assert np.isclose(float(np.max(np.abs(arr))), config.PEAK_NORM, atol=1e-9)


def test_adc_quantization_sqnr_law() -> None:
    """Verify SQNR across 16..4 bits against 6.0206*B + 1.7609 and crest-adjusted law.

    Uses an incommensurate ~1 kHz sine (997 Hz at 16 kHz) so quantization error
    samples all phases uniformly rather than repeating on 16 fixed phase points.
    """
    t = np.arange(config.N_SAMPLES, dtype=np.float64) / config.FS
    # Use a tiny dither-free full-scale-adjacent 997 Hz sine at PEAK_NORM=0.9 for uniform
    # non-clipping behavior across 16..4 bits, plus verify exact theoretical formula at A=1.0.
    x_full = np.sin(2.0 * np.pi * 997.0 * t)
    x_nonclip = 0.9 * np.sin(2.0 * np.pi * 997.0 * t)

    prev_sqnr = float("inf")
    for bits in config.ADC_BIT_DEPTHS:
        res_full = kuantisasi_sinyal(x_full, bits=bits, full_scale=1.0)
        res_nc = kuantisasi_sinyal(x_nonclip, bits=bits, full_scale=1.0)

        theo_formula = 6.0206 * bits + 1.7609
        assert abs(res_full["sqnr_theoretical_db"] - theo_formula) <= 1e-3

        # At 16 and 12 bits, mid-tread overload clipping at +(2^(B-1)-1)*delta is negligible
        if bits >= 12:
            assert abs(res_full["sqnr_measured_db"] - theo_formula) <= 0.25

        # Non-clipping ~1 kHz sine matches crest-adjusted theoretical SQNR closely;
        # at 4-bit (only 15 levels), deterministic sine harmonics add ~0.59 dB ripple.
        tol = 0.25 if bits >= 6 else 0.70
        assert abs(res_nc["sqnr_measured_db"] - res_nc["sqnr_crest_adjusted_db"]) <= tol

        assert res_nc["sqnr_measured_db"] < prev_sqnr
        prev_sqnr = res_nc["sqnr_measured_db"]


def test_adc_downsampling_aliasing_and_antialiasing() -> None:
    """Verify 3 kHz tone downsampled 16k -> 4k aliases to 1 kHz unless anti-aliased."""
    t = np.arange(config.N_SAMPLES, dtype=np.float64) / config.FS
    x = 0.9 * np.sin(2.0 * np.pi * 3000.0 * t)

    res_no_aa = simulasi_turunkan_laju(x, fs_in=16000, fs_out=4000, use_antialiasing=False)
    res_with_aa = simulasi_turunkan_laju(x, fs_in=16000, fs_out=4000, use_antialiasing=True)

    freqs = np.fft.rfftfreq(config.N_SAMPLES, d=1.0 / config.FS)
    spec_no_aa = np.abs(np.fft.rfft(res_no_aa["x_processed"])) ** 2
    spec_with_aa = np.abs(np.fft.rfft(res_with_aa["x_processed"])) ** 2

    dominant_freq_no_aa = float(freqs[int(np.argmax(spec_no_aa))])
    assert abs(dominant_freq_no_aa - 1000.0) <= 1.0

    band_1k = (freqs >= 950.0) & (freqs <= 1050.0)
    power_no_aa = float(np.sum(spec_no_aa[band_1k]))
    power_with_aa = float(np.sum(spec_with_aa[band_1k]))
    suppression_db = 10.0 * np.log10((power_no_aa + 1e-18) / (power_with_aa + 1e-18))
    assert suppression_db > 40.0


def test_acoustic_convolution_matches_manual() -> None:
    """Verify terapkan_lintasan_akustik matches explicit causal convolution sum within 1e-12."""
    rng = np.random.default_rng(config.SEED)
    x = rng.standard_normal(2048)
    h = rng.standard_normal(64)
    y_lfilter = terapkan_lintasan_akustik(x, h)
    y_manual = konvolusi_manual(x, h)
    assert np.allclose(y_lfilter, y_manual, atol=1e-12)


def test_phase_error_stability_curve_on_s4() -> None:
    """Verify Hilbert phase injection and 90-degree stability transition on S4 h_s and short_1 RIR."""
    s4_path = config.DATA_SCENARIOS_DIR / "S4_phase_error_base.npz"
    assert s4_path.exists(), f"Missing {s4_path}"
    with np.load(s4_path) as data:
        h_s = data["h_s"]

    for angle in config.PHASE_ERROR_ANGLES_DEG:
        h_rot = suntik_galat_fasa(h_s, angle)
        assert h_rot.shape == h_s.shape
        assert np.isclose(np.sum(h_rot**2), np.sum(h_s**2), atol=1e-10)

        margin = hitung_margin_stabilitas_fasa(h_s, h_rot, fs=config.FS)
        assert abs(margin["mean_phase_deg"] - angle) <= 1.5, (
            f"Angle {angle}: mean_phase_deg={margin['mean_phase_deg']:.3f}"
        )

        freqs, h_spec = scipy.signal.freqz(h_s, worN=2048, fs=config.FS)
        _, hr_spec = scipy.signal.freqz(h_rot, worN=2048, fs=config.FS)
        mask = (freqs >= 200.0) & (freqs <= 7200.0)
        re_cross = np.real(h_spec[mask] * np.conj(hr_spec[mask]))
        pos_frac = float(np.mean(re_cross > 0.0))
        mean_re = float(np.mean(re_cross))

        if angle <= 80:
            assert mean_re > 0.0 and pos_frac > 0.95, (
                f"Expected positive bulk Re{{S*S_hat*}} at {angle} deg, got mean={mean_re:.4f}, pos_frac={pos_frac:.3f}"
            )
        elif angle == 90:
            assert abs(margin["mean_phase_deg"] - 90.0) < 1.5
            assert abs(mean_re) < 0.05
        elif angle >= 105:
            assert mean_re < 0.0 and pos_frac < 0.05, (
                f"Expected negative bulk Re{{S*S_hat*}} at {angle} deg, got mean={mean_re:.4f}, pos_frac={pos_frac:.3f}"
            )

    # Strict bin-wise sign-flip check on curated short_1 RIR (no deep spectral nulls)
    from src.acoustic_paths import siapkan_rir

    short_rirs = sorted(config.DATA_RIR_DIR.glob("rir_short_1*.wav"))
    assert short_rirs, "Missing rir_short_1*.wav in data/secondary_curated/rir/"
    h_short1 = siapkan_rir(
        short_rirs[0],
        n_taps=config.SECONDARY_PATH_TAPS,
        pre_delay_samples=config.SECONDARY_PRE_DELAY_SAMPLES,
        fs=config.FS,
    )
    for angle in config.PHASE_ERROR_ANGLES_DEG:
        h_rot1 = suntik_galat_fasa(h_short1, angle)
        m1 = hitung_margin_stabilitas_fasa(h_short1, h_rot1, fs=config.FS)
        assert abs(m1["mean_phase_deg"] - angle) <= 1.5
        if angle <= 80:
            assert m1["min_re_cross"] > 0.0 and m1["is_stable"] is True
        elif angle == 90:
            assert abs(m1["mean_phase_deg"] - 90.0) < 1.5
        elif angle >= 105:
            assert m1["max_re_cross"] < 0.0 and m1["is_stable"] is False


def test_inject_delay_phase_slope() -> None:
    """Verify suntik_tunda introduces linear phase slope -360 * f * delay / fs."""
    h = np.zeros(config.SECONDARY_PATH_TAPS, dtype=np.float64)
    h[config.SECONDARY_PRE_DELAY_SAMPLES] = 1.0

    for delay_samples in (1, 2, 4):
        h_del = suntik_tunda(h, delay_samples=delay_samples, preserve_length=True)
        assert h_del.shape == h.shape
        assert np.isclose(np.sum(h_del**2), 1.0, atol=1e-10)

        freqs, h_spec = scipy.signal.freqz(h, worN=2048, fs=config.FS)
        _, hd_spec = scipy.signal.freqz(h_del, worN=2048, fs=config.FS)
        mask = (freqs >= 200.0) & (freqs <= 7200.0)
        unwrapped_deg = np.rad2deg(np.unwrap(np.angle(hd_spec * np.conj(h_spec))))
        slope_deg_per_hz, _ = np.polyfit(freqs[mask], unwrapped_deg[mask], 1)

        expected_slope = -360.0 * delay_samples / config.FS
        assert np.isclose(slope_deg_per_hz, expected_slope, atol=1e-6)


def test_s3_speech_snr_exact_zero_db() -> None:
    """Verify S3_impulsive_horn_speech.npz has exact 0.0 ± 0.05 dB speech-to-noise SNR."""
    s3_path = config.DATA_SCENARIOS_DIR / "S3_impulsive_horn_speech.npz"
    assert s3_path.exists(), f"Missing {s3_path}"
    with np.load(s3_path) as data:
        s = data["s"]
        d = data["d"]

    d_noise = d - s
    speech_energy = float(np.sum(s**2))
    noise_energy = float(np.sum(d_noise**2))
    assert speech_energy > 0.0 and noise_energy > 0.0
    snr_db = 10.0 * np.log10(speech_energy / noise_energy)
    assert abs(snr_db - 0.0) <= 0.05, f"S3 SNR={snr_db:.4f} dB outside 0.0 ± 0.05 dB"
