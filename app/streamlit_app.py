"""ANC Interactive Sandbox: aplikasi Streamlit untuk proyek PSD Kelompok 10.

Jalankan dengan::

    streamlit run app/streamlit_app.py

Terdiri dari empat tab utama:
1. Live ANC Studio: pilih preset/unggah WAV, atur algoritma & parameter, putar audio dan inspeksi metrik.
2. Multi-Method Benchmark: bandingkan 2 hingga 4 algoritma pada satu skenario.
3. Failure Mode & ADC Stress Lab: sweep galat fasa, delay lintasan sekunder, bit-depth ADC, dan aliasing.
4. Filter & Z-Plane Inspector: desain FIR/IIR, diagram pole-zero bidang Z, dan filter bank 3 pita.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from app.charts import (  # noqa: E402
    plot_bandwise_attenuation_plotly,
    plot_filter_bank_3band_plotly,
    plot_filter_response_plotly,
    plot_learning_curve_plotly,
    plot_phase_sweep_plotly,
    plot_pole_zero_plotly,
    plot_psd_plotly,
    plot_spectrogram_plotly,
    plot_waveform_plotly,
)
from app.synced_player import render_synced_audio_player  # noqa: E402
from app.theme import (  # noqa: E402
    inject_spotify_theme,
    render_app_header,
    render_audio_deck_header,
    render_empty_state,
    render_section_header,
    render_sidebar_shell,
    render_subband_summary,
)
from experiments.run_benchmark import REGISTRI_METODE, cari_file_skenario, muat_skenario  # noqa: E402
from src.acoustic_paths import (  # noqa: E402
    suntik_galat_fasa,
    suntik_tunda,
    terapkan_lintasan_akustik,
)
from src.adc_simulator import kuantisasi_sinyal, simulasi_turunkan_laju  # noqa: E402
from src.audio_loader import muat_dan_standarkan_audio  # noqa: E402
from src.metrics import (  # noqa: E402
    evaluasi_hasil_anc,
    hitung_redaman,
)
from src.static_filters import (  # noqa: E402
    analisis_filter,
    rancang_filter_fir,
    rancang_filter_iir,
)

st.set_page_config(
    page_title="ANC Interactive Sandbox | Kelompok 10",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAMA_METODE = list(REGISTRI_METODE)
PLOTLY_CONFIG: dict[str, Any] = {"displaylogo": False, "responsive": True}


# --------------------------------------------------------------------------- #
# Fungsi bantuan data, audio, dan utilitas visual
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def muat_skenario_cached(path: str) -> dict[str, Any]:
    """Muat dan cache satu paket skenario Kontrak 2."""
    return muat_skenario(path)


def peta_skenario_tersedia() -> dict[str, str]:
    """Peta label -> path untuk semua skenario lokal (termasuk primer/extended)."""
    label_ke_path: dict[str, str] = {}
    for path in cari_file_skenario(sertakan_primer=True, sertakan_extended=True):
        try:
            skenario = muat_skenario_cached(str(path))
        except Exception:
            continue
        label = f"{skenario['name']} ({path.parent.name})"
        label_ke_path[label] = str(path)
    return label_ke_path


def jadi_byte_wav(sinyal: np.ndarray, fs: int) -> bytes:
    """Ubah sinyal menjadi byte WAV PCM-16 untuk ``st.audio``."""
    arr = np.asarray(sinyal, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Audio mengandung sampel tidak valid; tidak dapat diputar atau diunduh.")
    buffer = io.BytesIO()
    sf.write(buffer, np.clip(arr, -1.0, 1.0), int(fs), format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def tampilkan_plotly(fig: Any, *, key: str | None = None) -> None:
    """Render grafik Plotly interaktif dengan tema Spotify gelap dan ukuran responsif."""
    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        config=PLOTLY_CONFIG,
        key=key,
    )


def jalankan_metode(
    metode: str,
    skenario: dict[str, Any],
    parameter_timpa: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Jalankan satu metode terdaftar dengan parameter tambahan opsional."""
    fn, parameter_bawaan = REGISTRI_METODE[metode]
    parameter = {**parameter_bawaan, **(parameter_timpa or {})}
    hasil = fn(
        skenario["x"], skenario["d"], skenario["h_s"], skenario["h_s_hat"], **parameter
    )
    hasil["name"] = metode
    return hasil


def skenario_dari_unggahan(
    berkas_unggahan: Any, skenario_rujukan: dict[str, Any]
) -> dict[str, Any] | None:
    """Bangun skenario Kontrak 2 dari WAV unggahan memakai RIR skenario rujukan."""
    if berkas_unggahan is None:
        return None

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / "upload.wav"
        tmp_path.write_bytes(berkas_unggahan.getvalue())
        x = muat_dan_standarkan_audio(tmp_path, fs=config.FS, duration=config.DURATION)

    h_p = np.asarray(skenario_rujukan["h_p"], dtype=np.float64)
    h_s = np.asarray(skenario_rujukan["h_s"], dtype=np.float64)
    s = np.zeros(config.N_SAMPLES, dtype=np.float64)
    d = terapkan_lintasan_akustik(x, h_p) + s

    meta = {
        "scenario": f"Uploaded-{Path(berkas_unggahan.name).stem}",
        "source_type": "upload",
        "sources": {"upload": berkas_unggahan.name, "reference_rir": skenario_rujukan["name"]},
    }
    return {
        "x": x,
        "s": s,
        "d": d,
        "h_p": h_p,
        "h_s": h_s,
        "h_s_hat": h_s.copy(),
        "fs": int(config.FS),
        "meta": json.dumps(meta),
        "meta_dict": meta,
        "name": meta["scenario"],
    }


def muat_wav_campuran(unggahan: Any, *, ucapan: bool) -> np.ndarray:
    """Standarkan komponen terpisah; ucapan tidak diulang saat terlalu pendek."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / "mix_component.wav"
        tmp_path.write_bytes(unggahan.getvalue())
        return muat_dan_standarkan_audio(
            tmp_path,
            fs=config.FS,
            duration=config.DURATION,
            pad_mode="zero" if ucapan else "loop",
            trim_mode="start",
        )


def buat_skenario_ucapan_bising(
    ucapan: np.ndarray,
    bising: np.ndarray,
    rujukan: dict[str, Any],
    snr_db: float,
    *,
    nama_ucapan: str = "ucapan",
    nama_bising: str = "bising",
) -> dict[str, Any]:
    """Campur target ucapan dan noise terpisah dengan gain bersama tanpa clipping."""
    s = np.asarray(ucapan, dtype=np.float64)
    x = np.asarray(bising, dtype=np.float64)
    for nama, arr in (("Ucapan", s), ("Bising", x)):
        if arr.shape != (config.N_SAMPLES,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"{nama} harus berupa audio valid sepanjang {config.DURATION:g} detik.")
        if np.sum(arr**2) <= 1e-18:
            raise ValueError(f"{nama} tidak boleh kosong atau hening seluruhnya.")
    if not np.isfinite(snr_db) or not -10 <= snr_db <= 20:
        raise ValueError("SNR harus antara -10 dan 20 dB.")
    hp = np.asarray(rujukan["h_p"], dtype=np.float64)
    hs = np.asarray(rujukan["h_s"], dtype=np.float64)
    noise = terapkan_lintasan_akustik(x, hp)
    noise_power = float(np.sum(noise**2))
    if not np.isfinite(noise_power) or noise_power <= 1e-18:
        raise ValueError("Bising setelah lintasan akustik tidak memiliki energi yang valid.")
    s = s * np.sqrt(noise_power * 10 ** (snr_db / 10) / np.sum(s**2))
    peak = max(np.max(np.abs(x)), np.max(np.abs(s)), np.max(np.abs(noise + s)))
    gain = min(1.0, config.PEAK_NORM / peak)
    x, s = x * gain, s * gain
    d = terapkan_lintasan_akustik(x, hp) + s
    meta = {
        "scenario": f"Ucapan+Bising-{Path(nama_ucapan).stem}",
        "source_type": "speech_noise_mix",
        "snr_in_db": float(snr_db),
        "sources": {
            "speech": nama_ucapan,
            "noise": nama_bising,
            "reference_rir": rujukan["name"],
        },
    }
    return {
        "x": x,
        "s": s,
        "d": d,
        "h_p": hp,
        "h_s": hs,
        "h_s_hat": hs.copy(),
        "fs": int(config.FS),
        "name": meta["scenario"],
        "meta": json.dumps(meta),
        "meta_dict": meta,
    }


def _format_kpi_angka(nilai: Any, fmt: str, satuan: str = "") -> str:
    """Format nilai numerik KPI secara aman tanpa em dash."""
    try:
        angka = float(nilai)
    except (TypeError, ValueError):
        return "-"
    if not np.isfinite(angka):
        return "-"
    return f"{format(angka, fmt)}{satuan}"


def _pilih_metode_terbaik(daftar_baris: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Ambil baris metode non-divergen dengan redaman bising tertinggi."""
    kandidat = [
        baris
        for baris in daftar_baris
        if not baris.get("diverged")
        and np.isfinite(float(baris.get("noise_attenuation_db", float("nan"))))
    ]
    if not kandidat:
        return None
    return max(kandidat, key=lambda b: float(b["noise_attenuation_db"]))


def kontrol_parameter(metode: str) -> dict[str, Any]:
    """Tampilkan widget parameter untuk satu metode dan kembalikan nilai timpaannya."""
    timpa: dict[str, Any] = {}

    if metode in {"LMS", "NLMS", "FxLMS"}:
        timpa["M"] = st.slider("Panjang filter M (tap)", 16, 128, 64, step=16)
        if metode == "LMS":
            timpa["mu"] = st.number_input("Step size μ (LMS)", 1e-5, 1.0, 0.01, format="%.5f")
        elif metode == "NLMS":
            timpa["mu"] = st.number_input("Step size μ (NLMS)", 1e-3, 2.0, 0.5, format="%.4f")
        else:
            timpa["mu"] = st.number_input("Step size μ (FxLMS)", 1e-6, 1e-1, 5e-4, format="%.6f")

    elif metode == "RLS":
        timpa["M"] = st.slider("Panjang filter M (RLS, 16-64)", 16, 64, 32, step=8)
        timpa["forgetting_factor"] = st.number_input(
            "Faktor pelupaan λ", 0.95, 1.0, 0.999, format="%.4f"
        )

    elif metode == "Subband-FxLMS":
        col_tap1, col_tap2, col_tap3 = st.columns(3)
        m1 = col_tap1.slider("Tap pita low", 32, 160, 128, step=16)
        m2 = col_tap2.slider("Tap pita mid", 16, 96, 64, step=8)
        m3 = col_tap3.slider("Tap pita high", 8, 64, 32, step=8)
        col_mu1, col_mu2, col_mu3 = st.columns(3)
        mu1 = col_mu1.number_input("μ pita low", 1e-4, 0.05, 0.005, format="%.4f")
        mu2 = col_mu2.number_input("μ pita mid", 1e-4, 0.05, 0.01, format="%.4f")
        mu3 = col_mu3.number_input("μ pita high", 1e-4, 0.05, 0.005, format="%.4f")
        timpa.update({"M_bands": (m1, m2, m3), "mu_bands": (mu1, mu2, mu3)})

    elif metode == "Robust-VSS-Leaky-FxLMS":
        timpa["M"] = st.slider("Panjang filter M", 16, 128, 64, step=16)
        col_vss1, col_vss2 = st.columns(2)
        timpa["mu_max"] = col_vss1.number_input("μ maksimum", 1e-3, 0.2, 0.02, format="%.4f")
        timpa["mu_min"] = col_vss2.number_input("μ minimum", 1e-8, 1e-2, 1e-5, format="%.7f")
        col_vss3, col_vss4, col_vss5 = st.columns(3)
        timpa["gamma"] = col_vss3.number_input("Leakage γ", 0.9, 1.0, 0.9995, format="%.5f")
        timpa["tau_c"] = col_vss4.number_input("Soft-clip τc", 0.05, 2.0, 0.4, format="%.3f")
        timpa["alpha"] = col_vss5.number_input("VSS α", 0.0, 10.0, 2.0, format="%.2f")

    elif metode.startswith("Static-FIR"):
        timpa["numtaps"] = st.slider("Jumlah tap", 33, 257, 129, step=32, key="live_fir_taps")
        timpa["window"] = st.selectbox(
            "Window", ["hamming", "hann", "blackman", "rectangular"], key="live_fir_window"
        )
        pita = st.select_slider(
            "Pita (Hz)", options=[100, 250, 500, 1000, 2000, 4000], value=(100, 500)
        )
        timpa["cutoff"] = [float(pita[0]), float(pita[1])]

    elif metode.startswith("Static-IIR"):
        timpa["order"] = st.slider("Orde filter", 2, 8, 4)
        pita = st.select_slider(
            "Pita (Hz)", options=[100, 250, 500, 1000, 2000, 4000], value=(100, 500)
        )
        timpa["cutoff"] = [float(pita[0]), float(pita[1])]

    return timpa


def tampilkan_kpi(baris: dict[str, Any]) -> None:
    """Kartu metrik utama dan ringkasan subband untuk satu baris hasil."""
    kolom = st.columns(4)
    redaman = baris.get("noise_attenuation_db", float("nan"))
    delta_snr = baris.get("delta_snr_db", float("nan"))
    t90 = baris.get("t90_ms", float("nan"))
    runtime = baris.get("runtime_sec", float("nan"))

    kolom[0].metric("Redaman bising", _format_kpi_angka(redaman, ".2f", " dB"))
    kolom[1].metric("ΔSNR", _format_kpi_angka(delta_snr, ".2f", " dB"))

    if np.isfinite(t90):
        label_t90 = f"{t90:.0f} ms"
    elif str(baris.get("method", "")).startswith("Static-"):
        label_t90 = "Tidak berlaku"
    elif baris.get("diverged"):
        label_t90 = "Tidak valid"
    elif np.isinf(t90):
        label_t90 = "Belum tercapai"
    else:
        label_t90 = "Tidak tersedia"

    kolom[2].metric("T90", label_t90)
    kolom[3].metric("Runtime", _format_kpi_angka(runtime, ".2f", " dtk"))

    render_subband_summary(baris)

    st.caption(
        "Redaman positif berarti bising berkurang; nilai negatif berarti bising bertambah. "
        "ΔSNR, STOI, dan LSD hanya dihitung bila skenario memiliki referensi ucapan bersih. "
        "T90 menunjukkan waktu mencapai 90% penurunan MSE dari level awal menuju level tunak."
    )

    if baris.get("diverged"):
        st.error(
            "Algoritma divergen (guard aktif): residual mengandung sampel tidak valid (NaN). "
            "Metrik hanya dihitung pada bagian sinyal yang valid. Turunkan step size μ atau "
            "gunakan algoritma dengan proteksi leakage/VSS."
        )


def tampilkan_pemutar_audio(
    skenario: dict[str, Any],
    hasil: dict[str, Any],
    *,
    key: str,
    csv_data: str | None = None,
    csv_file_name: str | None = None,
    csv_label: str | None = None,
    csv_key: str | None = None,
) -> None:
    """Pemutar audio tersinkronisasi (Before/Anti-Noise/After) beserta aksi unduhan."""
    fs = int(skenario["fs"])
    divergen = bool(hasil.get("diverged")) or any(
        not np.all(np.isfinite(hasil[k])) for k in ("e", "y_sec")
    )
    has_csv = bool(csv_data is not None and csv_label and csv_file_name and csv_key)

    render_section_header(
        "Audio Deck",
        "Beralih secara instan antara Before, Anti-Noise, dan After ANC dengan playhead tersinkronisasi.",
        status_label="Divergen" if divergen else "Siap Diputar",
        status_kind="error" if divergen else "active",
    )

    if divergen:
        col_before, _ = st.columns([1.4, 1.6])
        with col_before:
            render_audio_deck_header("Before", "d[n]")
            st.audio(jadi_byte_wav(skenario["d"], fs), format="audio/wav")

        st.warning(
            "Audio hasil dan unduhan dinonaktifkan karena proses gagal atau divergen. "
            "Sampel yang belum diproses tidak dianggap sebagai keheningan."
        )
        if has_csv:
            col_csv, _ = st.columns([1.85, 3.15])
            with col_csv:
                st.download_button(
                    str(csv_label),
                    str(csv_data),
                    file_name=str(csv_file_name),
                    mime="text/csv",
                    key=str(csv_key),
                    width="stretch",
                )
        return

    if any(np.max(np.abs(a)) > 1.0 for a in (skenario["d"], hasil["y_sec"], hasil["e"])):
        st.warning(
            "Sebagian audio melebihi rentang WAV [-1, 1] dan akan terpotong (clipping). "
            "Metrik tetap dihitung dari sinyal asli sebelum pemotongan."
        )

    render_synced_audio_player(
        skenario["d"],
        hasil["y_sec"],
        hasil["e"],
        fs=fs,
        mse_inst=hasil.get("mse_inst"),
        method_name=str(hasil.get("name", "ANC")),
        key=key,
    )

    wav = jadi_byte_wav(hasil["e"], fs)
    if has_csv:
        col_dl1, col_dl2, _ = st.columns([1.35, 1.85, 1.8])
        with col_dl1:
            st.download_button(
                "Unduh After WAV",
                wav,
                file_name="anc_after.wav",
                mime="audio/wav",
                key=f"{key}_wav",
                width="stretch",
            )
        with col_dl2:
            st.download_button(
                str(csv_label),
                str(csv_data),
                file_name=str(csv_file_name),
                mime="text/csv",
                key=str(csv_key),
                width="stretch",
            )
    else:
        col_dl1, _ = st.columns([1.4, 3.6])
        with col_dl1:
            st.download_button(
                "Unduh After WAV",
                wav,
                file_name="anc_after.wav",
                mime="audio/wav",
                key=f"{key}_wav",
                width="stretch",
            )

    with st.expander("Pemutar Track Terpisah (Browser Native)", expanded=False):
        kiri, tengah, kanan = st.columns(3)
        with kiri:
            render_audio_deck_header("Before", "d[n]")
            st.audio(jadi_byte_wav(skenario["d"], fs), format="audio/wav")
        with tengah:
            render_audio_deck_header("Anti-Noise", "y_sec[n]")
            st.audio(jadi_byte_wav(hasil["y_sec"], fs), format="audio/wav")
        with kanan:
            render_audio_deck_header("After ANC", "e[n]", accent=True)
            st.audio(wav, format="audio/wav")


def tampilkan_grafik_utama(
    skenario: dict[str, Any],
    results: list[dict[str, Any]],
    *,
    key_prefix: str = "chart",
) -> None:
    """Empat grafik Plotly interaktif untuk satu hasil simulasi ANC."""
    fs = int(skenario["fs"])
    pertama = results[0]

    col_wave, col_mse = st.columns(2)
    with col_wave:
        tampilkan_plotly(
            plot_waveform_plotly(
                skenario["d"],
                pertama["e"],
                fs=fs,
                title=f"Gelombang Sinyal Before vs After ({pertama['name']})",
            ),
            key=f"{key_prefix}_wave",
        )
    with col_mse:
        tampilkan_plotly(
            plot_learning_curve_plotly(results, fs=fs),
            key=f"{key_prefix}_mse",
        )

    tampilkan_plotly(
        plot_psd_plotly(skenario["d"], results, fs=fs),
        key=f"{key_prefix}_psd",
    )
    tampilkan_plotly(
        plot_spectrogram_plotly(skenario["d"], pertama["e"], fs=fs),
        key=f"{key_prefix}_spec",
    )


# --------------------------------------------------------------------------- #
# Tab 1: Live ANC Studio
# --------------------------------------------------------------------------- #
def tab_studio_langsung(skenario_tersedia: dict[str, str]) -> None:
    if not skenario_tersedia:
        render_empty_state(
            "Paket skenario lokal belum ditemukan",
            "Jalankan python experiments/build_scenarios.py dari root proyek, lalu muat ulang halaman.",
            icon="waveform",
        )
        st.warning("Tidak ada skenario .npz. Jalankan experiments/build_scenarios.py lebih dulu.")
        return

    col_sumber, col_algo = st.columns([1.15, 1.0], gap="large")

    with col_sumber:
        render_section_header(
            "Sumber Sinyal & Skenario",
            "Pilih skenario bawaan, campur ucapan bersih dengan bising, atau unggah berkas WAV sendiri.",
        )
        sumber = st.radio(
            "Sumber sinyal",
            ["Preset skenario", "Ucapan + bising", "Upload WAV"],
            horizontal=True,
        )
        label = st.selectbox("Skenario preset", list(skenario_tersedia), key="live_scenario")
        skenario = muat_skenario_cached(skenario_tersedia[label])

        identitas_unggahan: Any = None
        if sumber == "Upload WAV":
            st.info(
                "Seluruh WAV dianggap sebagai referensi bising, bukan rekaman yang dipisahkan "
                "menjadi ucapan dan noise. Lintasan akustik mengikuti preset. Audio dijadikan "
                "mono 16 kHz, dinormalisasi, dan dipotong atau diulang menjadi 10 detik."
            )
            unggahan = st.file_uploader(
                "Unggah file WAV (mono/stereo, akan di-resample ke 16 kHz)",
                type=["wav"],
            )
            if unggahan is None:
                st.info("Unggah WAV sebelum menjalankan simulasi.")
                render_empty_state(
                    "Menunggu berkas WAV bising",
                    "Pilih file WAV pada area unggah di atas agar simulasi ANC dapat dijalankan.",
                    icon="audio",
                )
                return
            identitas_unggahan = (unggahan.name, hashlib.sha256(unggahan.getvalue()).hexdigest())
            try:
                skenario = skenario_dari_unggahan(unggahan, skenario) or skenario
            except (ValueError, RuntimeError, OSError) as exc:
                st.error(f"WAV tidak dapat dibaca: {exc}. Pastikan file berformat WAV PCM valid.")
                return

        if sumber == "Ucapan + bising":
            st.info(
                "Unggah ucapan bersih yang ingin dipertahankan. Aplikasi menambahkan bising "
                "terpisah untuk membuat Before, lalu ANC mencoba mengurangi bising tersebut. "
                "Ini simulasi dengan referensi bising yang diketahui, bukan pemisahan otomatis "
                "rekaman yang sudah bercampur."
            )
            st.caption(
                "Audio dijadikan mono 16 kHz dan diambil 10 detik pertama. Ucapan pendek "
                "dilengkapi hening; bising pendek diulang. Preset menentukan lintasan akustik."
            )
            ucapan_file = st.file_uploader("Ucapan bersih (WAV)", type=["wav"], key="mix_speech")
            sumber_bising = st.radio(
                "Sumber bising tambahan",
                ["Bising dari preset", "Upload bising WAV"],
                horizontal=True,
                key="mix_noise_source",
            )
            bising_file = None
            if sumber_bising == "Upload bising WAV":
                bising_file = st.file_uploader("Bising saja (WAV)", type=["wav"], key="mix_noise")
            else:
                st.caption(
                    "Hanya komponen bising preset yang digunakan; ucapan bawaan preset tidak ikut."
                )
            snr_db = st.slider("SNR campuran awal (dB)", -10, 20, 0, step=1, key="mix_snr")
            st.caption(
                "0 dB: energi ucapan dan bising seimbang. Nilai negatif: bising lebih kuat. "
                "Nilai positif: ucapan lebih kuat. Dihitung sepanjang klip 10 detik."
            )
            if ucapan_file is None or (
                sumber_bising == "Upload bising WAV" and bising_file is None
            ):
                st.info("Unggah ucapan dan lengkapi sumber bising sebelum menjalankan ANC.")
                render_empty_state(
                    "Komponen campuran belum lengkap",
                    "Unggah berkas ucapan bersih (dan berkas bising jika memilih Upload bising WAV) sebelum menjalankan ANC.",
                    icon="audio",
                )
                return
            try:
                ucapan = muat_wav_campuran(ucapan_file, ucapan=True)
                bising = (
                    muat_wav_campuran(bising_file, ucapan=False)
                    if bising_file is not None
                    else skenario["x"]
                )
                skenario = buat_skenario_ucapan_bising(
                    ucapan,
                    bising,
                    skenario,
                    snr_db,
                    nama_ucapan=ucapan_file.name,
                    nama_bising=bising_file.name if bising_file is not None else label,
                )
            except (ValueError, RuntimeError, OSError) as exc:
                st.error(
                    f"Campuran tidak dapat dibuat: {exc}. Periksa isi audio agar tidak hening."
                )
                return
            identitas_unggahan = (
                ucapan_file.name,
                hashlib.sha256(ucapan_file.getvalue()).hexdigest(),
                sumber_bising,
                snr_db,
                (bising_file.name, hashlib.sha256(bising_file.getvalue()).hexdigest())
                if bising_file is not None
                else None,
            )
            render_audio_deck_header("Target Ucapan", "s[n]")
            st.audio(jadi_byte_wav(skenario["s"], skenario["fs"]), format="audio/wav")
            st.caption(
                "Target ucapan yang ingin dipertahankan (volume mengikuti campuran). "
                "Setelah dijalankan, bandingkan Before dan After pada volume pemutar yang sama."
            )

    with col_algo:
        render_section_header(
            "Algoritma & Parameter",
            "Pilih arsitektur filter adaptif atau statis, lalu sesuaikan parameter tuning.",
        )
        metode = st.selectbox(
            "Algoritma",
            NAMA_METODE,
            index=NAMA_METODE.index("FxLMS"),
            key="live_method",
        )
        with st.expander("Parameter algoritma", expanded=True):
            parameter = kontrol_parameter(metode)

        if "cutoff" in parameter and parameter["cutoff"][0] >= parameter["cutoff"][1]:
            st.error(
                "Cutoff bawah harus lebih kecil dari cutoff atas. Sesuaikan rentang pita di atas."
            )
            return
        if parameter.get("mu_min", 0) > parameter.get("mu_max", float("inf")):
            st.error(
                "μ minimum tidak boleh melebihi μ maksimum. Turunkan μ minimum atau naikkan μ maksimum."
            )
            return

        dijalankan = st.button(
            "Jalankan ANC",
            type="primary",
            key="live_run",
            width="stretch",
        )

    kunci = (
        label,
        sumber,
        identitas_unggahan,
        metode,
        json.dumps(parameter, sort_keys=True, default=str),
    )

    if dijalankan:
        with st.spinner(f"Menjalankan simulasi {metode} pada {skenario['name']}..."):
            hasil = jalankan_metode(metode, skenario, parameter)
            baris = evaluasi_hasil_anc(hasil, skenario)
        st.session_state["live_payload"] = (kunci, skenario, hasil, baris)

    st.divider()
    payload = st.session_state.get("live_payload")
    if payload is None:
        render_empty_state(
            "Belum ada hasil simulasi",
            "Pilih skenario dan algoritma pada panel kontrol di atas, lalu tekan Jalankan ANC untuk memproses audio dan menampilkan grafik.",
            icon="waveform",
        )
        return

    kunci_tersimpan, skenario_tersimpan, hasil, baris = payload
    if kunci_tersimpan != kunci:
        st.info("Parameter berubah. Tekan Jalankan ANC lagi untuk memperbarui hasil.")
        return

    render_section_header(
        "Ringkasan Performa ANC",
        f"Skenario {skenario_tersimpan['name']} diproses menggunakan {hasil['name']}.",
        status_label="Divergen" if baris.get("diverged") else "Selesai",
        status_kind="error" if baris.get("diverged") else "active",
    )
    tampilkan_kpi(baris)
    tampilkan_pemutar_audio(
        skenario_tersimpan,
        hasil,
        key="live",
        csv_data=pd.DataFrame([baris]).to_csv(index=False),
        csv_file_name="anc_metrics.csv",
        csv_label="Unduh metrik CSV",
        csv_key="live_csv",
    )

    render_section_header(
        "Diagnostik Waktu & Spektrum",
        "Inspeksi gelombang residual, laju konvergensi MSE, kepadatan spektral Welch PSD, dan spektrogram STFT.",
    )
    tampilkan_grafik_utama(skenario_tersimpan, [hasil], key_prefix="live")


# --------------------------------------------------------------------------- #
# Tab 2: Multi-Method Benchmark
# --------------------------------------------------------------------------- #
def tab_banding_metode(skenario_tersedia: dict[str, str]) -> None:
    if not skenario_tersedia:
        render_empty_state(
            "Paket skenario lokal belum ditemukan",
            "Jalankan python experiments/build_scenarios.py lebih dulu untuk membangun dataset skenario.",
            icon="compare",
        )
        st.warning("Tidak ada skenario .npz.")
        return

    render_section_header(
        "Multi-Method Benchmark",
        "Uji 2 hingga 4 algoritma secara langsung pada skenario yang sama dengan lintasan akustik identik.",
    )

    col_scen, col_methods, col_action = st.columns([1.2, 1.8, 0.8], vertical_alignment="bottom")
    with col_scen:
        label = st.selectbox("Skenario", list(skenario_tersedia), key="multi_scenario")
    skenario = muat_skenario_cached(skenario_tersedia[label])

    bawaan = [
        m for m in ("FxLMS", "Subband-FxLMS", "Robust-VSS-Leaky-FxLMS") if m in NAMA_METODE
    ]
    with col_methods:
        terpilih = st.multiselect(
            "Algoritma (2 hingga 4)",
            NAMA_METODE,
            default=bawaan,
            max_selections=4,
        )
    with col_action:
        dijalankan = st.button(
            "Bandingkan",
            type="primary",
            key="multi_run",
            width="stretch",
        )

    kunci = (label, tuple(terpilih))
    if dijalankan:
        if len(terpilih) < 2:
            st.warning("Pilih minimal dua algoritma sebelum menekan Bandingkan.")
            return

        daftar_hasil: list[dict[str, Any]] = []
        daftar_baris: list[dict[str, Any]] = []
        progres = st.progress(0.0, text="Menjalankan benchmark multi-metode...")

        for idx, metode in enumerate(terpilih, start=1):
            hasil = jalankan_metode(metode, skenario)
            daftar_hasil.append(hasil)
            daftar_baris.append(evaluasi_hasil_anc(hasil, skenario))
            progres.progress(idx / len(terpilih), text=f"Selesai ({idx}/{len(terpilih)}): {metode}")
        progres.empty()

        st.session_state["multi_payload"] = (kunci, skenario, daftar_hasil, daftar_baris)

    st.divider()
    payload = st.session_state.get("multi_payload")
    if payload is None:
        render_empty_state(
            "Belum ada hasil benchmark",
            "Pilih skenario dan 2 hingga 4 algoritma di atas, lalu tekan Bandingkan untuk melihat peringkat redaman dan kurva konvergensi.",
            icon="compare",
        )
        return

    kunci_tersimpan, skenario_tersimpan, daftar_hasil, daftar_baris = payload
    if kunci_tersimpan != kunci:
        st.info("Pilihan berubah. Tekan Bandingkan lagi untuk memperbarui hasil.")
        return

    terbaik = _pilih_metode_terbaik(daftar_baris)
    if terbaik is not None:
        render_section_header(
            "Hasil Benchmark",
            (
                f"Redaman tertinggi pada {skenario_tersimpan['name']}: "
                f"{terbaik['method']} sebesar {float(terbaik['noise_attenuation_db']):.2f} dB "
                f"(runtime {float(terbaik['runtime_sec']):.2f} dtk)."
            ),
            status_label=f"Terbaik: {terbaik['method']}",
            status_kind="active",
        )
    else:
        render_section_header(
            "Hasil Benchmark",
            f"Seluruh metode yang dijalankan pada {skenario_tersimpan['name']} mengalami divergensi atau tidak menghasilkan redaman valid.",
            status_label="Semua Divergen",
            status_kind="error",
        )

    tabel = pd.DataFrame(daftar_baris)[
        [
            "method",
            "noise_attenuation_db",
            "delta_snr_db",
            "t90_ms",
            "stoi",
            "lsd_db",
            "runtime_sec",
            "diverged",
        ]
    ]
    st.dataframe(tabel.style.format(precision=3), width="stretch")

    tampilkan_plotly(
        plot_bandwise_attenuation_plotly(daftar_baris),
        key="multi_bandwise",
    )

    fs = int(skenario_tersimpan["fs"])
    col_lc, col_psd = st.columns(2)
    with col_lc:
        tampilkan_plotly(
            plot_learning_curve_plotly(daftar_hasil, fs=fs),
            key="multi_learning",
        )
    with col_psd:
        tampilkan_plotly(
            plot_psd_plotly(skenario_tersimpan["d"], daftar_hasil, fs=fs),
            key="multi_psd",
        )

    metode_audio = st.selectbox(
        "Metode untuk audio After",
        [h["name"] for h in daftar_hasil],
        key="multi_audio_method",
    )
    hasil_audio = next(h for h in daftar_hasil if h["name"] == metode_audio)
    tampilkan_pemutar_audio(
        skenario_tersimpan,
        hasil_audio,
        key="multi",
        csv_data=pd.DataFrame(daftar_baris).to_csv(index=False),
        csv_file_name="anc_comparison.csv",
        csv_label="Unduh perbandingan CSV",
        csv_key="multi_csv",
    )


# --------------------------------------------------------------------------- #
# Tab 3: Failure Mode & ADC Stress Lab
# --------------------------------------------------------------------------- #
def tab_lab_kegagalan(skenario_tersedia: dict[str, str]) -> None:
    if not skenario_tersedia:
        render_empty_state(
            "Paket skenario lokal belum ditemukan",
            "Jalankan python experiments/build_scenarios.py lebih dulu untuk membuka lab uji kegagalan.",
            icon="shield",
        )
        st.warning("Tidak ada skenario .npz.")
        return

    render_section_header(
        "Failure Mode & ADC Stress Lab",
        "Evaluasi batas stabilitas fasa lintasan sekunder (batas teoritis 90 derajat), delay estimasi, kuantisasi bit ADC, dan aliasing 4 kHz.",
    )

    labels = list(skenario_tersedia)
    idx_bawaan = next((i for i, nama in enumerate(labels) if "S4" in nama or "S5" in nama), 0)

    col_fs, col_fm = st.columns(2)
    with col_fs:
        label = st.selectbox("Skenario dasar", labels, index=idx_bawaan, key="fail_scenario")
    skenario = muat_skenario_cached(skenario_tersedia[label])
    with col_fm:
        metode = st.selectbox(
            "Algoritma",
            NAMA_METODE,
            index=NAMA_METODE.index("FxLMS"),
            key="fail_method",
        )

    # Bagian A: Sweep galat fasa
    kunci_sweep = (label, metode)
    render_section_header(
        "Sweep Galat Fasa Lintasan Sekunder (Δφ)",
        "Sapuan sudut fasa pada estimasi lintasan sekunder untuk memetakan ambang ketidakstabilan.",
    )
    if metode in {"LMS", "NLMS", "RLS", "Static-FIR-Bandstop", "Static-IIR-Bandstop"}:
        st.info(
            "Metode ini tidak memakai estimasi lintasan sekunder; perubahan fasa estimasi "
            "tidak memengaruhi hasilnya."
        )

    # Key tombol dipisah dari key data session_state agar nilai bool tombol tidak menimpa tuple hasil.
    if st.button("Jalankan sweep fasa", key="fail_sweep_btn"):
        daftar_sudut = list(config.PHASE_ERROR_ANGLES_DEG)
        daftar_redaman: list[float] = []
        baris_sweep: list[dict[str, Any]] = []

        with st.spinner(f"Menyapu galat fasa untuk {metode}..."):
            for sudut in daftar_sudut:
                h_hat = suntik_galat_fasa(skenario["h_s"], sudut)
                skenario_modif = {**skenario, "h_s_hat": h_hat}
                hasil = jalankan_metode(metode, skenario_modif)
                redaman = hitung_redaman(skenario["d"], hasil["e"], skenario["s"])

                daftar_redaman.append(redaman)
                baris_sweep.append(
                    {
                        "phase_deg": sudut,
                        "attenuation_db": redaman,
                        "diverged": bool(hasil["diverged"]),
                    }
                )

        st.session_state["fail_sweep_data"] = (
            kunci_sweep,
            daftar_sudut,
            daftar_redaman,
            pd.DataFrame(baris_sweep),
        )

    sweep = st.session_state.get("fail_sweep_data")
    if sweep is None:
        render_empty_state(
            "Sweep fasa belum dijalankan",
            "Tekan Jalankan sweep fasa untuk mengukur redaman pada rentang sudut galat fasa 0 hingga 120 derajat.",
            icon="shield",
        )
    elif not isinstance(sweep, (tuple, list)) or len(sweep) != 4 or sweep[0] != kunci_sweep:
        st.info("Pilihan berubah. Jalankan sweep fasa lagi untuk memperbarui hasil.")
    else:
        _, daftar_sudut, daftar_redaman, frame = sweep
        col_chart, col_tbl = st.columns([1.6, 1.0], gap="medium")
        with col_chart:
            tampilkan_plotly(
                plot_phase_sweep_plotly(
                    daftar_sudut,
                    daftar_redaman,
                    title=f"Dampak Galat Fasa pada Redaman ({metode})",
                ),
                key="fail_phase_chart",
            )
        with col_tbl:
            st.dataframe(frame.style.format(precision=3), width="stretch")

    # Bagian B: Konsol stress interaktif
    st.divider()
    render_section_header(
        "Konsol Stress Interaktif",
        "Uji kombinasi galat fasa, delay estimasi, kuantisasi bit ADC, dan downsampling 4 kHz secara bersamaan.",
    )
    st.caption(
        "Stress ADC hanya memengaruhi referensi digital x[n]; gangguan fisik d[n] tetap. "
        "Fasa dan delay mengubah estimasi lintasan sekunder, bukan lintasan fisiknya."
    )

    kol1, kol2, kol3 = st.columns(3)
    sudut_fasa = kol1.slider("Galat fasa Δφ (derajat)", 0, 180, 90, step=5, key="stress_phase")
    delay = kol2.slider("Delay estimasi sekunder (sampel)", 0, 32, 0, key="stress_delay")
    bit = kol3.select_slider(
        "Kedalaman bit ADC", options=[16, 12, 8, 6, 4], value=16, key="stress_bits"
    )

    col_chk, col_apply = st.columns([1.6, 0.8], vertical_alignment="bottom")
    with col_chk:
        turunkan_laju = st.checkbox("Aktifkan downsampling ke 4 kHz", value=False)
        pakai_aa = st.checkbox(
            "Gunakan anti-aliasing saat downsampling",
            value=True,
            disabled=not turunkan_laju,
        )

    kunci_demo = (
        label,
        metode,
        sudut_fasa,
        delay,
        bit,
        turunkan_laju,
        pakai_aa if turunkan_laju else None,
    )
    with col_apply:
        terapkan = st.button(
            "Terapkan stress",
            type="primary",
            key="fail_apply",
            width="stretch",
        )

    if terapkan:
        with st.spinner("Menerapkan kondisi stress pada lintasan sekunder dan ADC..."):
            h_hat = suntik_tunda(suntik_galat_fasa(skenario["h_s"], sudut_fasa), delay)

            x_stress = np.asarray(skenario["x"], dtype=np.float64)
            x_stress = kuantisasi_sinyal(x_stress, bit, full_scale=config.PEAK_NORM)["x_quantized"]
            if turunkan_laju:
                x_stress = simulasi_turunkan_laju(
                    x_stress,
                    fs_in=int(skenario["fs"]),
                    fs_out=4000,
                    use_antialiasing=pakai_aa,
                )["x_processed"]

            skenario_stress = {**skenario, "x": x_stress, "h_s_hat": h_hat}
            hasil = jalankan_metode(metode, skenario_stress)
            hasil["name"] = f"{metode} (Δφ={sudut_fasa}°, delay={delay}, {bit}-bit)"
            baris = evaluasi_hasil_anc(hasil, skenario_stress)
        st.session_state["fail_demo"] = (kunci_demo, skenario_stress, hasil, baris)

    demo = st.session_state.get("fail_demo")
    if demo is None:
        render_empty_state(
            "Simulasi stress belum diterapkan",
            "Atur galat fasa, delay estimasi, kedalaman bit ADC, atau downsampling 4 kHz, lalu tekan Terapkan stress.",
            icon="activity",
        )
    elif not isinstance(demo, (tuple, list)) or len(demo) != 4 or demo[0] != kunci_demo:
        st.info("Parameter berubah. Tekan Terapkan stress lagi untuk memperbarui hasil.")
    else:
        _, skenario_stress, hasil, baris = demo
        render_section_header(
            "Hasil Uji Stress",
            f"Konfigurasi aktif: {hasil['name']}.",
            status_label="Divergen" if baris.get("diverged") else "Stabil",
            status_kind="error" if baris.get("diverged") else "active",
        )
        tampilkan_kpi(baris)
        tampilkan_pemutar_audio(skenario_stress, hasil, key="stress")
        tampilkan_grafik_utama(skenario_stress, [hasil], key_prefix="stress")


# --------------------------------------------------------------------------- #
# Tab 4: Filter & Z-Plane Inspector
# --------------------------------------------------------------------------- #
def tab_inspektur_filter() -> None:
    render_section_header(
        "Filter & Z-Plane Inspector",
        "Rancang filter statis FIR/IIR, verifikasi stabilitas pole pada lingkaran satuan bidang Z, dan inspeksi filter bank 3 pita.",
    )
    kiri, kanan = st.columns([1.05, 1.0], gap="large")

    with kiri:
        render_section_header(
            "Desain Filter Statis",
            "Bandingkan respons magnitudo, fasa, dan group delay untuk FIR Window maupun IIR Bilinier.",
        )
        jenis_desain = st.radio("Jenis desain", ["FIR window", "IIR bilinier"], horizontal=True)
        tipe_filter = st.selectbox("Tipe respons", ["bandstop", "bandpass", "lowpass"])

        if tipe_filter == "lowpass":
            cutoff: Any = st.slider("Cutoff (Hz)", 50, 7000, 1000, step=50)
        else:
            pita = st.slider("Cutoff band (Hz)", 50, 7500, (100, 500), step=50)
            cutoff = [float(pita[0]), float(pita[1])]
            if cutoff[0] >= cutoff[1]:
                st.error(
                    "Cutoff bawah harus lebih kecil dari cutoff atas. Sesuaikan rentang cutoff."
                )
                return

        if jenis_desain == "FIR window":
            col_w, col_t = st.columns(2)
            window = col_w.selectbox("Window", ["hamming", "hann", "blackman", "rectangular"])
            numtaps = col_t.slider("Jumlah tap", 33, 257, 129, step=32)
            b, a = rancang_filter_fir(tipe_filter, cutoff, numtaps=numtaps, window=window)
            judul = f"FIR {window} ({tipe_filter})"
        else:
            col_i, col_o = st.columns(2)
            tipe_iir = col_i.selectbox("Tipe IIR", ["butter", "cheby1", "ellip"])
            order = col_o.slider("Order", 2, 8, 4)
            b, a = rancang_filter_iir(tipe_iir, tipe_filter, cutoff, order=order)
            judul = f"IIR {tipe_iir} ({tipe_filter})"

        analisis = analisis_filter(b, a)
        poles = np.asarray(analisis["poles"], dtype=np.complex128)
        max_pole = float(np.max(np.abs(poles))) if poles.size else 0.0

        col_stab, col_rad = st.columns(2)
        col_stab.metric("Stabil?", "Ya" if analisis["is_stable"] else "Tidak")
        col_rad.metric("Radius pole maks |p|", f"{max_pole:.4f}")

        tampilkan_plotly(
            plot_filter_response_plotly(
                b,
                a,
                fs=int(config.FS),
                title=f"Respons Magnitudo, Fasa, dan Group Delay: {judul}",
            ),
            key="filter_resp_chart",
        )

    with kanan:
        render_section_header(
            "Diagram Pole-Zero Bidang Z",
            "Filter stabil apabila seluruh pole (tanda x) berada di dalam lingkaran satuan |z| = 1.",
            status_label="Stabil" if analisis["is_stable"] else "Tidak Stabil",
            status_kind="active" if analisis["is_stable"] else "error",
        )
        tampilkan_plotly(
            plot_pole_zero_plotly(
                analisis["zeros"],
                analisis["poles"],
                title=f"Diagram Pole-Zero Bidang Z: {judul}",
            ),
            key="filter_pz_chart",
        )

        st.divider()
        render_section_header(
            "Filter Bank Analisis 3 Pita",
            "Atur frekuensi batas Low/Mid/High untuk memeriksa komplementaritas jumlah respons H1 + H2 + H3.",
        )
        numtaps_fb = st.slider("Orde filter bank", 65, 257, 129, step=32, key="fb_taps")
        col_low, col_high = st.columns(2)
        low_cut = col_low.number_input("Cutoff low (Hz)", 100, 1500, 500, step=50)
        high_cut = col_high.number_input("Cutoff high (Hz)", 1000, 6000, 2000, step=100)
        if low_cut >= high_cut:
            st.error("Cutoff low harus lebih kecil dari Cutoff high.")
            return
        tampilkan_plotly(
            plot_filter_bank_3band_plotly(
                fs=int(config.FS),
                numtaps=numtaps_fb,
                low_cut=float(low_cut),
                high_cut=float(high_cut),
            ),
            key="filter_bank_chart",
        )


# --------------------------------------------------------------------------- #
# Entrypoint utama
# --------------------------------------------------------------------------- #
def _ekstrak_telemetri_sesi() -> tuple[str | None, str | None, float | None, bool]:
    """Ambil telemetri sesi riil dari ``st.session_state`` tanpa angka palsu."""
    payload = st.session_state.get("live_payload")
    if isinstance(payload, (tuple, list)) and len(payload) == 4:
        _, skenario_t, hasil_t, baris_t = payload
        nama_skenario = str(skenario_t.get("name", "")) or None
        nama_metode = str(hasil_t.get("name", "")) or None
        raw_nr = baris_t.get("noise_attenuation_db")
        nr_db = float(raw_nr) if raw_nr is not None and np.isfinite(float(raw_nr)) else None
        diverged = bool(baris_t.get("diverged", False))
        return nama_skenario, nama_metode, nr_db, diverged

    active_scen = st.session_state.get("live_scenario")
    active_meth = st.session_state.get("live_method")
    return (
        str(active_scen) if active_scen else None,
        str(active_meth) if active_meth else None,
        None,
        False,
    )


def main() -> None:
    """Bangun tema Spotify gelap, kerangka halaman, keempat tab, dan sidebar telemetri."""
    inject_spotify_theme()
    render_app_header(
        title="ANC Interactive Sandbox",
        subtitle="Kelompok 10, S1 Sains Data UNESA. Simulasi peredaman bising aktif Hybrid Subband dan Robust VSS-FxLMS.",
        fs=int(config.FS),
        duration=float(config.DURATION),
        notice="Simulasi berjalan pada file audio 16 kHz (10 dtk). Aplikasi ini tidak meredam suara mikrofon ruangan secara langsung.",
    )

    skenario_tersedia = peta_skenario_tersedia()
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Live ANC Studio",
            "Multi-Method Benchmark",
            "Failure Mode & ADC Stress Lab",
            "Filter & Z-Plane Inspector",
        ]
    )

    with tab1:
        tab_studio_langsung(skenario_tersedia)
    with tab2:
        tab_banding_metode(skenario_tersedia)
    with tab3:
        tab_lab_kegagalan(skenario_tersedia)
    with tab4:
        tab_inspektur_filter()

    active_scenario, active_method, last_nr_db, diverged = _ekstrak_telemetri_sesi()
    render_sidebar_shell(
        scenario_count=len(skenario_tersedia),
        fs=int(config.FS),
        duration=float(config.DURATION),
        active_scenario=active_scenario,
        active_method=active_method,
        last_nr_db=last_nr_db,
        diverged=diverged,
    )


if __name__ == "__main__":
    main()
