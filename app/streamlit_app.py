"""ANC Interactive Sandbox — aplikasi Streamlit buat proyek PSD Kelompok 10.

Jalankan dengan::

    streamlit run app/streamlit_app.py

Ada empat tab:
1. Simulasi ANC — pilih preset/unggah WAV, pilih algoritma & parameter, audio + metrik.
2. Multi-Method Comparison — adu beberapa algoritma pada satu skenario.
3. Failure Mode & ADC Stress Lab — galat fasa, delay, bit-depth, dan aliasing.
4. Filter & Z-Plane Inspector — desain FIR/IIR dan respons filter bank 3 pita.
"""

from __future__ import annotations

import io
import hashlib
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
from experiments.run_benchmark import REGISTRI_METODE, cari_file_skenario, muat_skenario  # noqa: E402
from src.acoustic_paths import (  # noqa: E402
    terapkan_lintasan_akustik,
    suntik_tunda,
    suntik_galat_fasa,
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
from src.visualizer import (  # noqa: E402
    gambar_filter_bank_3pita,
    gambar_galat_fasa,
    gambar_gelombang,
    gambar_kurva_belajar,
    gambar_pole_zero,
    gambar_psd,
    gambar_respons_filter,
    gambar_spektrogram,
)

st.set_page_config(page_title="ANC Interactive Sandbox — Kelompok 10", layout="wide")

NAMA_METODE = list(REGISTRI_METODE)


# --------------------------------------------------------------------------- #
# Fungsi bantuan
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def muat_skenario_cached(path: str) -> dict[str, Any]:
    """Muat dan cache satu paket skenario Kontrak 2."""
    return muat_skenario(path)


def peta_skenario_tersedia() -> dict[str, str]:
    """Peta label -> path buat semua skenario lokal (termasuk primer/extended)."""
    label_ke_path: dict[str, str] = {}
    for path in cari_file_skenario(sertakan_primer=True, sertakan_extended=True):
        try:
            skenario = muat_skenario_cached(str(path))
        except Exception:
            continue
        label = f"{skenario['name']}  ({path.parent.name})"
        label_ke_path[label] = str(path)
    return label_ke_path


def jadi_byte_wav(sinyal: np.ndarray, fs: int) -> bytes:
    """Ubah sinyal jadi byte WAV PCM-16 buat ``st.audio``."""
    arr = np.asarray(sinyal, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Audio mengandung sampel tidak valid; tidak dapat diputar atau diunduh.")
    buffer = io.BytesIO()
    sf.write(buffer, np.clip(arr, -1.0, 1.0), int(fs), format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def tampilkan_gambar(fig) -> None:
    """Tampilkan gambar matplotlib lalu tutup biar memorinya balik."""
    st.pyplot(fig, use_container_width=True)
    import matplotlib.pyplot as plt

    plt.close(fig)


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
    berkas_unggahan, skenario_rujukan: dict[str, Any]
) -> dict[str, Any] | None:
    """Bangun skenario Kontrak 2 dari WAV unggahan, pakai RIR skenario rujukan."""
    if berkas_unggahan is None:
        return None

    # file sementara karena muat_dan_standarkan_audio maunya path/berkas audio
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        tmp.write(berkas_unggahan.getvalue())
        tmp.flush()
        x = muat_dan_standarkan_audio(tmp.name, fs=config.FS, duration=config.DURATION)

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


def muat_wav_campuran(unggahan, *, ucapan: bool) -> np.ndarray:
    """Standarkan komponen terpisah; ucapan tidak diulang saat terlalu pendek."""
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        tmp.write(unggahan.getvalue())
        tmp.flush()
        return muat_dan_standarkan_audio(
            tmp.name, fs=config.FS, duration=config.DURATION,
            pad_mode="zero" if ucapan else "loop", trim_mode="start",
        )


def buat_skenario_ucapan_bising(
    ucapan: np.ndarray, bising: np.ndarray, rujukan: dict[str, Any],
    snr_db: float, *, nama_ucapan: str = "ucapan", nama_bising: str = "bising",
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
    s = s * np.sqrt(noise_power * 10**(snr_db / 10) / np.sum(s**2))
    peak = max(np.max(np.abs(x)), np.max(np.abs(s)), np.max(np.abs(noise + s)))
    gain = min(1.0, config.PEAK_NORM / peak)
    x, s = x * gain, s * gain
    d = terapkan_lintasan_akustik(x, hp) + s
    meta = {
        "scenario": f"Ucapan+Bising-{Path(nama_ucapan).stem}",
        "source_type": "speech_noise_mix", "snr_in_db": float(snr_db),
        "sources": {"speech": nama_ucapan, "noise": nama_bising,
                    "reference_rir": rujukan["name"]},
    }
    return {"x": x, "s": s, "d": d, "h_p": hp, "h_s": hs, "h_s_hat": hs.copy(),
            "fs": int(config.FS), "name": meta["scenario"],
            "meta": json.dumps(meta), "meta_dict": meta}


def kontrol_parameter(metode: str) -> dict[str, Any]:
    """Tampilkan widget parameter buat satu metode dan balikin nilai timpaannya."""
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
        timpa["M"] = st.slider("Panjang filter M (RLS, 16–64)", 16, 64, 32, step=8)
        timpa["forgetting_factor"] = st.number_input(
            "Faktor pelupaan λ", 0.95, 1.0, 0.999, format="%.4f"
        )

    elif metode == "Subband-FxLMS":
        m1 = st.slider("Tap pita low", 32, 160, 128, step=16)
        m2 = st.slider("Tap pita mid", 16, 96, 64, step=8)
        m3 = st.slider("Tap pita high", 8, 64, 32, step=8)
        mu1 = st.number_input("μ pita low", 1e-4, 0.05, 0.005, format="%.4f")
        mu2 = st.number_input("μ pita mid", 1e-4, 0.05, 0.01, format="%.4f")
        mu3 = st.number_input("μ pita high", 1e-4, 0.05, 0.005, format="%.4f")
        timpa.update({"M_bands": (m1, m2, m3), "mu_bands": (mu1, mu2, mu3)})

    elif metode == "Robust-VSS-Leaky-FxLMS":
        timpa["M"] = st.slider("Panjang filter M", 16, 128, 64, step=16)
        timpa["mu_max"] = st.number_input("μ maksimum", 1e-3, 0.2, 0.02, format="%.4f")
        timpa["mu_min"] = st.number_input("μ minimum", 1e-8, 1e-2, 1e-5, format="%.7f")
        timpa["gamma"] = st.number_input("Leakage γ", 0.9, 1.0, 0.9995, format="%.5f")
        timpa["tau_c"] = st.number_input("Soft-clip τc", 0.05, 2.0, 0.4, format="%.3f")
        timpa["alpha"] = st.number_input("VSS α", 0.0, 10.0, 2.0, format="%.2f")

    elif metode.startswith("Static-FIR"):
        timpa["numtaps"] = st.slider("Jumlah tap", 33, 257, 129, step=32, key="live_fir_taps")
        timpa["window"] = st.selectbox("Window", ["hamming", "hann", "blackman", "rectangular"], key="live_fir_window")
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
    """Kartu metrik utama buat satu baris hasil."""
    kolom = st.columns(4)
    redaman = baris.get("noise_attenuation_db", float("nan"))
    delta_snr = baris.get("delta_snr_db", float("nan"))
    t90 = baris.get("t90_ms", float("nan"))

    kolom[0].metric("Redaman bising", "—" if not np.isfinite(redaman) else f"{redaman:.2f} dB")
    kolom[1].metric("ΔSNR", "—" if not np.isfinite(delta_snr) else f"{delta_snr:.2f} dB")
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
    st.caption("Redaman positif: bising berkurang; negatif: bising bertambah. "
               "ΔSNR hanya tersedia bila ada referensi ucapan bersih. "
               "T90: waktu mencapai 90% penurunan MSE dari level awal menuju level tunak.")
    kolom[3].metric("Runtime", f"{baris.get('runtime_sec', 0.0):.2f} dtk")

    if baris.get("diverged"):
        st.error(
            "Algoritma divergen (guard aktif): residual berisi NaN dan metrik cuma "
            "dihitung pada bagian sinyal yang valid."
        )


def tampilkan_pemutar_audio(
    skenario: dict[str, Any], hasil: dict[str, Any], *, key: str
) -> None:
    """Tiga pemutar audio: before, anti-noise, dan after."""
    fs = int(skenario["fs"])
    kiri, tengah, kanan = st.columns(3)

    kiri.caption("Before — d[n]")
    kiri.audio(jadi_byte_wav(skenario["d"], fs), format="audio/wav")

    if hasil.get("diverged") or any(
        not np.all(np.isfinite(hasil[k])) for k in ("e", "y_sec")
    ):
        st.warning("Audio hasil dan unduhan dinonaktifkan karena proses gagal/divergen. "
                   "Sampel yang belum diproses tidak dianggap sebagai keheningan.")
        return

    if any(np.max(np.abs(a)) > 1.0 for a in (skenario["d"], hasil["y_sec"], hasil["e"])):
        st.warning("Sebagian audio melebihi rentang WAV dan akan terpotong (clipping). "
                   "Metrik dihitung dari sinyal asli sebelum clipping.")
    tengah.caption("Anti-noise — y_sec[n]")
    tengah.audio(jadi_byte_wav(hasil["y_sec"], fs), format="audio/wav")

    kanan.caption("After — e[n]")
    wav = jadi_byte_wav(hasil["e"], fs)
    kanan.audio(wav, format="audio/wav")
    kanan.download_button("Unduh After WAV", wav, file_name="anc_after.wav",
                          mime="audio/wav", key=f"{key}_wav")


def tampilkan_grafik_utama(skenario: dict[str, Any], results: list[dict[str, Any]]) -> None:
    """Empat grafik inti buat satu hasil atau perbandingan."""
    fs = int(skenario["fs"])
    pertama = results[0]

    tampilkan_gambar(gambar_gelombang(skenario["d"], pertama["e"], fs=fs,
                                   judul=f"Waveform — {pertama['name']}"))
    tampilkan_gambar(gambar_psd(skenario["d"], results, fs=fs))
    tampilkan_gambar(gambar_spektrogram(skenario["d"], pertama["e"], fs=fs))
    tampilkan_gambar(gambar_kurva_belajar(results, fs=fs))


# --------------------------------------------------------------------------- #
# Tab 1: Simulasi ANC
# --------------------------------------------------------------------------- #
def tab_studio_langsung(skenario_tersedia: dict[str, str]) -> None:
    st.subheader("Simulasi ANC")
    if not skenario_tersedia:
        st.warning("Tidak ada skenario .npz. Jalankan experiments/build_scenarios.py lebih dulu.")
        return

    sumber = st.radio("Sumber sinyal", ["Preset skenario", "Ucapan + bising", "Upload WAV"], horizontal=True)
    label = st.selectbox("Skenario preset", list(skenario_tersedia), key="live_scenario")
    skenario = muat_skenario_cached(skenario_tersedia[label])

    identitas_unggahan = None
    if sumber == "Upload WAV":
        st.info("Seluruh WAV dianggap sebagai referensi bising, bukan rekaman yang "
                "dipisahkan menjadi ucapan dan noise. Lintasan akustik mengikuti preset. "
                "Audio dijadikan mono 16 kHz, dinormalisasi, dan dipotong/diulang menjadi 10 detik.")
        unggahan = st.file_uploader(
            "Unggah file WAV (mono/stereo, akan di-resample ke 16 kHz)", type=["wav"]
        )
        if unggahan is None:
            st.info("Unggah WAV sebelum menjalankan simulasi.")
            return
        identitas_unggahan = (unggahan.name, hashlib.sha256(unggahan.getvalue()).hexdigest())
        try:
            skenario = skenario_dari_unggahan(unggahan, skenario) or skenario
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(f"WAV tidak dapat dibaca: {exc}")
            return

    if sumber == "Ucapan + bising":
        st.info("Unggah ucapan bersih yang ingin dipertahankan. Aplikasi menambahkan bising "
                "terpisah untuk membuat Before, lalu ANC mencoba mengurangi bising tersebut. "
                "Ini simulasi dengan referensi bising yang diketahui, bukan pemisahan otomatis "
                "rekaman yang sudah bercampur.")
        st.caption("Audio dijadikan mono 16 kHz, diambil 10 detik pertama. Ucapan pendek "
                   "dilengkapi hening; bising pendek diulang. Preset menentukan lintasan akustik.")
        ucapan_file = st.file_uploader("Ucapan bersih (WAV)", type=["wav"], key="mix_speech")
        sumber_bising = st.radio("Sumber bising tambahan", ["Bising dari preset", "Upload bising WAV"],
                                horizontal=True, key="mix_noise_source")
        bising_file = None
        if sumber_bising == "Upload bising WAV":
            bising_file = st.file_uploader("Bising saja (WAV)", type=["wav"], key="mix_noise")
        else:
            st.caption("Hanya komponen bising preset yang digunakan; ucapan bawaan preset tidak ikut.")
        snr_db = st.slider("SNR campuran awal (dB)", -10, 20, 0, step=1, key="mix_snr")
        st.caption("0 dB: energi ucapan dan bising sama. Nilai negatif: bising lebih kuat. "
                   "Nilai positif: ucapan lebih kuat. Dihitung sepanjang klip 10 detik.")
        if ucapan_file is None or (sumber_bising == "Upload bising WAV" and bising_file is None):
            st.info("Unggah ucapan dan lengkapi sumber bising sebelum menjalankan ANC.")
            return
        try:
            ucapan = muat_wav_campuran(ucapan_file, ucapan=True)
            bising = (muat_wav_campuran(bising_file, ucapan=False)
                      if bising_file is not None else skenario["x"])
            skenario = buat_skenario_ucapan_bising(
                ucapan, bising, skenario, snr_db, nama_ucapan=ucapan_file.name,
                nama_bising=bising_file.name if bising_file is not None else label,
            )
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(f"Campuran tidak dapat dibuat: {exc}")
            return
        identitas_unggahan = (
            ucapan_file.name, hashlib.sha256(ucapan_file.getvalue()).hexdigest(),
            sumber_bising, snr_db,
            (bising_file.name, hashlib.sha256(bising_file.getvalue()).hexdigest())
            if bising_file is not None else None,
        )
        st.caption("Target — ucapan yang ingin dipertahankan (volume mengikuti campuran)")
        st.audio(jadi_byte_wav(skenario["s"], skenario["fs"]), format="audio/wav")
        st.caption("Setelah dijalankan, bandingkan Before dan After pada volume pemutar yang sama. "
                   "Keberhasilan bergantung pada algoritma dan jenis bising; ucapan bisa ikut terdistorsi.")

    metode = st.selectbox(
        "Algoritma", NAMA_METODE, index=NAMA_METODE.index("FxLMS"), key="live_method"
    )
    with st.expander("Parameter algoritma", expanded=True):
        parameter = kontrol_parameter(metode)

    if "cutoff" in parameter and parameter["cutoff"][0] >= parameter["cutoff"][1]:
        st.error("Cutoff bawah harus lebih kecil dari cutoff atas.")
        return
    if parameter.get("mu_min", 0) > parameter.get("mu_max", float("inf")):
        st.error("μ minimum tidak boleh melebihi μ maksimum.")
        return

    dijalankan = st.button("Jalankan ANC", type="primary", key="live_run")
    kunci = (label, sumber, identitas_unggahan, metode, json.dumps(parameter, sort_keys=True, default=str))

    if dijalankan:
        with st.spinner("Menjalankan ANC..."):
            hasil = jalankan_metode(metode, skenario, parameter)
            baris = evaluasi_hasil_anc(hasil, skenario)
        st.session_state["live_payload"] = (kunci, skenario, hasil, baris)

    payload = st.session_state.get("live_payload")
    if payload is None:
        st.info("Pilih algoritma lalu tekan **Jalankan ANC**.")
        return

    kunci_tersimpan, skenario_tersimpan, hasil, baris = payload
    if kunci_tersimpan != kunci:
        st.info("Parameter berubah — tekan **Jalankan ANC** lagi buat memperbarui hasil.")
        return

    tampilkan_kpi(baris)
    tampilkan_pemutar_audio(skenario_tersimpan, hasil, key="live")
    st.download_button("Unduh metrik CSV", pd.DataFrame([baris]).to_csv(index=False),
                       file_name="anc_metrics.csv", mime="text/csv", key="live_csv")
    tampilkan_grafik_utama(skenario_tersimpan, [hasil])


# --------------------------------------------------------------------------- #
# Tab 2: Perbandingan multi-metode
# --------------------------------------------------------------------------- #
def tab_banding_metode(skenario_tersedia: dict[str, str]) -> None:
    st.subheader("Multi-Method Comparison")
    if not skenario_tersedia:
        st.warning("Tidak ada skenario .npz.")
        return

    label = st.selectbox("Skenario", list(skenario_tersedia), key="multi_scenario")
    skenario = muat_skenario_cached(skenario_tersedia[label])

    bawaan = [m for m in ("FxLMS", "Subband-FxLMS", "Robust-VSS-Leaky-FxLMS") if m in NAMA_METODE]
    terpilih = st.multiselect("Algoritma (2–4)", NAMA_METODE, default=bawaan, max_selections=4)
    dijalankan = st.button("Bandingkan", type="primary", key="multi_run")

    kunci = (label, tuple(terpilih))
    if dijalankan:
        if len(terpilih) < 2:
            st.warning("Pilih minimal dua algoritma.")
            return

        daftar_hasil: list[dict[str, Any]] = []
        daftar_baris: list[dict[str, Any]] = []
        progres = st.progress(0.0, text="Menjalankan...")

        for idx, metode in enumerate(terpilih, start=1):
            hasil = jalankan_metode(metode, skenario)
            daftar_hasil.append(hasil)
            daftar_baris.append(evaluasi_hasil_anc(hasil, skenario))
            progres.progress(idx / len(terpilih), text=f"Selesai: {metode}")
        progres.empty()

        st.session_state["multi_payload"] = (kunci, skenario, daftar_hasil, daftar_baris)

    payload = st.session_state.get("multi_payload")
    if payload is None:
        st.info("Pilih beberapa algoritma lalu tekan **Bandingkan**.")
        return

    kunci_tersimpan, skenario_tersimpan, daftar_hasil, daftar_baris = payload
    if kunci_tersimpan != kunci:
        st.info("Pilihan berubah — tekan **Bandingkan** lagi.")
        return

    tabel = pd.DataFrame(daftar_baris)[
        [
            "method", "noise_attenuation_db", "delta_snr_db", "t90_ms",
            "stoi", "lsd_db", "runtime_sec", "diverged",
        ]
    ]
    st.dataframe(tabel.style.format(precision=3), use_container_width=True)

    fs = int(skenario_tersimpan["fs"])
    tampilkan_gambar(gambar_kurva_belajar(daftar_hasil, fs=fs))
    tampilkan_gambar(gambar_psd(skenario_tersimpan["d"], daftar_hasil, fs=fs))
    metode_audio = st.selectbox("Metode untuk audio After", [h["name"] for h in daftar_hasil],
                               key="multi_audio_method")
    hasil_audio = next(h for h in daftar_hasil if h["name"] == metode_audio)
    tampilkan_pemutar_audio(skenario_tersimpan, hasil_audio, key="multi")
    st.download_button("Unduh perbandingan CSV", pd.DataFrame(daftar_baris).to_csv(index=False),
                       file_name="anc_comparison.csv", mime="text/csv", key="multi_csv")


# --------------------------------------------------------------------------- #
# Tab 3: Lab failure mode dan stress ADC
# --------------------------------------------------------------------------- #
def tab_lab_kegagalan(skenario_tersedia: dict[str, str]) -> None:
    st.subheader("Failure Mode & ADC Stress Lab")
    if not skenario_tersedia:
        st.warning("Tidak ada skenario .npz.")
        return

    labels = list(skenario_tersedia)
    idx_bawaan = next((i for i, nama in enumerate(labels) if "S4" in nama or "S5" in nama), 0)
    label = st.selectbox("Skenario dasar", labels, index=idx_bawaan, key="fail_scenario")
    skenario = muat_skenario_cached(skenario_tersedia[label])
    metode = st.selectbox(
        "Algoritma", NAMA_METODE, index=NAMA_METODE.index("FxLMS"), key="fail_method"
    )

    kunci_sweep = (label, metode)
    st.markdown("**Sweep galat fasa lintasan sekunder Δφ**")
    if metode in {"LMS", "NLMS", "RLS", "Static-FIR-Bandstop", "Static-IIR-Bandstop"}:
        st.info("Metode ini tidak memakai estimasi lintasan sekunder; perubahan fasa "
                "estimasi tidak memengaruhi hasilnya.")
    # CATATAN: key tombol dan key data tidak boleh sama — key tombol dipakai
    # Streamlit untuk nilai bool tekanan, dan akan menimpa tuple hasil sweep.
    if st.button("Jalankan sweep fasa", key="fail_sweep_btn"):
        daftar_sudut = list(config.PHASE_ERROR_ANGLES_DEG)
        daftar_redaman: list[float] = []
        baris: list[dict[str, Any]] = []

        with st.spinner("Menyapu galat fasa..."):
            for sudut in daftar_sudut:
                h_hat = suntik_galat_fasa(skenario["h_s"], sudut)
                skenario_modif = {**skenario, "h_s_hat": h_hat}
                hasil = jalankan_metode(metode, skenario_modif)
                redaman = hitung_redaman(skenario["d"], hasil["e"], skenario["s"])

                daftar_redaman.append(redaman)
                baris.append(
                    {"phase_deg": sudut, "attenuation_db": redaman, "diverged": bool(hasil["diverged"])}
                )

        st.session_state["fail_sweep_data"] = (kunci_sweep, daftar_sudut, daftar_redaman, pd.DataFrame(baris))

    sweep = st.session_state.get("fail_sweep_data")
    # Pengaman: hanya bongkar bila benar-benar tuple hasil (bukan nilai widget bool).
    if sweep is not None and (
        not isinstance(sweep, (tuple, list)) or len(sweep) != 4 or sweep[0] != kunci_sweep
    ):
        st.info("Pilihan berubah — jalankan sweep fasa lagi untuk memperbarui hasil.")
    elif sweep is not None:
        _, daftar_sudut, daftar_redaman, frame = sweep
        tampilkan_gambar(gambar_galat_fasa(daftar_sudut, daftar_redaman, judul=f"Phase sweep — {metode}"))
        st.dataframe(frame.style.format(precision=3), use_container_width=True)

    st.divider()
    st.markdown("**Demo stress interaktif**")
    st.caption("Stress ADC hanya memengaruhi referensi digital x; gangguan fisik d tetap. "
               "Fasa dan delay mengubah estimasi lintasan sekunder, bukan lintasan fisiknya.")

    kol1, kol2, kol3 = st.columns(3)
    sudut_fasa = kol1.slider("Galat fasa Δφ (derajat)", 0, 180, 90, step=5, key="stress_phase")
    delay = kol2.slider("Delay estimasi sekunder (sampel)", 0, 32, 0, key="stress_delay")
    bit = kol3.select_slider("Kedalaman bit ADC", options=[16, 12, 8, 6, 4], value=16, key="stress_bits")

    turunkan_laju = st.checkbox("Aktifkan downsampling ke 4 kHz", value=False)
    pakai_aa = st.checkbox(
        "Gunakan anti-aliasing saat downsampling", value=True, disabled=not turunkan_laju
    )

    kunci_demo = (label, metode, sudut_fasa, delay, bit, turunkan_laju,
                  pakai_aa if turunkan_laju else None)
    if st.button("Terapkan stress", type="primary", key="fail_apply"):
        # gabungin galat fasa + delay pada estimasi lintasan sekunder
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
    if demo is not None and (len(demo) != 4 or demo[0] != kunci_demo):
        st.info("Parameter berubah — tekan Terapkan stress lagi untuk memperbarui hasil.")
    elif demo is not None:
        _, skenario_stress, hasil, baris = demo
        tampilkan_kpi(baris)
        tampilkan_pemutar_audio(skenario_stress, hasil, key="stress")
        tampilkan_grafik_utama(skenario_stress, [hasil])


# --------------------------------------------------------------------------- #
# Tab 4: Inspektur filter dan bidang-Z
# --------------------------------------------------------------------------- #
def tab_inspektur_filter() -> None:
    st.subheader("Filter & Z-Plane Inspector")
    kiri, kanan = st.columns(2)

    with kiri:
        st.markdown("**Desain filter statis**")
        jenis_desain = st.radio("Jenis desain", ["FIR window", "IIR bilinier"], horizontal=True)
        tipe_filter = st.selectbox("Tipe respons", ["bandstop", "bandpass", "lowpass"])

        if tipe_filter == "lowpass":
            cutoff: Any = st.slider("Cutoff (Hz)", 50, 7000, 1000, step=50)
        else:
            pita = st.slider("Cutoff band (Hz)", 50, 7500, (100, 500), step=50)
            cutoff = [float(pita[0]), float(pita[1])]
            if cutoff[0] >= cutoff[1]:
                st.error("Cutoff bawah harus lebih kecil dari cutoff atas.")
                return

        if jenis_desain == "FIR window":
            window = st.selectbox("Window", ["hamming", "hann", "blackman", "rectangular"])
            numtaps = st.slider("Jumlah tap", 33, 257, 129, step=32)
            b, a = rancang_filter_fir(tipe_filter, cutoff, numtaps=numtaps, window=window)
            judul = f"FIR {window} — {tipe_filter}"
        else:
            tipe_iir = st.selectbox("Tipe IIR", ["butter", "cheby1", "ellip"])
            order = st.slider("Order", 2, 8, 4)
            b, a = rancang_filter_iir(tipe_iir, tipe_filter, cutoff, order=order)
            judul = f"IIR {tipe_iir} — {tipe_filter}"

        analisis = analisis_filter(b, a)
        st.metric("Stabil?", "Ya" if analisis["is_stable"] else "Tidak")
        tampilkan_gambar(gambar_respons_filter(b, a, judul=judul))

    with kanan:
        st.markdown("**Diagram pole-zero**")
        tampilkan_gambar(gambar_pole_zero(analisis["zeros"], analisis["poles"],
                                       judul=f"Pole-Zero — {judul}"))

        st.markdown("**3-Band analysis filter bank**")
        numtaps_fb = st.slider("Orde filter bank", 65, 257, 129, step=32, key="fb_taps")
        low_cut = st.number_input("Cutoff low (Hz)", 100, 1500, 500, step=50)
        high_cut = st.number_input("Cutoff high (Hz)", 1000, 6000, 2000, step=100)
        if low_cut >= high_cut:
            st.error("Cutoff low harus lebih kecil dari Cutoff high.")
            return
        tampilkan_gambar(gambar_filter_bank_3pita(
            numtaps=numtaps_fb, low_cut=low_cut, high_cut=high_cut
        ))


def main() -> None:
    """Bangun kerangka halaman dan keempat tab."""
    st.title("ANC Interactive Sandbox")
    st.caption(
        "Kelompok 10 — S1 Sains Data UNESA · Hybrid Subband & Robust VSS-FxLMS · "
        f"fs = {config.FS} Hz, durasi = {config.DURATION:.0f} dtk"
    )

    st.caption("Simulasi pada file audio; aplikasi tidak meredam suara ruangan secara langsung.")
    skenario_tersedia = peta_skenario_tersedia()
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Simulasi ANC",
            "Multi-Method Comparison",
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


if __name__ == "__main__":
    main()
