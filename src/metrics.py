"""Metrik evaluasi ANC.

Semua fungsi terima sinyal 1D float64 dengan laju ``fs`` Hz. Kalau hasil
algoritma divergen dan residualnya ada NaN/Inf, larik otomatis dipotong sebelum
sampel bermasalah itu, jadi tabel dan aplikasi nggak ikut crash.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from scipy import signal

from config import FS

EPS = 1e-18

# batas pita frekuensi buat redaman berbasis PSD (Hz)
PITA_HZ: dict[str, tuple[float, float]] = {
    "low": (20.0, 500.0),
    "mid": (500.0, 2000.0),
    "high": (2000.0, 8000.0),
}


def ratakan_float64(nilai: np.ndarray | list[float]) -> np.ndarray:
    """Ratakan masukan jadi vektor float64 satu dimensi."""
    return np.asarray(nilai, dtype=np.float64).ravel()


def potong_sebelum_tak_valid(*daftar_sinyal: np.ndarray) -> list[np.ndarray]:
    """Potong tiap sinyal sampai sebelum kemunculan NaN/Inf pertama."""
    hasil: list[np.ndarray] = []
    for sinyal in daftar_sinyal:
        mask_valid = np.isfinite(sinyal)
        if not np.all(mask_valid):
            pertama_buruk = int(np.argmin(mask_valid))
            hasil.append(sinyal[:pertama_buruk])
        else:
            hasil.append(sinyal)
    return hasil


def samakan_panjang_sinyal(*daftar_sinyal: np.ndarray) -> list[np.ndarray]:
    """Bikin semua sinyal sama panjang: potong di non-finit lalu ke panjang terpendek."""
    terpotong = potong_sebelum_tak_valid(*daftar_sinyal)
    panjang = min((s.size for s in terpotong), default=0)
    return [s[:panjang] for s in terpotong]


def hitung_redaman(
    d: np.ndarray,
    e: np.ndarray,
    s: np.ndarray | None = None,
) -> float:
    """Redaman bising dalam dB: ``10 log10(sum((d-s)^2) / sum((e-s)^2))``.

    Kalau ada ucapan bersih ``s``, daya ucapan dibuang dulu dari pembilang dan
    penyebut supaya yang kehitung cuma redaman bisingnya saja.
    """
    sinyal_d, sinyal_e = ratakan_float64(d), ratakan_float64(e)
    if s is None:
        sinyal_s = np.zeros(min(sinyal_d.size, sinyal_e.size), dtype=np.float64)
    else:
        sinyal_s = ratakan_float64(s)

    sinyal_d, sinyal_e, sinyal_s = samakan_panjang_sinyal(sinyal_d, sinyal_e, sinyal_s)
    if sinyal_d.size == 0:
        return float("nan")

    bising_masuk = sinyal_d - sinyal_s
    bising_keluar = sinyal_e - sinyal_s
    daya_masuk = float(np.sum(bising_masuk**2))
    daya_keluar = float(np.sum(bising_keluar**2))

    if daya_masuk <= EPS:
        return float("nan")
    return float(10.0 * np.log10((daya_masuk + EPS) / (daya_keluar + EPS)))


def hitung_delta_snr(s: np.ndarray, d: np.ndarray, e: np.ndarray) -> float:
    """Balikin ``SNR_out - SNR_in`` dalam dB buat skenario yang ada ucapannya."""
    sinyal_s, sinyal_d, sinyal_e = samakan_panjang_sinyal(ratakan_float64(s), ratakan_float64(d), ratakan_float64(e))
    if sinyal_s.size == 0:
        return float("nan")

    daya_ucapan = float(np.sum(sinyal_s**2))
    if daya_ucapan <= EPS:
        return float("nan")

    bising_masuk = sinyal_d - sinyal_s
    bising_keluar = sinyal_e - sinyal_s
    snr_masuk = 10.0 * np.log10(
        (daya_ucapan + EPS) / (float(np.sum(bising_masuk**2)) + EPS)
    )
    snr_keluar = 10.0 * np.log10(
        (daya_ucapan + EPS) / (float(np.sum(bising_keluar**2)) + EPS)
    )
    return float(snr_keluar - snr_masuk)


def hitung_redaman_psd_pita(
    d: np.ndarray,
    e: np.ndarray,
    fs: int = FS,
    s: np.ndarray | None = None,
) -> dict[str, float]:
    """Redaman PSD terintegrasi (dB) buat pita low, mid, high (metode Welch)."""
    sinyal_d, sinyal_e = samakan_panjang_sinyal(ratakan_float64(d), ratakan_float64(e))

    if s is not None:
        sinyal_s = ratakan_float64(s)[: sinyal_d.size]
        if sinyal_s.size < sinyal_d.size:
            sinyal_s = np.pad(sinyal_s, (0, sinyal_d.size - sinyal_s.size))
        # buang ucapan dulu supaya PSD yang diukur cuma komponen bising
        sinyal_d = sinyal_d - sinyal_s
        sinyal_e = sinyal_e - sinyal_s

    if sinyal_d.size < 8:
        return {f"atten_{pita}_db": float("nan") for pita in PITA_HZ}

    nperseg = int(min(sinyal_d.size, 4096, max(256, sinyal_d.size // 4)))
    frek, psd_d = signal.welch(sinyal_d, fs=fs, nperseg=nperseg, scaling="density")
    _, psd_e = signal.welch(sinyal_e, fs=fs, nperseg=nperseg, scaling="density")

    hasil: dict[str, float] = {}
    for nama_pita, (bawah, atas) in PITA_HZ.items():
        mask = (frek >= bawah) & (frek <= atas)
        if not np.any(mask):
            hasil[f"atten_{nama_pita}_db"] = float("nan")
            continue

        daya_d = float(np.sum(psd_d[mask]))
        daya_e = float(np.sum(psd_e[mask]))
        if daya_d <= EPS:
            hasil[f"atten_{nama_pita}_db"] = float("nan")
        else:
            hasil[f"atten_{nama_pita}_db"] = float(
                10.0 * np.log10((daya_d + EPS) / (daya_e + EPS))
            )
    return hasil


def hitung_waktu_konvergensi_ms(
    mse_inst: np.ndarray,
    fs: int = FS,
    smooth_ms: float = 2.0,
    fraksi_awal: float = 0.05,
    fraksi_tunak: float = 0.10,
    fraksi_target: float = 0.90,
    hold_ms: float = 100.0,
) -> float:
    """Cari T90: waktu (ms) yang dibutuhkan MSE mse_halus buat turun 90% ke keadaan tunak.

    MSE dihaluskan moving average. Level awal = rata-rata 5% sampel pertama,
    level tunak = rata-rata 10% sampel terakhir. Balikin ``inf`` kalau target
    nggak bertahan selama hold_ms atau sinyalnya terlalu pendek/degenerate.
    Waktu dilaporkan pada akhir interval konfirmasi, termasuk jendela smoothing.
    """
    if not np.all(np.isfinite([fs, smooth_ms, hold_ms, fraksi_awal, fraksi_tunak, fraksi_target])):
        raise ValueError("Convergence parameters must be finite")
    if fs <= 0 or smooth_ms <= 0 or hold_ms <= 0:
        raise ValueError("fs, smooth_ms and hold_ms must be positive")
    if not all(0 < value <= 1 for value in (fraksi_awal, fraksi_tunak, fraksi_target)):
        raise ValueError("Convergence fractions must be in (0, 1]")
    mse = potong_sebelum_tak_valid(ratakan_float64(mse_inst))[0]
    if mse.size < 8:
        return float("inf")

    jendela = max(1, int(round(float(fs) * float(smooth_ms) / 1000.0)))
    if jendela > mse.size:
        return float("inf")
    if jendela > 1:
        kernel = np.ones(jendela, dtype=np.float64) / jendela
        mse_halus = np.convolve(mse, kernel, mode="valid")
    else:
        mse_halus = mse.copy()

    if mse_halus.size == 0 or not np.all(np.isfinite(mse_halus)):
        return float("inf")

    n_awal = max(1, int(round(mse_halus.size * float(fraksi_awal))))
    n_tunak = max(1, int(round(mse_halus.size * float(fraksi_tunak))))
    level_awal = float(np.mean(mse_halus[:n_awal]))
    level_tunak = float(np.mean(mse_halus[-n_tunak:]))

    if not np.isfinite(level_awal) or not np.isfinite(level_tunak):
        return float("inf")

    penurunan = level_awal - level_tunak
    # filter statis nggak adaptasi: jangan anggap efek tepi kecil sebagai konvergensi
    if level_tunak >= level_awal or penurunan <= 0.05 * max(abs(level_awal), EPS):
        return float("inf")

    target = level_awal - float(fraksi_target) * (level_awal - level_tunak)
    hold_samples = max(1, int(np.ceil(fs * hold_ms / 1000.0)))
    below = mse_halus <= target
    edges = np.diff(np.r_[False, below, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    sustained = starts[ends - starts >= hold_samples]
    if sustained.size == 0:
        return float("inf")

    # End of the first confirmed interval, mapped to original sample time.
    idx_sampel = int(sustained[0]) + hold_samples - 1 + jendela - 1
    return float(1000.0 * idx_sampel / float(fs))


def hitung_kualitas_suara(
    s: np.ndarray,
    e: np.ndarray,
    fs: int = FS,
) -> dict[str, float]:
    """STOI dan Log-Spectral Distance (LSD) antara ucapan bersih dan residual."""
    sinyal_s, sinyal_e = samakan_panjang_sinyal(ratakan_float64(s), ratakan_float64(e))
    if sinyal_s.size < 32 or float(np.sum(sinyal_s**2)) <= EPS:
        return {"stoi": float("nan"), "lsd_db": float("nan")}

    nilai_stoi = float("nan")
    try:
        from pystoi import stoi as pystoi_stoi

        nilai_stoi = float(pystoi_stoi(sinyal_s, sinyal_e, int(fs), extended=False))
    except Exception:  # pragma: no cover - kalau dependensi opsional bermasalah
        nilai_stoi = float("nan")

    # LSD dari magnitudo STFT ucapan bersih vs residual
    nperseg = int(min(512, max(32, sinyal_s.size // 8)))
    noverlap = int(nperseg * 3 // 4)
    _, _, spektrum_s = signal.stft(sinyal_s, fs=fs, nperseg=nperseg, noverlap=noverlap)
    _, _, spektrum_e = signal.stft(sinyal_e, fs=fs, nperseg=nperseg, noverlap=noverlap)

    mag_s = np.abs(spektrum_s)
    mag_e = np.abs(spektrum_e)
    batas_magnitudo = max(float(np.max(mag_s)) * 1e-6, EPS)
    mask_aktif = mag_s > batas_magnitudo

    if not np.any(mask_aktif):
        return {"stoi": nilai_stoi, "lsd_db": float("nan")}

    rasio_log = 20.0 * np.log10(
        np.maximum(mag_s[mask_aktif], batas_magnitudo) / np.maximum(mag_e[mask_aktif], batas_magnitudo)
    )
    lsd_db = float(np.sqrt(np.mean(rasio_log**2)))
    return {"stoi": nilai_stoi, "lsd_db": lsd_db}


def urai_meta_json(raw: Any) -> dict[str, Any]:
    """Uraikan kolom ``meta`` JSON dari paket skenario; balikin {} kalau gagal."""
    try:
        teks = np.asarray(raw).item() if np.asarray(raw).ndim == 0 else str(raw)
        terurai = json.loads(teks)
        return terurai if isinstance(terurai, dict) else {}
    except Exception:
        return {}


def evaluasi_hasil_anc(hasil: dict[str, Any], skenario: dict[str, Any]) -> dict[str, Any]:
    """Gabungkan semua metrik jadi satu baris datar yang siap masuk DataFrame."""
    sinyal_d = ratakan_float64(skenario["d"])
    sinyal_e = ratakan_float64(hasil["e"])
    fs = int(np.asarray(skenario.get("fs", FS)).item())

    raw_s = skenario.get("s")
    sinyal_s = None if raw_s is None else ratakan_float64(raw_s)
    ada_ucapan = sinyal_s is not None and float(np.sum(sinyal_s**2)) > EPS

    meta = urai_meta_json(skenario.get("meta", "{}"))

    pita = hitung_redaman_psd_pita(
        sinyal_d, sinyal_e, fs=fs, s=sinyal_s if ada_ucapan else None
    )
    kualitas = (
        hitung_kualitas_suara(sinyal_s, sinyal_e, fs=fs)
        if ada_ucapan
        else {"stoi": float("nan"), "lsd_db": float("nan")}
    )

    mse = ratakan_float64(hasil.get("mse_inst", np.array([], dtype=np.float64)))
    mse_valid = mse[np.isfinite(mse)]
    n_ekor = max(1, int(round(mse_valid.size * 0.10))) if mse_valid.size else 0
    mse_akhir = float(np.mean(mse_valid[-n_ekor:])) if n_ekor else float("nan")

    # filter statis riwayat norma bobotnya konstan -> berarti bukan algoritma adaptif
    bobot = ratakan_float64(hasil.get("w_norm_hist", np.array([], dtype=np.float64)))
    adaptif = bool(
        bobot.size > 1
        and np.all(np.isfinite(bobot))
        and float(np.ptp(bobot)) > 1e-12 * max(float(np.max(np.abs(bobot))), EPS)
    )
    t90_ms = hitung_waktu_konvergensi_ms(mse, fs=fs) if adaptif else float("inf")

    baris: dict[str, Any] = {
        "scenario": meta.get("scenario", str(skenario.get("name", "unknown"))),
        "method": str(hasil.get("name", "unknown")),
        "runtime_sec": float(hasil.get("runtime_sec", float("nan"))),
        "diverged": bool(hasil.get("diverged", False)),
        "noise_attenuation_db": hitung_redaman(
            sinyal_d, sinyal_e, sinyal_s if ada_ucapan else None
        ),
        "delta_snr_db": hitung_delta_snr(sinyal_s, sinyal_d, sinyal_e) if ada_ucapan else float("nan"),
        "t90_ms": t90_ms,
        "stoi": kualitas["stoi"],
        "lsd_db": kualitas["lsd_db"],
        "final_mse_db": float(10.0 * np.log10(mse_akhir + EPS))
        if np.isfinite(mse_akhir)
        else float("nan"),
        "snr_in_db": meta.get("snr_in_db"),
        "source_type": meta.get("source_type"),
    }
    baris.update(pita)
    return baris


def evaluasi_banyak_hasil(
    daftar_hasil: list[dict[str, Any]], skenario: dict[str, Any]
) -> list[dict[str, Any]]:
    """Evaluasi beberapa hasil algoritma sekaligus pada satu skenario."""
    return [evaluasi_hasil_anc(hasil, skenario) for hasil in daftar_hasil]


# Alias kompatibilitas mundur untuk nama Inggris lama (notebook/dokumen lama)
calc_noise_attenuation = hitung_redaman
calc_delta_snr = hitung_delta_snr
calc_bandwise_psd_attenuation = hitung_redaman_psd_pita
calc_convergence_time_ms = hitung_waktu_konvergensi_ms
calc_speech_quality = hitung_kualitas_suara
