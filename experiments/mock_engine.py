"""Mesin ANC tiruan (mock) yang hasilnya deterministik dan ngikut Kontrak 3.

Dipakai biar metrik, grafik, dan aplikasi Streamlit bisa dikerjakan sejak Hari 1
tanpa nunggu algoritma asli Anggota 2 atau skenario Anggota 1 siap. Bentuk
keluarannya sama persis: sembilan kunci dict sesuai Kontrak 3.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np


def siapkan_sinyal(nilai: np.ndarray | None, jumlah_sampel: int) -> np.ndarray:
    """Bikin masukan jadi vektor float64 1D dengan panjang pas ``jumlah_sampel``."""
    if nilai is None:
        return np.zeros(jumlah_sampel, dtype=np.float64)

    arr = np.asarray(nilai, dtype=np.float64).ravel()
    if arr.size == jumlah_sampel:
        return arr
    if arr.size > jumlah_sampel:
        return arr[:jumlah_sampel]
    # kalau lebih pendek, tambahin nol di belakang
    return np.pad(arr, (0, jumlah_sampel - arr.size), mode="constant", constant_values=0.0)


def jalankan_mesin_tiruan(
    x: np.ndarray,
    d: np.ndarray,
    h_s: np.ndarray | None = None,
    h_s_hat: np.ndarray | None = None,
    M: int = 64,
    seed: int = 0,
    diverged: bool = False,
    name: str = "Mock-ANC",
    **params: Any,
) -> dict[str, Any]:
    """Jalankan ANC palsu yang residualnya meluruh halus kayak filter beneran konvergen.

    Awalnya ``e`` sama dengan ``d`` lalu turun ke ~10% amplitudo. Set
    ``diverged=True`` buat meniru guard divergensi yang berhenti di tengah:
    sisa sampel setelah titik henti berisi NaN.
    """
    # lintasan sekunder & params tambahan nggak dipakai di mesin tiruan ini
    del h_s, h_s_hat, params

    mulai = time.perf_counter()
    sinyal_d = np.asarray(d, dtype=np.float64).ravel()
    if sinyal_d.size == 0:
        raise ValueError("d minimal harus punya satu sampel")

    jumlah = sinyal_d.size
    sinyal_x = siapkan_sinyal(x, jumlah)
    _ = sinyal_x  # cuma supaya tanda tangan fungsinya sama dengan mesin asli

    jumlah_tap = int(M)
    if jumlah_tap <= 0:
        raise ValueError("M harus bilangan bulat positif")

    rng = np.random.default_rng(int(seed))
    t = np.arange(jumlah, dtype=np.float64) / max(jumlah - 1, 1)

    # selubung eksponensial: 1.0 di awal, turun ke ~0.1 seiring adaptasi
    selubung = 0.1 + 0.9 * np.exp(-4.0 * t)
    rms_d = float(np.sqrt(np.mean(sinyal_d**2))) or 1.0
    tekstur = rng.standard_normal(jumlah)

    # residual = d yang meluruh + sedikit derau biar keliatan alami
    e = selubung * sinyal_d + 0.01 * selubung * rms_d * tekstur
    y_sec = sinyal_d - e       # anti-noise setelah lintasan sekunder (tiruan ideal)
    y = y_sec.copy()          # anti-noise sebelum lintasan sekunder

    w_akhir = 0.01 * rng.standard_normal(jumlah_tap)
    riwayat_norma_w = np.linalg.norm(w_akhir) * selubung
    mse_sesaat = e**2

    if diverged:
        # guard berhenti di tengah: sisa sampel kita isi NaN biar ketahuan divergen
        henti = jumlah // 2
        e = e.copy()
        y = y.copy()
        y_sec = y_sec.copy()
        mse_sesaat = mse_sesaat.copy()
        riwayat_norma_w = riwayat_norma_w.copy()

        e[henti:] = np.nan
        y[henti:] = np.nan
        y_sec[henti:] = np.nan
        mse_sesaat[henti:] = np.nan
        riwayat_norma_w = riwayat_norma_w[:henti]

    return {
        "name": str(name),
        "e": np.asarray(e, dtype=np.float64),
        "y": np.asarray(y, dtype=np.float64),
        "y_sec": np.asarray(y_sec, dtype=np.float64),
        "w_final": np.asarray(w_akhir, dtype=np.float64),
        "w_norm_hist": np.asarray(riwayat_norma_w, dtype=np.float64),
        "mse_inst": np.asarray(mse_sesaat, dtype=np.float64),
        "runtime_sec": float(time.perf_counter() - mulai),
        "diverged": bool(diverged),
    }


def buat_hasil_tiruan(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Alias buat :func:`jalankan_mesin_tiruan`, enak dibaca di tes."""
    return jalankan_mesin_tiruan(*args, **kwargs)
