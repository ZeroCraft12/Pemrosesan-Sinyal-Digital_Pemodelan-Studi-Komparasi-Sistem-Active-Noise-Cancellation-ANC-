"""Fungsi gambar-gambar buat laporan, benchmark, dan Streamlit.

Tiap fungsi balikin ``matplotlib.figure.Figure`` dan bisa sekalian nyimpan PNG
300 DPI kalau ``simpan_ke`` diisi. Temanya diseragamkan biar grafik langsung
pantas dipakai di laporan maupun di aplikasi.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # backend non-GUI: aman buat CI, server, dan Streamlit

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from config import FS

WARNA = {
    "sebelum": "#6b7280",
    "sesudah": "#0f766e",
    "aksen": "#b45309",
    "seri": [
        "#0f766e", "#b91c1c", "#1d4ed8", "#7c3aed",
        "#db2777", "#ca8a04", "#0891b2", "#4b5563",
    ],
}
GAYA_FONT = {
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
}

plt.rcParams.update(GAYA_FONT)


def simpan_gambar(fig: plt.Figure, simpan_ke: str | Path | None, dpi: int = 300) -> plt.Figure:
    """Rapikan layout dan simpan gambar ke file kalau path-nya ada."""
    if simpan_ke is not None:
        path = Path(simpan_ke)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return fig


def ambil_sampel_valid(sinyal: np.ndarray) -> np.ndarray:
    """Ambil bagian awal sinyal sampai NaN/Inf pertama (sisanya dibuang)."""
    arr = np.asarray(sinyal, dtype=np.float64).ravel()
    mask_valid = np.isfinite(arr)
    if np.all(mask_valid):
        return arr
    pertama_buruk = int(np.argmin(mask_valid))
    return arr[:pertama_buruk]


def sumbu_waktu(jumlah_sampel: int, fs: int) -> np.ndarray:
    """Bikin sumbu waktu (detik) buat sejumlah sampel pada laju ``fs``."""
    return np.arange(jumlah_sampel, dtype=np.float64) / float(fs)


def gambar_gelombang(
    d: np.ndarray,
    e: np.ndarray,
    fs: int = FS,
    judul: str = "Waveform Before vs After ANC",
    simpan_ke: str | Path | None = None,
) -> plt.Figure:
    """Tumpuk gelombang sinyal awal (d) dan residual setelah ANC (e)."""
    sinyal_d, sinyal_e = ambil_sampel_valid(d), ambil_sampel_valid(e)
    n = min(sinyal_d.size, sinyal_e.size)
    t = sumbu_waktu(n, fs)

    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(t, sinyal_d[:n], color=WARNA["sebelum"], lw=0.7, alpha=0.75, label="Before (d)")
    ax.plot(t, sinyal_e[:n], color=WARNA["sesudah"], lw=0.7, alpha=0.9, label="After (e)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(judul)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return simpan_gambar(fig, simpan_ke)


def gambar_psd(
    d: np.ndarray,
    daftar_hasil: Sequence[dict[str, Any]],
    fs: int = FS,
    judul: str = "Welch PSD Comparison",
    simpan_ke: str | Path | None = None,
) -> plt.Figure:
    """Plot PSD Welch (dB/Hz) sinyal awal dan tiap metode."""
    fig, ax = plt.subplots(figsize=(9, 4.4))
    sinyal_d = ambil_sampel_valid(d)
    nperseg = int(min(4096, max(256, sinyal_d.size // 4)))
    frek_d, psd_d = signal.welch(sinyal_d, fs=fs, nperseg=nperseg, scaling="density")
    ax.semilogx(frek_d, 10.0 * np.log10(psd_d + 1e-18),
                color=WARNA["sebelum"], lw=1.2, label="Before (d)")

    for idx, hasil in enumerate(daftar_hasil):
        sinyal_e = ambil_sampel_valid(hasil["e"])
        n = min(sinyal_d.size, sinyal_e.size)
        if n < 8:
            continue
        nperseg = int(min(4096, max(256, n // 4)))
        frek, psd = signal.welch(sinyal_e[:n], fs=fs, nperseg=nperseg, scaling="density")
        ax.semilogx(
            frek, 10.0 * np.log10(psd + 1e-18),
            color=WARNA["seri"][idx % len(WARNA["seri"])],
            lw=1.0, alpha=0.9, label=str(hasil.get("name", f"metode {idx + 1}")),
        )

    ax.set_xlim(20, fs / 2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (dB/Hz)")
    ax.set_title(judul)
    ax.grid(True, which="both", alpha=0.2)
    ax.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    return simpan_gambar(fig, simpan_ke)


def gambar_spektrogram(
    d: np.ndarray,
    e: np.ndarray,
    fs: int = FS,
    judul: str = "Spectrogram Before vs After",
    simpan_ke: str | Path | None = None,
) -> plt.Figure:
    """Spektrogram STFT sinyal awal dan residual dengan skala dB dan colormap bersama."""
    sinyal_d, sinyal_e = ambil_sampel_valid(d), ambil_sampel_valid(e)
    n = min(sinyal_d.size, sinyal_e.size)

    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, sharey=True)
    nperseg = int(min(n, min(512, max(64, n // 16)))) if n > 0 else 64
    noverlap = int(min(nperseg - 1, nperseg * 3 // 4)) if nperseg > 1 else 0

    frek_d, waktu_d, sxx_d = signal.spectrogram(
        sinyal_d[:n], fs=fs, nperseg=nperseg, noverlap=noverlap
    )
    frek_e, waktu_e, sxx_e = signal.spectrogram(
        sinyal_e[:n], fs=fs, nperseg=nperseg, noverlap=noverlap
    )
    db_d = 10.0 * np.log10(np.maximum(sxx_d, 0.0) + 1e-18)
    db_e = 10.0 * np.log10(np.maximum(sxx_e, 0.0) + 1e-18)

    # pakai batas dB bersama supaya perubahan energi Before vs After bisa dibanding langsung
    gabungan = np.concatenate([db_d.ravel(), db_e.ravel()])
    nilai_valid = gabungan[np.isfinite(gabungan)]
    if nilai_valid.size > 0:
        vmax = float(np.percentile(nilai_valid, 99.5))
        vmin = max(vmax - 80.0, float(np.percentile(nilai_valid, 2.0)))
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            vmin, vmax = -120.0, 0.0
    else:
        vmin, vmax = -120.0, 0.0

    peta_warna = "magma"
    konfigurasi = (
        (axes[0], waktu_d, frek_d, db_d, "Before (d)"),
        (axes[1], waktu_e, frek_e, db_e, "After (e)"),
    )
    for ax, waktu, frek, sxx_db, label in konfigurasi:
        mesh = ax.pcolormesh(
            waktu,
            frek,
            sxx_db,
            shading="auto",
            cmap=peta_warna,
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title(label)
        fig.colorbar(mesh, ax=ax, pad=0.01, label="dB")

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(judul, y=0.99)
    fig.tight_layout()
    return simpan_gambar(fig, simpan_ke)


def gambar_kurva_belajar(
    daftar_hasil: Sequence[dict[str, Any]],
    fs: int = FS,
    penanda: Sequence[float] | None = None,
    judul: str = "Learning Curves",
    simpan_ke: str | Path | None = None,
    halus_sampel: int = 64,
) -> plt.Figure:
    """Kurva MSE (dB) yang dihaluskan vs waktu buat beberapa metode."""
    fig, ax = plt.subplots(figsize=(9, 4.4))

    for idx, hasil in enumerate(daftar_hasil):
        mse = ambil_sampel_valid(np.asarray(hasil["mse_inst"], dtype=np.float64))
        if mse.size == 0:
            continue

        if halus_sampel > 1 and mse.size > halus_sampel:
            kernel = np.ones(halus_sampel, dtype=np.float64) / halus_sampel
            halus = np.convolve(mse, kernel, mode="valid")
            offset = halus_sampel // 2
        else:
            halus, offset = mse, 0

        t = np.arange(halus.size, dtype=np.float64) / float(fs) + offset / float(fs)
        ax.plot(t, 10.0 * np.log10(halus + 1e-18),
                color=WARNA["seri"][idx % len(WARNA["seri"])],
                lw=1.2, label=str(hasil.get("name", f"metode {idx + 1}")))

    # garis vertikal buat nandain transisi bising atau waktu klakson/impuls
    if penanda:
        for t_penanda in penanda:
            ax.axvline(float(t_penanda), color=WARNA["aksen"], ls="--", lw=0.8, alpha=0.7)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("MSE (dB)")
    ax.set_title(judul)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    return simpan_gambar(fig, simpan_ke)


def gambar_pole_zero(
    zeros: np.ndarray,
    poles: np.ndarray,
    judul: str = "Pole-Zero Diagram",
    simpan_ke: str | Path | None = None,
) -> plt.Figure:
    """Diagram pole-zero di bidang z plus lingkaran satuan |z|=1."""
    z = np.asarray(zeros, dtype=np.complex128).ravel()
    p = np.asarray(poles, dtype=np.complex128).ravel()

    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    theta = np.linspace(0.0, 2.0 * np.pi, 512)
    ax.plot(np.cos(theta), np.sin(theta), color="#9ca3af", lw=1.0, ls="--", label="|z| = 1")

    if z.size:
        ax.scatter(z.real, z.imag, marker="o", s=42, facecolors="none",
                   edgecolors="#1d4ed8", linewidths=1.4, label="Zeros")
    if p.size:
        ax.scatter(p.real, p.imag, marker="x", s=52, color="#b91c1c",
                   linewidths=1.6, label="Poles")

    ax.axhline(0.0, color="#d1d5db", lw=0.8)
    ax.axvline(0.0, color="#d1d5db", lw=0.8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Real")
    ax.set_ylabel("Imaginary")
    ax.set_title(judul)
    ax.grid(True, alpha=0.2)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return simpan_gambar(fig, simpan_ke)


def gambar_galat_fasa(
    daftar_sudut: Sequence[float],
    daftar_redaman: Sequence[float] | dict[str, Sequence[float]],
    judul: str = "Phase Error Failure Mode",
    simpan_ke: str | Path | None = None,
) -> plt.Figure:
    """Kurva redaman vs galat fasa lintasan sekunder; bisa beberapa metode sekaligus."""
    sudut = np.asarray(daftar_sudut, dtype=np.float64)
    seri = daftar_redaman if isinstance(daftar_redaman, dict) else {"Redaman": daftar_redaman}

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for idx, (label, nilai) in enumerate(seri.items()):
        redaman = np.asarray(nilai, dtype=np.float64)
        ax.plot(sudut[: redaman.size], redaman, marker="o",
                color=WARNA["seri"][idx % len(WARNA["seri"])],
                lw=1.6, ms=5, label=str(label))

    ax.axhline(0.0, color=WARNA["aksen"], ls="--", lw=0.9)
    ax.set_xlabel("Phase error Δφ (degree)")
    ax.set_ylabel("Noise attenuation (dB)")
    ax.set_title(judul)
    ax.grid(True, alpha=0.25)
    if len(seri) > 1:
        ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    return simpan_gambar(fig, simpan_ke)


def gambar_degradasi_adc(
    daftar_bit: Sequence[int],
    daftar_sqnr: Sequence[float],
    daftar_redaman: Sequence[float],
    judul: str = "ADC Degradation Stress Test",
    simpan_ke: str | Path | None = None,
) -> plt.Figure:
    """SQNR terukur dan redaman ANC vs kedalaman bit ADC (sumbu ganda)."""
    bit = np.asarray(list(daftar_bit), dtype=np.float64)
    sqnr = np.asarray(list(daftar_sqnr), dtype=np.float64)
    redaman = np.asarray(list(daftar_redaman), dtype=np.float64)

    urut = np.argsort(bit)
    bit, sqnr, redaman = bit[urut], sqnr[urut], redaman[urut]

    fig, ax1 = plt.subplots(figsize=(7.8, 4.2))
    ax1.plot(bit, sqnr, marker="s", color="#1d4ed8", lw=1.5, label="SQNR terukur")
    ax1.plot(bit, 6.02 * bit + 1.76, ls="--", color="#93c5fd", lw=1.0, label="SQNR teori")
    ax1.set_xlabel("Kedalaman bit ADC (bit)")
    ax1.set_ylabel("SQNR (dB)", color="#1d4ed8")
    ax1.tick_params(axis="y", labelcolor="#1d4ed8")
    ax1.grid(True, alpha=0.2)

    ax2 = ax1.twinx()
    ax2.plot(bit, redaman, marker="o", color=WARNA["aksen"], lw=1.5, label="Redaman ANC")
    ax2.set_ylabel("Redaman (dB)", color=WARNA["aksen"])
    ax2.tick_params(axis="y", labelcolor=WARNA["aksen"])

    g1, l1 = ax1.get_legend_handles_labels()
    g2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(g1 + g2, l1 + l2, loc="lower right", fontsize=8)
    ax1.set_title(judul)
    fig.tight_layout()
    return simpan_gambar(fig, simpan_ke)


def gambar_heatmap_kegagalan(
    matriks: np.ndarray,
    label_x: Sequence[str],
    label_y: Sequence[str],
    judul: str = "Failure Mode Heatmap",
    label_warna: str = "Redaman (dB)",
    simpan_ke: str | Path | None = None,
) -> plt.Figure:
    """Heatmap berlabel, misalnya grid redaman metode vs skenario."""
    data = np.asarray(matriks, dtype=np.float64)
    fig, ax = plt.subplots(
        figsize=(max(6.0, 1.1 * len(label_x) + 3.0), max(4.0, 0.6 * len(label_y) + 2.0))
    )

    vmax = np.nanmax(np.abs(data)) if np.any(np.isfinite(data)) else 1.0
    gambar = ax.imshow(data, aspect="auto", cmap="RdYlGn", vmin=-vmax, vmax=vmax)

    ax.set_xticks(np.arange(len(label_x)), labels=list(label_x), rotation=30, ha="right")
    ax.set_yticks(np.arange(len(label_y)), labels=list(label_y))

    for baris in range(data.shape[0]):
        for kolom in range(data.shape[1]):
            nilai = data[baris, kolom]
            if np.isfinite(nilai):
                ax.text(kolom, baris, f"{nilai:.1f}", ha="center", va="center",
                        fontsize=8, color="#111827")

    ax.set_title(judul)
    fig.colorbar(gambar, ax=ax, label=label_warna)
    fig.tight_layout()
    return simpan_gambar(fig, simpan_ke)


def gambar_respons_filter(
    b: np.ndarray,
    a: np.ndarray,
    fs: int = FS,
    judul: str = "Filter Response",
    simpan_ke: str | Path | None = None,
) -> plt.Figure:
    """Plot magnitudo, fasa, dan group delay filter FIR/IIR."""
    from src.static_filters import analisis_filter

    analisis = analisis_filter(b, a, fs=fs)
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.2), sharex=True)

    axes[0].plot(analisis["freqs"], analisis["mag_db"], color=WARNA["sesudah"], lw=1.3)
    axes[0].axhline(-3.0, color=WARNA["aksen"], ls="--", lw=0.8)
    axes[0].set_ylabel("Magnitude (dB)")
    axes[0].set_ylim(bottom=max(-120.0, float(np.min(analisis["mag_db"])) - 5.0))

    axes[1].plot(analisis["freqs"], analisis["phase_rad"], color="#1d4ed8", lw=1.2)
    axes[1].set_ylabel("Phase (rad)")

    axes[2].plot(analisis["group_delay_freqs"], analisis["group_delay"],
                 color=WARNA["aksen"], lw=1.2)
    axes[2].set_ylabel("Group delay (sample)")
    axes[2].set_xlabel("Frequency (Hz)")

    for ax in axes:
        ax.grid(True, alpha=0.25)
    axes[0].set_title(judul)
    fig.tight_layout()
    return simpan_gambar(fig, simpan_ke)


def rancang_filter_bank_3pita(
    fs: int = FS,
    numtaps: int = 129,
    low_cut: float = 500.0,
    high_cut: float = 2000.0,
    window: str = "blackman",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Balikin tiga pita FIR komplementer (low, mid, high) buat Subband-FxLMS."""
    taps = int(numtaps)
    if taps % 2 == 0:
        taps += 1

    h_low = signal.firwin(taps, low_cut, fs=fs, window=window)
    h_lp_high = signal.firwin(taps, high_cut, fs=fs, window=window)
    h_mid = h_lp_high - h_low

    # pita high = komplemen dari lowpass tinggi, jadi rekonstruksinya mulus
    delta = np.zeros(taps, dtype=np.float64)
    delta[taps // 2] = 1.0
    h_high = delta - h_lp_high
    return h_low, h_mid, h_high


def gambar_filter_bank_3pita(
    fs: int = FS,
    numtaps: int = 129,
    low_cut: float = 500.0,
    high_cut: float = 2000.0,
    simpan_ke: str | Path | None = None,
) -> plt.Figure:
    """Plot respons tiga pita filter bank plus penjumlahan H1+H2+H3."""
    pita = rancang_filter_bank_3pita(fs=fs, numtaps=numtaps, low_cut=low_cut, high_cut=high_cut)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    total = np.zeros(2048, dtype=np.complex128)
    label_pita = ("Low band", "Mid band", "High band")

    for idx, (h, label) in enumerate(zip(pita, label_pita)):
        frek, resp = signal.freqz(h, worN=2048, fs=fs)
        total += resp
        ax.plot(frek, 20.0 * np.log10(np.abs(resp) + 1e-12), lw=1.2,
                color=WARNA["seri"][idx], label=label)

    ax.plot(frek, 20.0 * np.log10(np.abs(total) + 1e-12), color="#111827",
            lw=1.0, ls="--", label="Sum H1+H2+H3")
    ax.set_xlim(0, fs / 2)
    ax.set_ylim(-80, 8)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title("3-Band Analysis Filter Bank")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", ncol=2, fontsize=8)
    fig.tight_layout()
    return simpan_gambar(fig, simpan_ke)
