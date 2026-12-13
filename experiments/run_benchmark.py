"""Runner benchmark batch buat skenario ANC dan delapan metode perbandingan.

Hasilnya disimpan di ``results/``:

* ``benchmark_summary.csv`` — satu baris per skenario x metode, berisi semua metrik.
* ``figures/*.png`` — learning curve, PSD, spektrogram, waveform, heatmap 300 DPI.
* ``audio/*.wav`` — sampel before/after (di-ignore Git, bisa dibuat ulang).
* ``failure_mode_phase.csv`` / ``failure_mode_adc.csv`` — sapuan stress Pilar 3.

Jalankan ``python experiments/run_benchmark.py --help`` buat lihat argumen CLI.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.acoustic_paths import suntik_galat_fasa  # noqa: E402
from src.adc_simulator import kuantisasi_sinyal, simulasi_turunkan_laju  # noqa: E402
from src.adaptive_core import jalankan_fxlms, jalankan_lms, jalankan_nlms, jalankan_rls  # noqa: E402
from src.audio_loader import simpan_wav  # noqa: E402
from src.metrics import evaluasi_hasil_anc, hitung_redaman  # noqa: E402
from src.novel_anc import jalankan_fxlms_vss_robust, jalankan_fxlms_subband  # noqa: E402
from src.static_filters import jalankan_filter_statis  # noqa: E402
from src.visualizer import (  # noqa: E402
    gambar_degradasi_adc,
    gambar_galat_fasa,
    gambar_gelombang,
    gambar_heatmap_kegagalan,
    gambar_kurva_belajar,
    gambar_psd,
    gambar_spektrogram,
)
import matplotlib.pyplot as plt  # noqa: E402

RESULTS_DIR = config.RESULTS_DIR
FIGURES_DIR = RESULTS_DIR / "figures"
AUDIO_DIR = RESULTS_DIR / "audio"

# Registri metode -> (fungsi, parameter bawaan). Kunci dict params tetap Inggris
# karena dioperasikan sebagai **kwargs ke fungsi modul Anggota 1/2.
_REGISTRI_ALGORITMA: dict[str, tuple[Callable[..., dict[str, Any]], dict[str, Any]]] = {
    "Static-FIR-Bandstop": (
        jalankan_filter_statis,
        {
            "design": "fir", "filter_type": "bandstop", "cutoff": [100.0, 500.0],
            "numtaps": 129, "window": "hamming",
        },
    ),
    "Static-IIR-Bandstop": (
        jalankan_filter_statis,
        {
            "design": "iir", "iir_type": "butter", "filter_type": "bandstop",
            "cutoff": [100.0, 500.0], "order": 4,
        },
    ),
    "LMS": (jalankan_lms, {"M": 64, "mu": 0.01}),
    "NLMS": (jalankan_nlms, {"M": 64, "mu": 0.5}),
    "RLS": (jalankan_rls, {"M": 32, "forgetting_factor": 0.999}),
    "FxLMS": (jalankan_fxlms, {"M": 64, "mu": 5e-4}),
    "Subband-FxLMS": (jalankan_fxlms_subband, {}),
    "Robust-VSS-Leaky-FxLMS": (jalankan_fxlms_vss_robust, {}),
}

# Nama publik yang diimpor Streamlit dan tes.
REGISTRI_METODE = _REGISTRI_ALGORITMA
NAMA_METODE = tuple(_REGISTRI_ALGORITMA)


def muat_skenario(path: str | Path) -> dict[str, Any]:
    """Buka paket skenario Kontrak 2 (.npz) tanpa pickle dan uraikan metadatanya."""
    with np.load(path, allow_pickle=False) as data:
        kunci_hilang = [k for k in config.SCENARIO_REQUIRED_KEYS if k not in data.files]
        if kunci_hilang:
            raise KeyError(f"{path} kehilangan kunci Kontrak 2: {kunci_hilang}")
        skenario: dict[str, Any] = {k: data[k] for k in data.files}

    skenario["fs"] = int(np.asarray(skenario["fs"]).item())
    meta_raw = skenario.get("meta", "{}")
    try:
        skenario["meta_dict"] = json.loads(str(np.asarray(meta_raw).item()))
    except Exception:
        skenario["meta_dict"] = {}

    skenario["path"] = str(path)
    skenario["name"] = skenario["meta_dict"].get("scenario", Path(path).stem)
    return skenario


def cari_file_skenario(
    sertakan_primer: bool = False,
    sertakan_extended: bool = False,
    dir_data: str | Path | None = None,
) -> list[Path]:
    """Cari file skenario; bawaan nggak termasuk data primer dan extended."""
    root = Path(dir_data) if dir_data is not None else config.DATA_SCENARIOS_DIR
    paths = sorted(root.glob("*.npz"), key=lambda p: p.name)

    if sertakan_extended:
        paths += sorted(config.DATA_SCENARIOS_EXTENDED_DIR.glob("*.npz"), key=lambda p: p.name)

    if sertakan_primer:
        return paths

    terpilih: list[Path] = []
    for path in paths:
        try:
            tipe_sumber = muat_skenario(path)["meta_dict"].get("source_type", "")
        except Exception:
            tipe_sumber = ""
        if tipe_sumber != "primary":
            terpilih.append(path)
    return terpilih


def jalankan_satu(metode: str, skenario: dict[str, Any]) -> dict[str, Any]:
    """Jalankan satu metode terdaftar pada satu skenario, lalu rapikan namanya."""
    fn, params = _REGISTRI_ALGORITMA[metode]
    hasil = fn(
        skenario["x"],
        skenario["d"],
        skenario["h_s"],
        skenario["h_s_hat"],
        **params,
    )
    hasil["name"] = metode
    return hasil


def coba_jalankan(
    metode: str, skenario: dict[str, Any]
) -> tuple[dict[str, Any] | None, str | None]:
    """Jalankan metode tapi jangan sampai satu error menghentikan seluruh batch."""
    try:
        return jalankan_satu(metode, skenario), None
    except Exception as exc:  # pragma: no cover - isolasi kegagalan batch
        return None, f"{type(exc).__name__}: {exc}"


def jadikan_nama_aman_berkas(teks: str) -> str:
    """Ubah nama skenario/metode jadi aman buat nama file."""
    return re.sub(r"[^0-9A-Za-z_-]+", "_", teks.strip()).strip("_") or "scenario"


def bersihkan_untuk_audio(sinyal: np.ndarray) -> np.ndarray:
    """Bersihkan NaN/Inf dan batasi amplitudo ke [-1, 1] sebelum ditulis WAV."""
    arr = np.nan_to_num(np.asarray(sinyal, dtype=np.float64), nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(arr, -1.0, 1.0)


def simpan_audio_skenario(
    skenario: dict[str, Any],
    daftar_hasil: Sequence[dict[str, Any]],
    dir_audio: Path,
) -> None:
    """Tulis satu WAV before dan WAV after untuk tiap metode yang tidak divergen.

    Run yang divergen (atau memiliki sampel residual tidak finit) dilewati dan
    berkas ``__after.wav`` lama pada disk dihapus agar ekor NaN tidak tersamar
    menjadi keheningan.
    """
    dir_audio.mkdir(parents=True, exist_ok=True)
    slug_skenario = jadikan_nama_aman_berkas(str(skenario["name"]))
    fs = int(skenario["fs"])

    simpan_wav(dir_audio / f"{slug_skenario}__before.wav",
             bersihkan_untuk_audio(skenario["d"]), fs=fs)
    for hasil in daftar_hasil:
        slug_metode = jadikan_nama_aman_berkas(str(hasil["name"]))
        after_path = dir_audio / f"{slug_skenario}__{slug_metode}__after.wav"
        e_arr = np.asarray(hasil["e"], dtype=np.float64)
        if bool(hasil.get("diverged", False)) or not np.all(np.isfinite(e_arr)):
            after_path.unlink(missing_ok=True)
            continue
        simpan_wav(after_path, bersihkan_untuk_audio(e_arr), fs=fs)


simpan_audio = simpan_audio_skenario


def ambil_waktu_kejadian(skenario: dict[str, Any]) -> list[float]:
    """Ambil waktu transisi bising atau waktu klakson buat garis vertikal grafik."""
    meta = skenario.get("meta_dict", {})
    penanda: list[float] = []

    if "transition_time_sec" in meta:
        penanda.append(float(meta["transition_time_sec"]))
    for nilai in meta.get("burst_times_sec", []) or []:
        penanda.append(float(nilai))
    return penanda


def simpan_gambar_skenario(
    skenario: dict[str, Any],
    daftar_hasil: Sequence[dict[str, Any]],
    daftar_baris_metrik: Sequence[dict[str, Any]],
    dir_gambar: Path,
) -> None:
    """Simpan gambar-gambar kunci per skenario dengan resolusi 300 DPI."""
    dir_gambar.mkdir(parents=True, exist_ok=True)
    slug = jadikan_nama_aman_berkas(str(skenario["name"]))
    fs = int(skenario["fs"])
    d = skenario["d"]

    gambar_kurva_belajar(
        daftar_hasil, fs=fs, penanda=ambil_waktu_kejadian(skenario),
        judul=f"Learning Curves — {skenario['name']}",
        simpan_ke=dir_gambar / f"{slug}__learning_curves.png",
    )
    gambar_psd(
        d, daftar_hasil, fs=fs,
        judul=f"PSD Comparison — {skenario['name']}",
        simpan_ke=dir_gambar / f"{slug}__psd_comparison.png",
    )

    # dua metode terbaik berdasarkan redaman buat gambar waveform & spektrogram
    berperingkat = [
        baris for baris in daftar_baris_metrik
        if np.isfinite(baris.get("noise_attenuation_db", np.nan))
    ]
    berperingkat.sort(key=lambda baris: baris["noise_attenuation_db"], reverse=True)
    hasil_per_nama = {hasil["name"]: hasil for hasil in daftar_hasil}

    for baris in berperingkat[:2]:
        hasil = hasil_per_nama.get(baris["method"])
        if hasil is None:
            continue
        slug_metode = jadikan_nama_aman_berkas(baris["method"])
        gambar_gelombang(
            d, hasil["e"], fs=fs,
            judul=(f"Waveform — {skenario['name']} / {baris['method']} "
                   f"({baris['noise_attenuation_db']:.1f} dB)"),
            simpan_ke=dir_gambar / f"{slug}__{slug_metode}__waveform.png",
        )

    if berperingkat:
        terbaik = hasil_per_nama.get(berperingkat[0]["method"])
        if terbaik is not None:
            gambar_spektrogram(
                d, terbaik["e"], fs=fs,
                judul=f"Spectrogram — {skenario['name']} / {berperingkat[0]['method']}",
                simpan_ke=dir_gambar / f"{slug}__spectrogram.png",
            )
    plt.close("all")


def simpan_heatmap_agregat(df: pd.DataFrame, dir_gambar: Path) -> None:
    """Simpan heatmap redaman metode x skenario kalau datanya cukup."""
    if df.empty:
        return

    valid = df.copy()
    valid["noise_attenuation_db"] = pd.to_numeric(
        valid["noise_attenuation_db"], errors="coerce"
    )
    pivot = valid.pivot_table(
        index="method", columns="scenario",
        values="noise_attenuation_db", aggfunc="mean",
    )
    if pivot.empty:
        return

    dir_gambar.mkdir(parents=True, exist_ok=True)
    gambar_heatmap_kegagalan(
        pivot.to_numpy(dtype=np.float64),
        label_x=[str(k) for k in pivot.columns],
        label_y=[str(i) for i in pivot.index],
        judul="Noise Attenuation Across Scenarios (dB)",
        label_warna="Redaman (dB)",
        simpan_ke=dir_gambar / "aggregate_attenuation_heatmap.png",
    )
    plt.close("all")


def sweep_galat_fasa(skenario: dict[str, Any], nama_metode: Sequence[str]) -> pd.DataFrame:
    """Sapu galat fasa lintasan sekunder dan catat redaman tiap metode."""
    baris: list[dict[str, Any]] = [
        {
            "phase_deg": float(sudut),
            "method": metode,
            "attenuation_db": float("nan"),
            "diverged": True,
        }
        for sudut in config.PHASE_ERROR_ANGLES_DEG
        for metode in nama_metode
    ]

    s = np.asarray(skenario["s"], dtype=np.float64)
    ada_ucapan = float(np.sum(s**2)) > 1e-18

    for baris_sapuan in baris:
        h_hat = suntik_galat_fasa(skenario["h_s"], baris_sapuan["phase_deg"])
        fn, params = _REGISTRI_ALGORITMA[baris_sapuan["method"]]
        hasil = fn(skenario["x"], skenario["d"], skenario["h_s"], h_hat, **params)

        baris_sapuan["diverged"] = bool(hasil["diverged"])
        baris_sapuan["attenuation_db"] = hitung_redaman(
            skenario["d"], hasil["e"], s if ada_ucapan else None
        )

    return pd.DataFrame(baris)


def sweep_adc(skenario: dict[str, Any], metode: str | Sequence[str]) -> pd.DataFrame:
    """Sapu kedalaman bit ADC dan konfigurasi aliasing; catat SQNR dan redaman.

    Degradasi ADC (kuantisasi dan downsampling) hanya diterapkan pada referensi
    digital ``x[n]``, sementara gangguan fisik ``d[n]`` dipertahankan tetap agar
    selaras dengan konsol stress interaktif di aplikasi Streamlit.
    """
    metode_list = [metode] if isinstance(metode, str) else list(metode)
    baris: list[dict[str, Any]] = []
    fs = int(skenario["fs"])
    d_phys = np.asarray(skenario["d"], dtype=np.float64)
    s = np.asarray(skenario["s"], dtype=np.float64)
    ada_ucapan = float(np.sum(s**2)) > 1e-18

    kuant_cases = []
    for bit in config.ADC_BIT_DEPTHS:
        kuant = kuantisasi_sinyal(skenario["x"], bit, full_scale=config.PEAK_NORM)
        x_q = kuant["x_quantized"]
        kuant_cases.append((bit, kuant, x_q))

    ds_cases = []
    for fs_out in config.ADC_DOWNSAMPLE_TARGETS:
        for pakai_aa in (True, False):
            turun = simulasi_turunkan_laju(
                skenario["x"], fs_in=fs, fs_out=fs_out, use_antialiasing=pakai_aa
            )
            x_ds = turun["x_processed"]
            ds_cases.append((fs_out, pakai_aa, turun, x_ds))

    for m in metode_list:
        fn, params = _REGISTRI_ALGORITMA[m]

        # 1) kuantisasi seragam di beberapa kedalaman bit (gangguan fisik d tetap)
        for bit, kuant, x_q in kuant_cases:
            hasil = fn(x_q, d_phys, skenario["h_s"], skenario["h_s_hat"], **params)
            baris.append({
                "method": m,
                "condition": "quantization",
                "bit_depth": bit,
                "fs_out": fs,
                "anti_aliasing": True,
                "sqnr_measured_db": kuant["sqnr_measured_db"],
                "sqnr_theoretical_db": kuant["sqnr_theoretical_db"],
                "attenuation_db": hitung_redaman(d_phys, hasil["e"], s if ada_ucapan else None),
                "diverged": bool(hasil["diverged"]),
            })

        # 2) turunkan laju sampel dengan dan tanpa filter anti-aliasing (gangguan fisik d tetap)
        for fs_out, pakai_aa, turun, x_ds in ds_cases:
            hasil = fn(x_ds, d_phys, skenario["h_s"], skenario["h_s_hat"], **params)
            baris.append({
                "method": m,
                "condition": "downsampling",
                "bit_depth": 16,
                "fs_out": fs_out,
                "anti_aliasing": pakai_aa,
                "sqnr_measured_db": float("nan"),
                "sqnr_theoretical_db": float("nan"),
                "aliasing_ratio_db": turun["inband_aliasing_ratio_db"],
                "attenuation_db": hitung_redaman(d_phys, hasil["e"], s if ada_ucapan else None),
                "diverged": bool(hasil["diverged"]),
            })

    return pd.DataFrame(baris)


def diagnostik_kegagalan(
    skenario: dict[str, Any],
    dir_keluaran: str | Path = RESULTS_DIR,
    nama_metode: Sequence[str] = ("FxLMS", "Subband-FxLMS", "Robust-VSS-Leaky-FxLMS"),
    skenario_adc: dict[str, Any] | None = None,
    metode_adc: Sequence[str] = ("FxLMS", "Subband-FxLMS"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Jalankan sapuan stress Pilar 3 (fasa & ADC) dan simpan CSV + gambarnya."""
    output = Path(dir_keluaran)
    output.mkdir(parents=True, exist_ok=True)
    dir_gambar = output / "figures"

    df_fasa = sweep_galat_fasa(skenario, nama_metode)
    df_fasa.to_csv(output / "failure_mode_phase.csv", index=False)

    seri_fasa = {
        metode: df_fasa.loc[df_fasa["method"] == metode, "attenuation_db"].to_numpy()
        for metode in nama_metode
    }
    sudut = df_fasa.loc[df_fasa["method"] == nama_metode[0], "phase_deg"].to_numpy()
    gambar_galat_fasa(
        sudut, seri_fasa,
        judul=f"Phase Error Failure Mode — {skenario['name']}",
        simpan_ke=dir_gambar / "phase_failure_curve.png",
    )

    target_adc = skenario_adc if skenario_adc is not None else skenario
    metode_adc_list = [metode_adc] if isinstance(metode_adc, str) else list(metode_adc)
    df_adc = sweep_adc(target_adc, metode_adc_list)
    df_adc.to_csv(output / "failure_mode_adc.csv", index=False)

    primary_adc_method = metode_adc_list[0]
    adc_plot_targets = [(primary_adc_method, "adc_degradation.png")]
    if "Subband-FxLMS" in metode_adc_list:
        adc_plot_targets.append(("Subband-FxLMS", "adc_degradation_subband.png"))

    for adc_method, filename in adc_plot_targets:
        baris_kuant = df_adc[
            (df_adc["condition"] == "quantization") & (df_adc["method"] == adc_method)
        ].sort_values("bit_depth")
        gambar_degradasi_adc(
            baris_kuant["bit_depth"].to_numpy(),
            baris_kuant["sqnr_measured_db"].to_numpy(),
            baris_kuant["attenuation_db"].to_numpy(),
            judul=f"ADC Degradation — {target_adc['name']} / {adc_method}",
            simpan_ke=dir_gambar / filename,
        )
    plt.close("all")
    return df_fasa, df_adc


def jalankan_benchmark(
    path_skenario: Sequence[str | Path] | None = None,
    nama_metode: Sequence[str] | None = None,
    dir_keluaran: str | Path = RESULTS_DIR,
    simpan_gambar: bool = True,
    simpan_audio: bool = True,
    jalankan_failure: bool = True,
    sertakan_primer: bool = False,
    sertakan_extended: bool = False,
    progres: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Jalankan benchmark skenario x metode dan simpan semua artefak hasilnya."""
    output = Path(dir_keluaran)
    dir_gambar = output / "figures"
    dir_audio = output / "audio"
    output.mkdir(parents=True, exist_ok=True)

    paths = list(path_skenario) if path_skenario else cari_file_skenario(
        sertakan_primer=sertakan_primer, sertakan_extended=sertakan_extended
    )
    metode_list = list(nama_metode) if nama_metode else list(_REGISTRI_ALGORITMA)

    tidak_dikenal = [m for m in metode_list if m not in _REGISTRI_ALGORITMA]
    if tidak_dikenal:
        raise KeyError(
            f"Metode tidak dikenal: {tidak_dikenal}. Pilihan: {list(_REGISTRI_ALGORITMA)}"
        )
    if not paths:
        raise FileNotFoundError("Tidak ada skenario .npz yang ditemukan untuk benchmark")

    rows: list[dict[str, Any]] = []

    for path in paths:
        skenario = muat_skenario(path)
        if progres:
            progres(f"[benchmark] skenario: {skenario['name']}")

        daftar_hasil: list[dict[str, Any]] = []
        daftar_baris: list[dict[str, Any]] = []

        for metode in metode_list:
            hasil, error = coba_jalankan(metode, skenario)
            if hasil is None:
                rows.append({
                    "scenario": skenario["name"],
                    "method": metode,
                    "error": error,
                    "diverged": True,
                })
                if progres:
                    progres(f"  - {metode}: ERROR {error}")
                continue

            daftar_hasil.append(hasil)
            baris = evaluasi_hasil_anc(hasil, skenario)
            baris["error"] = None
            rows.append(baris)
            daftar_baris.append(baris)

            if progres:
                progres(f"  - {metode}: {baris['noise_attenuation_db']:.2f} dB, "
                        f"{baris['runtime_sec']:.2f} dtk")

        if simpan_audio and daftar_hasil:
            simpan_audio_skenario(skenario, daftar_hasil, dir_audio)
        if simpan_gambar and daftar_hasil:
            simpan_gambar_skenario(skenario, daftar_hasil, daftar_baris, dir_gambar)

    df = pd.DataFrame(rows)
    kolom_utama = [
        "scenario", "method", "noise_attenuation_db", "delta_snr_db",
        "atten_low_db", "atten_mid_db", "atten_high_db", "t90_ms",
        "stoi", "lsd_db", "final_mse_db", "snr_in_db", "source_type",
        "runtime_sec", "diverged", "valid_samples", "total_samples",
        "valid_duration_sec", "error",
    ]
    terurut = [k for k in kolom_utama if k in df.columns]
    terurut += [k for k in df.columns if k not in terurut]
    df = df[terurut]
    df.to_csv(output / "benchmark_summary.csv", index=False)

    if simpan_gambar:
        simpan_heatmap_agregat(df, dir_gambar)

    if jalankan_failure:
        # paket dasar S4 buat sweep fasa dan S5 buat stress ADC; kalau nggak ada, pakai fallback
        path_failure = next((p for p in paths if "S4" in Path(p).name), paths[0])
        path_adc = next((p for p in paths if "S5" in Path(p).name), path_failure)
        skenario_failure = muat_skenario(path_failure)
        skenario_adc = skenario_failure if path_adc == path_failure else muat_skenario(path_adc)
        if progres:
            progres(
                f"[benchmark] diagnostik failure-mode: fasa={skenario_failure['name']}, "
                f"adc={skenario_adc['name']}"
            )
        diagnostik_kegagalan(
            skenario_failure,
            dir_keluaran=output,
            skenario_adc=skenario_adc,
        )

    return df


def baca_argumen(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Definisikan dan uraikan argumen baris perintah."""
    parser = argparse.ArgumentParser(description="Jalankan seluruh benchmark ANC.")
    parser.add_argument("--scenarios", nargs="*", default=None, help="Nama/pola skenario yang dijalankan.")
    parser.add_argument("--methods", nargs="*", default=None, help="Metode yang dijalankan.")
    parser.add_argument("--include-primary", action="store_true", help="Sertakan skenario primer P1.")
    parser.add_argument("--include-extended", action="store_true", help="Sertakan skenario extended.")
    parser.add_argument("--output-dir", default=str(RESULTS_DIR), help="Direktori keluaran.")
    parser.add_argument("--no-figures", action="store_true", help="Lewati pembuatan PNG.")
    parser.add_argument("--no-audio", action="store_true", help="Lewati pembuatan WAV.")
    parser.add_argument("--no-failure", action="store_true", help="Lewati diagnostik fasa/ADC.")
    return parser.parse_args(argv)


def pilih_skenario(
    pola: Sequence[str] | None,
    sertakan_primer: bool,
    sertakan_extended: bool,
) -> list[Path]:
    """Pilih path skenario berdasarkan pola nama; tanpa pola berarti semua."""
    paths = cari_file_skenario(
        sertakan_primer=sertakan_primer, sertakan_extended=sertakan_extended
    )
    if not pola:
        return paths

    terpilih: list[Path] = []
    for p in pola:
        cocok = [path for path in paths if p in path.name or path.match(p)]
        for path in cocok:
            if path not in terpilih:
                terpilih.append(path)
    return terpilih


def main(argv: Sequence[str] | None = None) -> int:
    """Titik masuk CLI."""
    args = baca_argumen(argv)
    paths = pilih_skenario(args.scenarios, args.include_primary, args.include_extended)
    if not paths:
        print("[benchmark] Tidak ada skenario yang cocok.", file=sys.stderr)
        return 1

    df = jalankan_benchmark(
        paths,
        args.methods,
        dir_keluaran=args.output_dir,
        simpan_gambar=not args.no_figures,
        simpan_audio=not args.no_audio,
        jalankan_failure=not args.no_failure,
        sertakan_primer=args.include_primary,
        sertakan_extended=args.include_extended,
        progres=print,
    )
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
