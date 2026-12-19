# Results Card (`results/`)

Folder ini menyimpan tabel metrik benchmark, hasil uji mode kegagalan (galat fasa dan degradasi ADC), grafik laporan 300 DPI, serta sampel audio *before-after* hasil eksekusi `experiments/run_benchmark.py`.

## Ringkasan Berkas & Status Git

| Path | Status Git | Jumlah / Dimensi | Ukuran | Keterangan |
| :--- | :---: | :---: | :---: | :--- |
| `benchmark_summary.csv` | Tracked | 136 baris x 19 kolom | 30,359 B | Evaluasi 17 skenario x 8 metode |
| `failure_mode_phase.csv` | Tracked | 21 baris x 4 kolom | 995 B | Sapuan galat fasa 0-120 deg (`S4_phase_error_base`) |
| `failure_mode_adc.csv` | Tracked | 18 baris x 10 kolom | 1,776 B | Kuantisasi 16-4 bit & downsampling (`S5_adc_stress_base`) |
| `figures/` | Tracked | 89 PNG (300 DPI) | 55.97 MiB | 4 grafik global + 85 grafik per skenario |
| `audio/` | Tracked | 120 WAV (16 kHz PCM) | 36.63 MiB | Sampel `before.wav` dan `<method>__after.wav` konvergen |
| `audio_preview/` | Gitignored | 17 WAV | 5.19 MiB | Preview sinyal target `d[n]` (`<scenario>_d.wav`) |

## Skema `benchmark_summary.csv` (136 baris x 19 kolom)

Berisi 8 metode (`Static-FIR-Bandstop`, `Static-IIR-Bandstop`, `LMS`, `NLMS`, `RLS`, `FxLMS`, `Subband-FxLMS`, `Robust-VSS-Leaky-FxLMS`) pada 17 skenario (`secondary` = 6, `primary` = 3, `secondary_extended` = 8).

| Kolom | Tipe / Satuan | Keterangan |
| :--- | :--- | :--- |
| `scenario` | string | ID skenario (mis. `S1_stationary_office`, `P1_primary_local`) |
| `method` | string | Nama metode sesuai `REGISTRI_METODE` di `experiments/run_benchmark.py` |
| `noise_attenuation_db` | float (dB) | Redaman daya bising keseluruhan (bernilai negatif bila terjadi amplifikasi/divergensi) |
| `delta_snr_db` | float (dB) | Peningkatan SNR pada 6 skenario berucapan (`NaN` pada 11 skenario non-ucapan) |
| `atten_low_db` | float (dB) | Redaman PSD pita rendah (20-500 Hz) |
| `atten_mid_db` | float (dB) | Redaman PSD pita tengah (500-2000 Hz) |
| `atten_high_db` | float (dB) | Redaman PSD pita tinggi (2000-8000 Hz) |
| `t90_ms` | float (ms) | Waktu menuju 90% redaman akhir dengan tahanan 50 ms (`inf` bila tidak tercapai) |
| `stoi` | float (0-1) | Short-Time Objective Intelligibility (terisi pada skenario ucapan konvergen) |
| `lsd_db` | float (dB) | Log-Spectral Distance berbasis STFT pada skenario ucapan |
| `final_mse_db` | float (dB) | MSE residual akhir dalam skala dB |
| `snr_in_db` | float (dB) | SNR masukan (0.0 dB pada 6 skenario ucapan; `NaN` pada 11 non-ucapan) |
| `source_type` | string | `secondary`, `primary`, atau `secondary_extended` |
| `runtime_sec` | float (s) | Durasi eksekusi per run (setelah pemanasan Numba) |
| `diverged` | bool | `True` jika guard stabilitas menghentikan loop sebelum akhir sinyal |
| `valid_samples` | int | Jumlah sampel valid yang diproses (160,000 bila konvergen penuh) |
| `total_samples` | int | Panjang sinyal total (160,000) |
| `valid_duration_sec` | float (s) | Durasi segmen valid (`valid_samples / 16000`) |
| `error` | string | Pesan kesalahan jika gagal (`NaN` pada seluruh 136 baris saat ini) |

### Catatan Null & Truncation

* Jumlah nilai kosong: `error` = 136; `delta_snr_db`, `lsd_db`, dan `snr_in_db` = 88 (11 skenario non-ucapan x 8 metode); `stoi` = 94 (88 non-ucapan + 6 run ucapan `NLMS` yang divergen).
* Baris divergen hanya dievaluasi pada rentang sampel valid sebelum guard berhenti (`NLMS`: 17/17 divergen dengan `valid_samples` 88-190; `LMS`: 16/17 divergen dengan `valid_samples` 1,182-116,553). `LMS` konvergen hanya pada `S3_impulsive_knock_speech_male` (`160,000` sampel). Jangan merata-ratakan baris divergen bersama baris konvergen tanpa pemisahan eksplisit.

## Skema `failure_mode_phase.csv` (21 baris x 4 kolom)

Menguji 3 metode keluarga FxLMS (`FxLMS`, `Subband-FxLMS`, `Robust-VSS-Leaky-FxLMS`) pada 7 sudut galat fasa (`0, 30, 60, 80, 90, 105, 120` derajat) di skenario `S4_phase_error_base`.

* Kolom: `phase_deg` (float, derajat), `method` (string), `attenuation_db` (float, dB), `diverged` (bool).
* Pada 120 derajat, `FxLMS` (-17.69 dB) dan `Subband-FxLMS` (-21.02 dB) memicu `diverged=True`, sedangkan `Robust-VSS-Leaky-FxLMS` tetap `diverged=False` (-0.25 dB).

## Skema `failure_mode_adc.csv` (18 baris x 10 kolom)

Menguji `FxLMS` dan `Subband-FxLMS` pada `S5_adc_stress_base` untuk 5 kedalaman bit kuantisasi (`16, 12, 8, 6, 4` bit) serta 4 konfigurasi downsampling (`8000` dan `4000` Hz dengan `anti_aliasing` aktif maupun nonaktif).

* Kolom: `method`, `condition` (`quantization` | `downsampling`), `bit_depth`, `fs_out` (Hz), `anti_aliasing` (bool), `sqnr_measured_db` (dB, terisi pada `quantization`), `sqnr_theoretical_db` (dB, terisi pada `quantization`), `attenuation_db` (dB), `diverged` (bool, seluruhnya `False`), dan `aliasing_ratio_db` (dB, terisi pada `downsampling`).

## Pola Penamaan Grafik (`figures/`, 89 PNG)

4 grafik global:

* `aggregate_attenuation_heatmap.png`: heatmap redaman 8 metode x 17 skenario.
* `phase_failure_curve.png`: kurva galat fasa 0-120 derajat (`S4_phase_error_base`).
* `adc_degradation.png`: SQNR dan redaman `FxLMS` terhadap kedalaman bit (`S5_adc_stress_base`).
* `adc_degradation_subband.png`: SQNR dan redaman `Subband-FxLMS` terhadap kedalaman bit (`S5_adc_stress_base`).

85 grafik per skenario (`<scenario>__<suffix>`):

* `learning_curves.png` (17 berkas), `psd_comparison.png` (17 berkas), `spectrogram.png` (17 berkas).
* Waveform perbandingan (34 berkas): `FxLMS__waveform.png` (17), `Robust-VSS-Leaky-FxLMS__waveform.png` (9), `Subband-FxLMS__waveform.png` (6), `Static-IIR-Bandstop__waveform.png` (1), dan `LMS__waveform.png` (1).

## Pola Penamaan Audio (`audio/` & `audio_preview/`)

* `audio/` (120 WAV terlacak, ukuran terbesar 312.5 KiB / 320.0 KB): untuk 16 skenario terdapat 7 berkas (`<scenario>__before.wav` dan `<scenario>__<method>__after.wav` untuk 6 metode konvergen: `FxLMS`, `Robust-VSS-Leaky-FxLMS`, `Subband-FxLMS`, `RLS`, `Static-IIR-Bandstop`, `Static-FIR-Bandstop`). Pada `S3_impulsive_knock_speech_male` terdapat 1 berkas tambahan `LMS__after.wav` karena `LMS` konvergen.
* `audio_preview/` (17 WAV gitignored): `<scenario>_d.wav` berisi sinyal target `d[n]` yang dibangkitkan oleh `experiments/build_scenarios.py`.

## Reproduksi

```powershell
.\.venv\Scripts\python.exe experiments\run_benchmark.py --include-primary --include-extended
```

Opsi tambahan CLI: `--scenarios`, `--methods`, `--output-dir` (default `results/`), `--no-figures`, `--no-audio`, dan `--no-failure`.
