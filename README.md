# Pemodelan & Studi Komparasi Sistem Active Noise Cancellation (ANC) Digital

Repositori ini membandingkan 8 metode filter statis dan adaptif berbasis Numba pada 17 skenario bising lingkungan nyata, termasuk 3 rekaman lokal berbahasa Indonesia, pada laju pencuplikan 16 kHz. Pipeline ini mencakup simulasi lintasan akustik (RIR), uji mode kegagalan galat fasa dan degradasi ADC, serta antarmuka Streamlit interaktif untuk pemutaran audio *before-after* tersinkronisasi.

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Numba](https://img.shields.io/badge/Numba-0.60+-00A3E0?style=flat-square)
![Tests 138 passed](https://img.shields.io/badge/tests-138%20passed-2EA043?style=flat-square)

Tautan utama: [Video Demo (YouTube)](https://youtu.be/-r87E5G-oxg) | [Laporan Akhir (PDF)](docs/reports/Laporan%20Akhir.pdf) | [Slide Presentasi (PDF)](docs/presentation/Presentasi_ANC_Kelompok_10.pdf) | [Arsip Dataset](data/LINK_DATA_RAW.txt)

## Identitas Proyek & Tim

* Kelompok: Kelompok 10
* Program Studi: S1 Sains Data, FMIPA, Universitas Negeri Surabaya (UNESA)
* Mata Kuliah: Pengolahan Sinyal Digital (PSD), Gasal 2026/2027
* Topik: Kategori 8 (Teknik analisis dan manipulasi sinyal digital pada studi kasus nyata, Audio)
* Dosen Pengampu: Moh. Khoridatul Huda, S.Pd., M.Si., Ph.D.

| No | Nama Lengkap | NIM | Peran Teknis |
| :-: | :--- | :--- | :--- |
| 1 | Fathan Faqrurozi (Ketua / Anggota 1) | `25031554107` | Data, preprocessing, lintasan akustik, dan stress test ADC |
| 2 | Najwan Farhan Kusuma (Anggota 2, 2025B) | `25031554045` | Modul DSP inti dan algoritma ANC adaptif |
| 3 | Muhammad Irfan Pratama (Anggota 3) | `25031554135` | Metrik evaluasi, visualisasi, benchmark, dan Streamlit Sandbox |

## Arsitektur Sistem

```mermaid
flowchart LR
    A["Data Ingestion & Kurasi\n(DEMAND, ESC-50, LibriSpeech, MIT RIR, Primer P1-P3)"] --> B["Simulasi Akustik & ADC\n(h_p 128-tap, h_s 64-tap, B-bit, AA)"]
    B --> C["8 Metode Filter & ANC\n(FIR, IIR, LMS, NLMS, RLS, FxLMS, Subband, Robust VSS)"]
    C --> D["Evaluasi & Failure Mode\n(Attenuation, Delta-SNR, STOI, LSD, T90, Fase, ADC)"]
    D --> E["Streamlit Sandbox & Laporan\n(4 Tab Interaktif, 89 PNG, 120 WAV, PDF)"]
```

## Ringkasan Hasil Benchmark

Evaluasi batch pada `results/benchmark_summary.csv` mencakup 136 eksekusi (17 skenario x 8 metode): 9 skenario inti (`S1-S5` dan primer `P1-P3`) serta 8 skenario extended (`secondary_extended`). Sebanyak 6 skenario mengandung ucapan (`P1-P3` dan 3 skenario `S3` dengan `snr_in_db = 0.0`) dan 11 skenario berisi bising tanpa ucapan. Seluruh nilai angka memakai titik desimal mengikuti keluaran CSV.

| Metode | Div | All Mean / Med (dB) | Core 9 (dB) | Ext 8 (dB) | Speech 6 Delta-SNR (dB) | Non-Speech 11 (dB) | STOI (n=6) | LSD (dB) | T90 Hingga (n / med ms) | Runtime Mean (s) |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FxLMS` | 0/17 | 8.97 / 8.57 | 8.87 | 9.09 | 5.11 | 11.08 | 0.7967 | 15.69 | 15/17 / 2453.8 | 0.0663 |
| `Robust-VSS-Leaky-FxLMS` | 0/17 | 5.02 / 3.58 | 4.66 | 5.42 | 1.20 | 7.10 | 0.7530 | 16.07 | 13/17 / 679.9 | 0.0888 |
| `Subband-FxLMS` | 0/17 | 4.96 / 3.16 | 4.13 | 5.90 | 2.43 | 6.35 | 0.7436 | 16.07 | 11/17 / 4663.4 | 0.2599 |
| `RLS` | 0/17 | 1.94 / 2.25 | 1.89 | 2.00 | 0.25 | 2.86 | 0.7090 | 17.54 | 11/17 / 2149.4 | 0.6399 |
| `Static-IIR-Bandstop` | 0/17 | -0.54 / 0.03 | -1.01 | -0.02 | -3.17 | 0.89 | 0.6732 | 16.63 | 0/17 / inf | 0.0066 |
| `Static-FIR-Bandstop` | 0/17 | -1.02 / 0.17 | -1.69 | -0.27 | -4.42 | 0.83 | 0.6902 | 18.02 | 0/17 / inf | 0.0144 |
| `LMS` (1 konvergen)* | 16/17 | -14.27 / -16.43 | -13.91 | -14.69 | -13.01 | -14.97 | 0.7022 | 18.35 | 1/17 / 69.5 | 0.0481 |
| `NLMS` (0 konvergen)* | 17/17 | -31.01 / -31.47 | -30.24 | -31.88 | -36.09 | -28.24 | NaN | 28.82 | 0/17 / inf | 0.0025 |

\*Catatan divergensi: baris `LMS` dan `NLMS` yang berstatus `diverged=True` dihitung dari potongan sampel valid sebelum guard berhenti (`valid_samples` 1,182-116,553 untuk `LMS`, 88-190 untuk `NLMS`). `LMS` hanya konvergen pada `S3_impulsive_knock_speech_male` (7.60 dB, T90 69.50 ms, STOI 0.9412, LSD 12.36 dB). Metrik dari run divergen tidak dapat dibandingkan langsung dengan rata-rata run konvergen.

Pada subset 3 rekaman primer berbahasa Indonesia (`P1-P3`), metode konvergen mencatatkan rata-rata redaman (`= Delta-SNR`): `FxLMS` 4.27 dB (STOI 0.6730, LSD 17.53 dB), `Robust-VSS-Leaky-FxLMS` 1.03 dB (STOI 0.6041, LSD 17.92 dB), `Subband-FxLMS` 0.86 dB (STOI 0.5898, LSD 17.99 dB), `RLS` -1.79 dB, `Static-IIR-Bandstop` -3.23 dB, dan `Static-FIR-Bandstop` -4.21 dB.

Temuan empiris utama dan kompromi desain:

* `FxLMS` mencatat redaman tertinggi pada 16 dari 17 skenario (rentang 2.60 hingga 16.74 dB) dengan rata-rata pita rendah (20-500 Hz) 8.47 dB.
* `Subband-FxLMS` unggul pada 1 skenario, yaitu `S1_reverb_long_office` (12.30 dB berbanding 8.57 dB milik `FxLMS`), di mana RIR reverberasi panjang menurunkan puncak sinyal target menjadi `max_abs_d = 0.3157`.
* Kedua filter statis (bandstop 100-500 Hz) menurunkan kualitas skenario ucapan dengan `Delta-SNR` -3.17 dB (`Static-IIR-Bandstop`) dan -4.42 dB (`Static-FIR-Bandstop`) karena memotong energi fundamental ucapan tanpa referensi bising adaptif.
* `RLS` (orde `M = 32`) stabil di semua skenario (0/17 divergen), tetapi rata-rata waktu eksekusinya 9.7 kali lebih lambat daripada `FxLMS` (0.6399 s vs 0.0663 s) dengan redaman rata-rata lebih rendah (1.94 dB).
* `Robust-VSS-Leaky-FxLMS` menawarkan median waktu konvergensi `T90` tercepat di antara metode konvergen (679.9 ms pada 13/17 skenario) dan menjadi satu-satunya algoritma yang tidak divergen pada galat fasa 120 derajat, dengan kompromi redaman puncak lebih rendah daripada `FxLMS`.

## Bukti Visual

![Heatmap redaman bising 8 metode pada 17 skenario](results/figures/aggregate_attenuation_heatmap.png)
*Heatmap `results/figures/aggregate_attenuation_heatmap.png` memperlihatkan redaman (dB) pada 17 skenario. `FxLMS` bernilai positif di seluruh kolom, `Subband-FxLMS` memuncak pada `S1_reverb_long_office` (12.3 dB), sedangkan `LMS` dan `NLMS` didominasi sel negatif akibat divergensi.*

![Kurva kegagalan galat fasa pada S4_phase_error_base](results/figures/phase_failure_curve.png)
*Kurva `results/figures/phase_failure_curve.png` (`S4_phase_error_base`, 0 hingga 120 derajat). `FxLMS` dan `Subband-FxLMS` mempertahankan redaman hingga 105 derajat sebelum divergen di 120 derajat (-17.69 dB dan -21.02 dB). `Robust-VSS-Leaky-FxLMS` turun bertahap ke -0.25 dB tanpa memicu divergensi.*

![Kurva degradasi kuantisasi ADC pada S5_adc_stress_base untuk FxLMS](results/figures/adc_degradation.png)
*Grafik `results/figures/adc_degradation.png` (`S5_adc_stress_base`, `FxLMS`). SQNR terukur mengikuti kurva teori secara paralel dengan selisih konstan sekitar 14.78-14.81 dB dari 16 bit ke 4 bit, sementara redaman ANC hanya turun dari 7.93 dB ke 7.66 dB.*

## Analisis Failure Mode

### Sapuan Galat Fasa (`results/failure_mode_phase.csv`, 21 baris)

Uji dilakukan pada `S4_phase_error_base` dengan sudut galat fasa `0, 30, 60, 80, 90, 105, 120` derajat pada estimasi lintasan sekunder `h_s_hat`:

| Sudut (deg) | `FxLMS` (dB / div) | `Subband-FxLMS` (dB / div) | `Robust-VSS-Leaky-FxLMS` (dB / div) |
| :-: | :---: | :---: | :---: |
| 0 | 15.43 / False | 6.92 / False | 10.37 / False |
| 30 | 15.43 / False | 6.88 / False | 10.17 / False |
| 60 | 14.32 / False | 6.74 / False | 5.94 / False |
| 80 | 12.57 / False | 6.37 / False | 1.40 / False |
| 90 | 11.01 / False | 5.68 / False | 0.41 / False |
| 105 | 3.33 / False | 0.66 / False | -0.00 / False |
| 120 | -17.69 / True | -21.02 / True | -0.25 / False |

### Degradasi ADC & Aliasing (`results/failure_mode_adc.csv`, 18 baris)

Seluruh 18 pengujian pada `S5_adc_stress_base` selesai dengan `diverged=False`.

* Kuantisasi 16 bit hingga 4 bit menurunkan SQNR terukur dari 83.31 dB menjadi 11.06 dB (SQNR teori sinus skala penuh: 98.09 dB ke 25.84 dB, selisih tetap 14.78-14.81 dB karena faktor puncak sinyal bising nyata). Redaman `FxLMS` hanya berubah dari 7.93 dB ke 7.66 dB, sedangkan `Subband-FxLMS` dari 0.97 dB ke 0.96 dB.
* Downsampling tanpa filter anti-aliasing menghasilkan rasio aliasing -19.89 dB pada 8 kHz dan -15.12 dB pada 4 kHz, dibandingkan -262.31 dB (8 kHz) dan -262.22 dB (4 kHz) saat anti-aliasing aktif. Pada 4 kHz tanpa anti-aliasing, redaman `FxLMS` turun dari 7.92 dB menjadi 7.70 dB dan `Subband-FxLMS` dari 0.97 dB menjadi 0.96 dB.

## Struktur Repositori

Tampilan di bawah mencerminkan isi repositori hasil clone bersih beserta direktori lokal yang dikecualikan oleh `.gitignore`.

```text
PSD_UAS/
|-- README.md
|-- CITATION.cff
|-- DESIGN-spotify.md                 # Token desain UI Streamlit, slide HTML, dan panduan visual
|-- requirements.txt
|-- config.py                         # Konstanta global (Kontrak 1)
|-- .streamlit/config.toml            # Tema gelap Streamlit & gatherUsageStats=false
|-- data_raw/                         # [gitignored] Cache mentah & arsip primer lokal (1,021.65 MiB)
|-- data/
|   |-- README.md                     # Dataset card lengkap
|   |-- LINK_DATA_RAW.txt             # Tautan Google Drive arsip data_raw/ & scenarios_extended/
|   |-- secondary_curated/            # [tracked] 22 WAV inti + manifest.json (4.74 MiB)
|   |-- primary/                      # [tracked] 5 WAV rekaman lokal + README_RECORDING.md (45.74 MiB)
|   |-- scenarios/                    # [tracked] 9 skenario inti .npz + scenarios_summary.json (21.34 MiB)
|   `-- scenarios_extended/           # [gitignored] 8 skenario extended .npz (14.70 MiB)
|-- src/
|   |-- __init__.py
|   |-- audio_loader.py               # Load, resample 16 kHz, normalisasi, auto-scan primary/
|   |-- adc_simulator.py              # Kuantisasi B-bit, SQNR, downsampling/anti-aliasing
|   |-- acoustic_paths.py             # RIR loader, RT60, konvolusi P(z)/S(z), phase error & delay
|   |-- static_filters.py             # Desain FIR/IIR, analisis respons, pole-zero
|   |-- adaptive_core.py              # LMS, NLMS, RLS, FxLMS terkompilasi Numba
|   |-- novel_anc.py                  # Subband-FxLMS dan Robust-VSS-Leaky-FxLMS (Numba)
|   |-- metrics.py                    # Redaman, Delta-SNR, PSD pita, T90, STOI, LSD
|   `-- visualizer.py                 # Grafik statis Matplotlib 300 DPI
|-- experiments/
|   |-- download_datasets.py          # Akuisisi DEMAND, ESC-50, LibriSpeech, MIT RIR
|   |-- build_scenarios.py            # Generator paket skenario Kontrak 2 (.npz)
|   |-- run_benchmark.py              # Runner batch 8 metode & failure mode
|   `-- mock_engine.py                # Helper simulasi ringan untuk pengembangan
|-- app/
|   |-- streamlit_app.py              # Aplikasi ANC Audio Sandbox (4 tab)
|   |-- charts.py                     # Grafik Plotly interaktif
|   |-- synced_player.py              # Pemutar audio A/B/C tersinkronisasi (Web Audio)
|   `-- theme.py                      # Styling gelap mengacu DESIGN-spotify.md
|-- notebooks/
|   |-- 00_main_anc_psd.ipynb         # Pipeline terpadu §0-§9 (auto-deteksi 9 vs 17 skenario)
|   |-- 01_anggota1_data_adc_acoustic.ipynb
|   `-- 02_najwan_algoritma_anc.ipynb
|-- tests/                            # 9 berkas pengujian pytest (138 passed)
|   |-- test_adaptive_core.py
|   |-- test_algorithms.py
|   |-- test_anggota1.py
|   |-- test_anggota3.py
|   |-- test_audit_metrics_viz.py
|   |-- test_contracts.py
|   |-- test_novel_anc.py
|   |-- test_static_filters.py
|   `-- test_streamlit_app.py
|-- results/
|   |-- README.md                     # Results card lengkap
|   |-- benchmark_summary.csv         # 136 baris x 19 kolom
|   |-- failure_mode_phase.csv        # 21 baris (0-120 deg)
|   |-- failure_mode_adc.csv          # 18 baris (kuantisasi & downsampling)
|   |-- figures/                      # [tracked] 89 PNG 300 DPI (55.97 MiB)
|   |-- audio/                        # [tracked] 120 WAV before/after (36.63 MiB)
|   `-- audio_preview/                # [gitignored] 17 WAV preview target d[n] (5.19 MiB)
`-- docs/
    |-- README.md                     # Indeks dokumen & arsip video
    |-- generate_logbook.py           # Generator logbook DOCX/PDF (--skip-pdf)
    |-- Laporan_Logbook_Progress_PSD_ANC.{docx,pdf}
    |-- reports/                      # Laporan Akhir.pdf, implementasi.pdf, Link_Video_Edukasi_ANC_Kelompok_10.pdf
    |-- presentation/                 # Presentasi_ANC_Kelompok_10.pdf, psd presentation.html
    |-- video/                        # Skrip, panduan edit, SRT, thumbnail ([tracked]); *.mp4 [gitignored]
    |-- references/                   # Blueprint induk, rencana kerja, pedoman UAS, slide proposal
    `-- assets/                       # Foto diskusi & tangkapan slide untuk logbook
```

## Kontrak Antarmuka (Kontrak 1-3)

### Kontrak 1: Konstanta Global (`config.py`)

`FS = 16000`, `DURATION = 10.0`, `N_SAMPLES = 160000`, `SEED = 42`, `PEAK_NORM = 0.9`, `PRIMARY_PATH_TAPS = 128`, `SECONDARY_PATH_TAPS = 64`, `PRIMARY_PRE_DELAY_SAMPLES = 24`, `SECONDARY_PRE_DELAY_SAMPLES = 16`, `PHASE_ERROR_ANGLES_DEG = [0, 30, 60, 80, 90, 105, 120]`, `ADC_BIT_DEPTHS = [16, 12, 8, 6, 4]`, `ADC_DOWNSAMPLE_TARGETS = [8000, 4000]`.

### Kontrak 2: Paket Skenario (`.npz`)

Setiap file di `data/scenarios/` atau `data/scenarios_extended/` memuat 8 kunci wajib (`SCENARIO_REQUIRED_KEYS`):

* `x`: `float64`, `(160000,)`, sinyal referensi bising (`max(|x|) <= 0.9001`).
* `s`: `float64`, `(160000,)`, sinyal ucapan bersih (array nol untuk skenario non-ucapan).
* `h_p`: `float64`, `(128,)`, respons impuls primary path dengan energi L2 ternormalisasi (`sum(h_p^2) = 1`).
* `h_s`: `float64`, `(64,)`, respons impuls secondary path dengan energi L2 ternormalisasi (`sum(h_s^2) = 1`).
* `h_s_hat`: `float64`, `(64,)`, estimasi secondary path (identik dengan `h_s` atau telah disuntik galat fasa).
* `d`: `float64`, `(160000,)`, sinyal mikrofon eror `d[n] = (x * h_p)[n] + s[n]` (`atol = 1e-10`, `max(|d|) <= 1.0`).
* `fs`: `int64`, bernilai `16000`.
* `meta`: string JSON berisi `scenario`, `source_type`, `sources`, dan parameter konstruksi.

### Kontrak 3: API Algoritma Filter

Seluruh fungsi filter di `src/` menerima `(x, d, h_s=None, h_s_hat=None, **params)` dan mengembalikan `dict` dengan 9 kunci wajib: `name`, `e`, `y`, `y_sec`, `w_final`, `w_norm_hist`, `mse_inst`, `runtime_sec`, dan `diverged`. Apabila guard mendeteksi divergensi, sisa elemen array yang belum diproses diisi `NaN` dan `diverged` bernilai `True`.

## Instalasi & Reproduksi

### 1. Siapkan Environment (Python 3.12)

Windows (`uv`):

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

Linux / macOS / WSL (`venv`):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### 2. Mode Eksekusi: Core-Only (9) vs Extended (17)

* Mode Core-Only berjalan langsung dari hasil clone Git menggunakan 9 skenario di `data/scenarios/` (`S1-S5` dan `P1-P3`). Notebook `notebooks/00_main_anc_psd.ipynb` otomatis mendeteksi bila `data/scenarios_extended/` tidak ada.
* Mode Extended (17 skenario) memerlukan 8 paket tambahan di `data/scenarios_extended/`. Pulihkan arsip melalui [Google Drive `data_raw/` Kelompok 10](https://drive.google.com/drive/folders/1SNF4-sMIj_Z1V7TTQYXt8c88asdmuIj1?usp=sharing) (detail di [`data/LINK_DATA_RAW.txt`](data/LINK_DATA_RAW.txt)) atau bangkitkan ulang dengan skrip CLI di bawah.

### 3. Perintah CLI Pipeline, Pengujian & Aplikasi

```powershell
# 1. Unduh & kurasi dataset sekunder (pilihan --mode: standard | extended; default: extended)
.\.venv\Scripts\python.exe experiments\download_datasets.py --mode extended

# 2. Bangun paket skenario .npz (tambah --extended untuk menulis data/scenarios_extended/)
.\.venv\Scripts\python.exe experiments\build_scenarios.py --extended

# 3. Jalankan benchmark 8 metode & failure mode
# Opsi lain: --scenarios, --methods, --output-dir, --no-figures, --no-audio, --no-failure
.\.venv\Scripts\python.exe experiments\run_benchmark.py --include-primary --include-extended

# 4. Jalankan pengujian otomatis (9 berkas, hasil terakhir: 138 passed, 2 warnings)
.\.venv\Scripts\pytest.exe -v

# 5. Luncurkan ANC Audio Sandbox (Streamlit)
.\.venv\Scripts\streamlit.exe run app\streamlit_app.py
```

### 4. Aplikasi Streamlit & Notebook

`app/streamlit_app.py` menyediakan 4 tab interaktif dengan tema gelap (`DESIGN-spotify.md`), grafik Plotly, dan pemutar audio A/B/C tersinkronisasi (`Before d[n]`, `Anti-Noise y_sec[n]`, `After ANC e[n]`):

* `Live ANC Studio`: pilih preset skenario, campur ucapan + bising, atau unggah WAV; atur parameter langsung, pantau KPI, putar audio tersinkronisasi, unduh WAV/CSV, dan periksa 4 grafik Plotly.
* `Multi-Method Benchmark`: bandingkan 2-4 algoritma secara paralel dengan tabel berformat, diagram batang per pita frekuensi, kurva belajar, PSD, pemutar audio, dan ekspor CSV.
* `Failure Mode & ADC Stress Lab`: sapuan galat fasa 0-120 derajat dan uji interaktif 0-180 derajat, tunda 0-32 sampel, kuantisasi 16-4 bit, serta downsampling 4 kHz dengan atau tanpa filter anti-aliasing.
* `Filter & Z-Plane Inspector`: perancangan FIR window atau IIR bilinear, pemeriksaan kestabilan dan `max |p|`, diagram pole-zero, serta filter bank 3 pita.

Daftar notebook di `notebooks/`:

* [`00_main_anc_psd.ipynb`](notebooks/00_main_anc_psd.ipynb): alur terpadu bagian 0 hingga 9 yang mendukung mode 9 atau 17 skenario.
* [`01_anggota1_data_adc_acoustic.ipynb`](notebooks/01_anggota1_data_adc_acoustic.ipynb): audit dataset, Kontrak 2, SQNR/aliasing, RT60 RIR, dan batas fasa 90 derajat (membaca `data/scenarios/`).
* [`02_najwan_algoritma_anc.ipynb`](notebooks/02_najwan_algoritma_anc.ipynb): eksperimen filter statis, algoritma adaptif, dan 9 skenario inti.

## Catatan Eksperimen & Perilaku Algoritma

Ringkasan teknis dari modul `src/adaptive_core.py`, `src/novel_anc.py`, dan verifikasi di `notebooks/02_najwan_algoritma_anc.ipynb` (Anggota 2, `25031554045`, kelas 2025B):

* Runtime diukur setelah pemanasan kompilasi Numba; pemanggilan pertama mencakup biaya kompilasi `@njit(cache=True)`.
* `LMS` memakai aturan pembaruan `w += 2 * mu * e * x_buf`. Untuk menyamai ukuran langkah versi tanpa faktor 2, gunakan setengah nilai `mu` lama. `RLS` hanya menerima orde integer `M` pada rentang 16-64 dan melempar `ValueError` di luar rentang tersebut.
* `Subband-FxLMS` dan `Robust-VSS-Leaky-FxLMS` mengaktifkan normalisasi energi buffer `1 + ||x_prime_buf||^2` secara default agar langkah adaptasi tidak melonjak pada lintasan bergain tinggi. Gunakan `normalized=False` untuk kembali ke pembaruan tanpa normalisasi.
* `Subband-FxLMS` menggunakan default `M_bands=(128, 64, 32)` dan `mu_bands=(0.005, 0.01, 0.005)`. Pada skenario sintetis stress lama (seed 42), penurunan langkah pita rendah dari `0.015` ke `0.005` menurunkan MSE 0.1-0.6 s dari `0.004101` menjadi `0.003500` (di bawah `FxLMS` default `0.003958`) dengan redaman 7-9.5 s sekitar 28.2 dB; komprominya, MSE 0-0.1 s naik dari sekitar `0.215` menjadi `0.394`.
* Di `tests/test_algorithms.py`, `generate_dummy_anc_scenario()` menghasilkan 8 kunci Kontrak 2 (`s = 0`, impuls pada detik ke-5 sebelum lintasan primer, `max(|x|) <= 0.9`, `max(|d|) <= 1`), sedangkan `generate_dummy_anc_stress_scenario()` mempertahankan sinyal uji lama dengan impuls 2.5 langsung pada target (melampaui batas amplitudo Kontrak 2). Dengan kriteria redaman minimal 15 dB bertahan 100 ms per blok 10 ms sebelum impuls (berbeda dari metrik `T90` benchmark), `Subband-FxLMS` mencapai ambang pada 0.41 s dibanding `FxLMS` 1.69 s di dummy Kontrak 2 seed 42 (juga diuji pada seed 7 dan 123). Pada sinyal stress lama hasilnya 0.15 s vs 0.11 s.
* Pada skenario berucapan (`S3` dan `P1-P3`), redaman dan `Delta-SNR` dievaluasi terhadap residual bising `e - s` agar ucapan bersih tidak tercampur dalam rasio daya `d/e`.

## Dokumentasi & Artefak Proyek

| Artefak | Lokasi | Keterangan |
| :--- | :--- | :--- |
| Laporan Akhir | [`docs/reports/Laporan Akhir.pdf`](docs/reports/Laporan%20Akhir.pdf) | 38 halaman (PDF) |
| Dokumentasi Implementasi | [`docs/reports/implementasi.pdf`](docs/reports/implementasi.pdf) | 9 halaman (PDF) |
| Lembar Tautan Video | [`docs/reports/Link_Video_Edukasi_ANC_Kelompok_10.pdf`](docs/reports/Link_Video_Edukasi_ANC_Kelompok_10.pdf) | 1 halaman, tautan YouTube & GitHub |
| Slide Presentasi | [`docs/presentation/Presentasi_ANC_Kelompok_10.pdf`](docs/presentation/Presentasi_ANC_Kelompok_10.pdf) | 18 halaman (PDF), versi HTML di [`psd presentation.html`](docs/presentation/psd%20presentation.html) |
| Logbook Progres | [`docs/Laporan_Logbook_Progress_PSD_ANC.pdf`](docs/Laporan_Logbook_Progress_PSD_ANC.pdf) | 8 halaman (DOCX dan generator [`generate_logbook.py`](docs/generate_logbook.py)) |
| Video Demo Edukasi | [YouTube (`youtu.be/-r87E5G-oxg`)](https://youtu.be/-r87E5G-oxg) | Skrip, SRT, dan thumbnail di [`docs/video/`](docs/video/) |
| Metadata Sitasi | [`CITATION.cff`](CITATION.cff) | Format CFF 1.2.0 |

Rincian lebih lanjut tersedia di [`docs/README.md`](docs/README.md), [`data/README.md`](data/README.md), dan [`results/README.md`](results/README.md).

## Cara Mengutip

Metadata sitasi tersedia dalam format Citation File Format di [`CITATION.cff`](CITATION.cff). Contoh rujukan teks singkat:

> Faqrurozi, F., Kusuma, N. F., & Pratama, M. I. (2026). *Pemodelan dan Studi Komparasi Sistem Active Noise Cancellation (ANC) Digital Berbasis Hybrid Subband dan Robust VSS-FxLMS pada Bising Lingkungan Nyata*. Universitas Negeri Surabaya. https://github.com/ZeroCraft12/Pemrosesan-Sinyal-Digital_Pemodelan-Studi-Komparasi-Sistem-Active-Noise-Cancellation-ANC-
