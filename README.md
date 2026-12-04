# Pemodelan & Studi Komparasi Sistem Active Noise Cancellation (ANC) Digital Berbasis Hybrid Subband & Robust VSS-FxLMS pada Bising Lingkungan Nyata

## 1. Identitas Proyek & Tim
* **Kelompok:** Kelompok 10
* **Program Studi / Fakultas / Institusi:** S1 Sains Data, FMIPA, Universitas Negeri Surabaya (UNESA)
* **Mata Kuliah:** Pengolahan Sinyal Digital (PSD) — Gasal 2026/2027
* **Topik:** Kategori 8 — Teknik analisis dan manipulasi sinyal digital pada studi kasus nyata (Audio)
* **Dosen Pengampu:** Moh. Khoridatul Huda, S.Pd., M.Si., Ph.D.

### Anggota Kelompok & Pembagian Peran
| No | Nama Lengkap | NIM | Peran Teknis |
| :-: | :--- | :--- | :--- |
| 1 | **Fathan Faqrurozi** *(Ketua / Anggota 1)* | `2501554107` | *Data, Preprocessing, Acoustic Path & ADC Stress Engineer* |
| 2 | **Najwan Farhan Kusuma** *(Anggota 2)* | `2501554045` | *Core DSP & Adaptive ANC Algorithm Developer* |
| 3 | **Muhammad Irfan Pratama** *(Anggota 3)* | `2501554135` | *Evaluation Metrics, Visualization, Benchmark & Streamlit Sandbox Developer* |

---

## 2. Struktur Folder Repositori (Kontrak 1)
```text
PSD_UAS/
├── README.md
├── requirements.txt
├── config.py                       # Konstanta global (FS=16000, DURATION=10.0, SEED=42)
├── data_raw/                       # Cache unduhan mentah (di-ignore Git; arsip di Google Drive)
├── data/
│   ├── LINK_DATA_RAW.txt           # Tautan Google Drive arsip data_raw/ & scenarios_extended/
│   ├── secondary_curated/          # Dataset sekunder terkurasi (< 7.5 MB): noise/, speech/, rir/, manifest.json
│   ├── primary/                    # Slot plug-in rekaman lokal (.wav) + README_RECORDING.md
│   ├── scenarios/                  # Paket skenario uji standar S1-S5 (.npz) + scenarios_summary.json
│   └── scenarios_extended/         # Paket skenario extended (di-ignore Git)
├── src/
│   ├── __init__.py
│   ├── audio_loader.py             # Anggota 1: load, resample 16k, normalisasi, auto-scan primary/
│   ├── adc_simulator.py            # Anggota 1: kuantisasi B-bit, SQNR, downsampling/anti-aliasing
│   └── acoustic_paths.py           # Anggota 1: RIR loader, konvolusi P(z)/S(z), phase error & delay
├── experiments/
│   ├── download_datasets.py        # Anggota 1: akuisisi hemat kuota DEMAND, ESC-50, LibriSpeech, MIT RIR
│   └── build_scenarios.py          # Anggota 1: generator paket skenario Kontrak 2 (.npz)
├── notebooks/
│   └── 01_anggota1_data_adc_acoustic.ipynb  # Audit dataset, SQNR/aliasing, dan batas fasa 90 deg
├── tests/
│   ├── test_contracts.py           # Validasi skema Kontrak 2 (.npz) & Kontrak 3 (hasil algoritma)
│   └── test_anggota1.py            # Unit test modul audio_loader, adc_simulator, acoustic_paths
├── results/
│   └── audio_preview/              # Preview WAV sinyal target d[n] (di-ignore Git)
└── docs/
    ├── references/                 # Blueprint induk, rencana kerja, pedoman UAS, slide proposal
    └── Laporan_Logbook_Progress_PSD_ANC.*
```

---

## 3. Ringkasan Kontrak Antarmuka (Kontrak 1–3)

### Kontrak 1 — Struktur & Kepemilikan Modul
Setiap anggota bekerja pada modul dan folder masing-masing mengacu pada konstanta bersama di `config.py` (`FS = 16000`, `DURATION = 10.0`, `N_SAMPLES = 160000`, `SEED = 42`, `PEAK_NORM = 0.9`).

### Kontrak 2 — Format Sinyal & Paket Skenario (`.npz`)
Setiap file skenario di `data/scenarios/*.npz` wajib berisi 8 kunci berikut:
* `x` (`np.float64`, `(160000,)`): Sinyal referensi bising $x[n]$ (puncak $\le 0.9$).
* `s` (`np.float64`, `(160000,)`): Sinyal ucapan bersih $s[n]$ (`np.zeros(160000)` jika skenario tanpa ucapan).
* `h_p` (`np.float64`, `(128,)`): Respons impuls *Primary Path* $h_p[n]$ ternormalisasi energi ($\sum h_p^2 = 1$).
* `h_s` (`np.float64`, `(64,)`): Respons impuls *Secondary Path* $h_s[n]$ ternormalisasi energi ($\sum h_s^2 = 1$).
* `h_s_hat` (`np.float64`, `(64,)`): Estimasi *Secondary Path* $\hat{h}_s[n]$ (sama dengan `h_s` atau dimodifikasi galat fasa $\Delta\phi$).
* `d` (`np.float64`, `(160000,)`): Sinyal target di mikrofon eror $d[n] = (x * h_p)[n] + s[n]$.
* `fs` (`np.int64`): `16000`.
* `meta` (`str` JSON): Metadata skenario (`scenario`, `source_type`, `sources`, dan detail konstruksi).

### Kontrak 3 — Format Input & Return Algoritma Filter
Seluruh algoritma filter statis maupun adaptif menerima `(x, d, h_s, h_s_hat, **params)` dan mengembalikan `dict` dengan 9 kunci wajib:
`name` (`str`), `e` (`np.ndarray`), `y` (`np.ndarray`), `y_sec` (`np.ndarray`), `w_final` (`np.ndarray`), `w_norm_hist` (`np.ndarray`), `mse_inst` (`np.ndarray`), `runtime_sec` (`float`), dan `diverged` (`bool`).

---

## 4. Panduan Instalasi & Perintah Anggota 1

### Instalasi Environment (Python 3.12 + `uv`)
```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### Menjalankan Pipeline Data & Verifikasi (Anggota 1)
> **Arsip Dataset Mentah (`data_raw/` & `scenarios_extended/`):** File mentah berukuran besar (~830 MB Mode Extended) dikecualikan dari Git melalui `.gitignore`. Tautan arsip lengkap tersedia di [`data/LINK_DATA_RAW.txt`](data/LINK_DATA_RAW.txt) atau langsung melalui [Google Drive `data_raw/` Kelompok 10](https://drive.google.com/drive/folders/1SNF4-sMIj_Z1V7TTQYXt8c88asdmuIj1?usp=sharing).

1. **Unduh & kurasi dataset sekunder** (DEMAND 16k, ESC-50, LibriSpeech `test.clean`, MIT RIR):
   ```powershell
   .\.venv\Scripts\python.exe experiments\download_datasets.py --mode extended
   ```
2. **Bangun paket skenario `.npz`** (S1–S5 standar + extended + *auto-scan* `data/primary/` jika tersedia):
   ```powershell
   .\.venv\Scripts\python.exe experiments\build_scenarios.py --extended
   ```
3. **Jalankan pengujian kontrak & modul DSP Anggota 1**:
   ```powershell
   .\.venv\Scripts\pytest.exe -v tests\test_contracts.py tests\test_anggota1.py
   ```

---

## 5. Checklist Kepatuhan Pedoman UAS PSD
- [ ] **Penamaan File SIDIA:** Gunakan format baku `kelompok_10_Fathan_<jenis>_<kelas>` (misal `kelompok_10_Fathan_laporan_<kelas>.pdf`, `kelompok_10_Fathan_slide_<kelas>.pdf`, `kelompok_10_Fathan_video_<kelas>.mp4`).
- [ ] **Laporan Akhir (PDF):** Memuat struktur `(a) Pendahuluan`, `(b) Metode`, `(c) Hasil dan Diskusi`, `(d) Kesimpulan`, `(e) Referensi`, serta penjelasan **alur program** dan **listing code** lengkap yang sesuai dengan repositori GitHub.
- [ ] **Tautan Wajib:** Cantumkan tautan **GitHub** dan **YouTube** pada Laporan Akhir PDF **dan** Formulir Pendataan Proyek PSD.
- [ ] **Video Edukasi Beranimasi:** Durasi **5–10 menit**, memuat animasi/visualisasi grafis materi PSD (spektrum/audio *before–after*) serta **demo cara kerja kode** dari repositori GitHub.
- [ ] **Target *Code Freeze*:** **9 Desember 2026** (fokus penuh finalisasi laporan, video, slide, dan latihan Q&A 10–13 Desember 2026).
- [ ] **Batas Pengumpulan Final:** **Minggu, 13 Desember 2026 pukul 23.59 WIB** (SIDIA Pertemuan 16, GitHub, YouTube, dan Form Pendataan).
