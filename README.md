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
| 1 | **Fathan Faqrurozi** *(Ketua / Anggota 1)* | `25031554107` | *Data, Preprocessing, Acoustic Path & ADC Stress Engineer* |
| 2 | **Najwan Farhan Kusuma** *(Anggota 2, kelas 2025B)* | `25031554045` | *Core DSP & Adaptive ANC Algorithm Developer* |
| 3 | **Muhammad Irfan Pratama** *(Anggota 3)* | `25031554135` | *Evaluation Metrics, Visualization, Benchmark & Streamlit Sandbox Developer* |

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
│   ├── secondary_curated/          # Dataset sekunder terkurasi (< 8 MB): noise/, speech/, rir/, manifest.json
│   ├── primary/                    # 5 rekaman lokal aktif (.wav) + README_RECORDING.md
│   ├── scenarios/                  # 9 paket skenario inti (6 S1-S5 + 3 primer P1-P3) (.npz) + scenarios_summary.json
│   └── scenarios_extended/         # 8 paket skenario extended (di-ignore Git; opsional untuk total 17 skenario)
├── src/
│   ├── __init__.py
│   ├── audio_loader.py             # Anggota 1: load, resample 16k, normalisasi, auto-scan primary/
│   ├── adc_simulator.py            # Anggota 1: kuantisasi B-bit, SQNR, downsampling/anti-aliasing
│   ├── acoustic_paths.py           # Anggota 1: RIR loader, konvolusi P(z)/S(z), phase error & delay
│   ├── static_filters.py           # Anggota 2: desain FIR/IIR dan analisis respons/pole-zero
│   ├── adaptive_core.py            # Anggota 2: LMS, NLMS, RLS, FxLMS dengan Numba
│   ├── novel_anc.py                # Anggota 2: Subband FxLMS dan Robust VSS-Leaky FxLMS
│   ├── metrics.py                  # Anggota 3: evaluasi redaman, Delta-SNR, PSD pita, T90, STOI, LSD
│   └── visualizer.py               # Anggota 3: visualisasi laporan 300 DPI (kurva belajar, PSD, spektrogram, heatmap)
├── experiments/
│   ├── download_datasets.py        # Anggota 1: akuisisi hemat kuota DEMAND, ESC-50, LibriSpeech, MIT RIR
│   ├── build_scenarios.py          # Anggota 1: generator paket skenario Kontrak 2 (.npz)
│   ├── run_benchmark.py            # Anggota 3: runner benchmark batch 8 metode & failure mode Pilar 3
│   └── mock_engine.py              # Helper simulasi ringan untuk pengembangan
├── app/
│   ├── streamlit_app.py            # Anggota 3: ANC Audio Sandbox interaktif (Streamlit)
│   ├── charts.py                   # Visualisasi Plotly interaktif (Before vs After)
│   ├── synced_player.py            # Pemutar audio sinkron
│   └── theme.py                    # Konfigurasi tampilan Streamlit
├── notebooks/
│   ├── 00_main_anc_psd.ipynb                # Notebook utama terpadu (§0-§9; mendukung mode core-only 9 / penuh 17 skenario)
│   ├── 01_anggota1_data_adc_acoustic.ipynb  # Audit dataset, SQNR/aliasing, dan batas fasa 90 deg
│   └── 02_najwan_algoritma_anc.ipynb        # Eksperimen dan interpretasi bagian Najwan, 2025B
├── tests/
│   ├── test_contracts.py           # Validasi skema Kontrak 2 (.npz) & Kontrak 3 (hasil algoritma)
│   ├── test_anggota1.py            # Unit test modul audio_loader, adc_simulator, acoustic_paths
│   ├── test_algorithms.py          # Skenario sintetis dan kriteria penerimaan Anggota 2
│   ├── test_adaptive_core.py       # Regresi guard, RLS, lintasan sekunder, dan data nyata
│   ├── test_static_filters.py      # Desain dan analisis filter statis
│   ├── test_novel_anc.py           # Kontrak algoritma inovasi
│   ├── test_anggota3.py            # Unit test metrik, visualisasi, dan runner benchmark Anggota 3
│   └── test_streamlit_app.py       # Pengujian helper & state Streamlit Sandbox
├── results/
│   ├── benchmark_summary.csv       # Ringkasan metrik benchmark 8 metode x 17 skenario
│   ├── failure_mode_phase.csv      # Hasil sapuan galat fasa Pilar 3A (S4)
│   ├── failure_mode_adc.csv        # Hasil sapuan degradasi ADC Pilar 3B (S5)
│   ├── figures/                    # Grafik laporan 300 DPI
│   ├── audio/                      # Sampel WAV before/after run konvergen (di-ignore Git)
│   └── audio_preview/              # Preview WAV sinyal target d[n] (di-ignore Git)
└── docs/
    ├── references/                 # Blueprint induk, rencana kerja, pedoman UAS, slide proposal
    ├── AUDIT_TEMUAN_DAN_REKOMENDASI.md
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

## 4. Panduan Instalasi, Mode Eksekusi & Perintah Proyek

### Instalasi Environment (Python 3.12 + `uv`)
```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### Mode Core-Only vs Mode Lengkap (Extended)
* **Mode Core-Only (9 skenario inti, langsung siap dari clone Git):** `data/scenarios/` berisi 6 skenario sekunder (`S1–S5`) dan 3 skenario primer lokal (`P1–P3`). Notebook utama [`notebooks/00_main_anc_psd.ipynb`](notebooks/00_main_anc_psd.ipynb) otomatis mendeteksi ketiadaan `data/scenarios_extended/` dan tetap berjalan penuh pada 9 skenario inti.
* **Mode Lengkap (17 skenario = 9 inti + 8 extended):** Tambahkan 8 paket di `data/scenarios_extended/` dengan mengunduh arsip dari [`data/LINK_DATA_RAW.txt`](data/LINK_DATA_RAW.txt) atau membangkitkannya ulang melalui `experiments\build_scenarios.py --extended`.

### Menjalankan Pipeline Data, Benchmark, Pengujian & Aplikasi
> **Arsip Dataset Mentah (`data_raw/` & `scenarios_extended/`):** File mentah berukuran besar (~830 MB Mode Extended) dikecualikan dari Git melalui `.gitignore`. Tautan arsip lengkap tersedia di [`data/LINK_DATA_RAW.txt`](data/LINK_DATA_RAW.txt) atau langsung melalui [Google Drive `data_raw/` Kelompok 10](https://drive.google.com/drive/folders/1SNF4-sMIj_Z1V7TTQYXt8c88asdmuIj1?usp=sharing).

1. **Unduh & kurasi dataset sekunder** (DEMAND 16k, ESC-50, LibriSpeech `test.clean`, MIT RIR):
   ```powershell
   .\.venv\Scripts\python.exe experiments\download_datasets.py --mode extended
   ```
2. **Bangun paket skenario `.npz`** (9 skenario inti `S1–S5` + `P1–P3`, serta 8 skenario extended dengan flag `--extended`):
   ```powershell
   .\.venv\Scripts\python.exe experiments\build_scenarios.py --extended
   ```
3. **Jalankan benchmark batch 8 metode & failure mode Pilar 3** (`results/`):
   ```powershell
   .\.venv\Scripts\python.exe experiments\run_benchmark.py --include-primary --include-extended
   ```
4. **Jalankan seluruh pengujian otomatis**:
   ```powershell
   .\.venv\Scripts\pytest.exe -v
   ```
5. **Jalankan ANC Audio Sandbox interaktif (Streamlit)**:
   ```powershell
   .\.venv\Scripts\streamlit.exe run app\streamlit_app.py
   ```

---

## Verifikasi dan Notebook Anggota 2 — Najwan Farhan Kusuma

Identitas: **25031554045, kelas 2025B**. Notebook
[`notebooks/02_najwan_algoritma_anc.ipynb`](notebooks/02_najwan_algoritma_anc.ipynb)
memuat metode, respons filter, eksperimen sintetis, sembilan skenario inti data nyata
(6 sekunder `S1–S5` + 3 primer lokal `P1–P3`), dan interpretasi hasil. Implementasi
algoritma tetap berada di `src/`.

Di Linux/WSL, siapkan Python dan jalankan seluruh pengujian:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

Di Windows gunakan `.venv\Scripts\python.exe`. Buka notebook melalui VS Code/Jupyter
dan pilih interpreter `.venv`. Runtime yang dibandingkan di notebook diukur setelah
pemanasan kompilasi Numba; pemanggilan pertama juga mencakup kompilasi.

LMS menggunakan pembaruan `w += 2 * mu * e * x_buf` sesuai rumus tugas.
Untuk mempertahankan besar pembaruan LMS versi sebelumnya, gunakan setengah nilai
`mu` lama. Konvensi langkah NLMS dan FxLMS tetap sama. RLS menerima orde integer
16–64 saja; nilai di luar rentang ditolak dengan `ValueError`.

`generate_dummy_anc_scenario()` di `tests/test_algorithms.py` menghasilkan delapan
kunci Kontrak 2, termasuk `s=0`, `fs` int64, dan metadata JSON. Impuls dimasukkan
ke referensi pada detik ke-5 sebelum lintasan primer; skala bersama menjaga
`d = h_p * x + s`, `max(abs(x)) <= 0.9`, dan `max(abs(d)) <= 1`.
`generate_dummy_anc_stress_scenario()` mempertahankan sinyal lama dengan impuls
2.5 langsung pada target; sinyal ini sengaja melampaui batas amplitudo Kontrak 2.
Seluruh ambang tes stress lama tetap dipertahankan.

Waktu konvergensi diukur sebagai akhir interval pertama yang mempertahankan
redaman minimal **15 dB selama 100 ms**, dinilai per blok 10 ms sebelum impuls.
Pada dummy Kontrak 2 seed 42, Subband mencapai target pada **0.41 s**, sedangkan
FxLMS default **1.69 s**; perbandingan juga diuji pada seed 7 dan 123. Pada sinyal
stress lama, hasilnya **0.15 s vs 0.11 s**, sehingga Subband lebih lambat untuk
target ini meskipun MSE pada 0.1–0.6 s lebih rendah. Keunggulan bergantung pada
skala amplitudo, sinyal, jumlah bobot, dan parameter; pengukuran ini bukan T90
terhadap kondisi tunak masing-masing algoritma.

Subband dan Robust VSS menggunakan normalisasi energi buffer (`1 + ||x_prime_buf||²`)
secara default agar langkah adaptasi tidak terlalu besar pada lintasan dengan gain tinggi.
`normalized=False` mengaktifkan kembali rumus pembaruan tanpa normalisasi.
Jika guard berhenti, residual dan MSE yang belum diproses bernilai `NaN`, dan
`diverged=True`; hasil itu tidak boleh dipakai untuk menghitung redaman seluruh klip.
Koordinat pole/zero tetap berupa bilangan kompleks; array sinyal dan respons riil
bertipe `float64`.

Keunggulan Subband harus dibaca bersama jumlah tap, delay filter bank, dan parameter
yang ditampilkan. Default `mu_bands=(0.005, 0.01, 0.005)` membatasi galat sisa adaptasi
pita rendah pada colored noise. Dibanding langkah pita rendah lama `0.015`, MSE
sinyal stress lama pada 0.1–0.6 detik turun dari `0.004101` menjadi `0.003500`, di bawah FxLMS
default (`0.003958`); redaman Subband pada 7–9.5 detik menjadi sekitar 28.2 dB.
Komprominya, MSE pada 0–0.1 detik naik dari sekitar `0.215` menjadi `0.394`.
Hasil ini berlaku untuk skenario sintetis seed 42 yang diuji, bukan jaminan
konvergensi lebih cepat pada semua sinyal atau seed.
Redaman pada skenario berucapan (`S3` dan `P1–P3`) dihitung terhadap `e - s` untuk memisahkan ucapan
bersih dari residual bising; rasio daya `d/e` saja bukan ukuran kualitas ucapan.
Notebook Anggota 2 memindai 9 paket inti di `data/scenarios/` (`S1–S5` dan `P1–P3`), sedangkan
8 skenario extended di `data/scenarios_extended/` dievaluasi di notebook utama (`notebooks/00_main_anc_psd.ipynb`)
dan benchmark batch bila tersedia.

---

## 5. Checklist Kepatuhan Pedoman UAS PSD
- [ ] **Penamaan File SIDIA:** Gunakan format baku `kelompok_10_Fathan_<jenis>_<kelas>` (misal `kelompok_10_Fathan_laporan_<kelas>.pdf`, `kelompok_10_Fathan_slide_<kelas>.pdf`, `kelompok_10_Fathan_video_<kelas>.mp4`).
- [ ] **Laporan Akhir (PDF):** Memuat struktur `(a) Pendahuluan`, `(b) Metode`, `(c) Hasil dan Diskusi`, `(d) Kesimpulan`, `(e) Referensi`, serta penjelasan **alur program** dan **listing code** lengkap yang sesuai dengan repositori GitHub.
- [ ] **Tautan Wajib:** Cantumkan tautan **GitHub** dan **YouTube** pada Laporan Akhir PDF **dan** Formulir Pendataan Proyek PSD.
- [ ] **Video Edukasi Beranimasi:** Durasi **5–10 menit**, memuat animasi/visualisasi grafis materi PSD (spektrum/audio *before–after*) serta **demo cara kerja kode** dari repositori GitHub.
- [ ] **Target *Code Freeze*:** **9 Desember 2026** (fokus penuh finalisasi laporan, video, slide, dan latihan Q&A 10–13 Desember 2026).
- [ ] **Batas Pengumpulan Final:** **Minggu, 13 Desember 2026 pukul 23.59 WIB** (SIDIA Pertemuan 16, GitHub, YouTube, dan Form Pendataan).
