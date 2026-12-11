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
| 2 | **Najwan Farhan Kusuma** *(Anggota 2, kelas 2025B)* | `25031554045` | *Core DSP & Adaptive ANC Algorithm Developer* |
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
│   ├── acoustic_paths.py           # Anggota 1: RIR loader, konvolusi P(z)/S(z), phase error & delay
│   ├── static_filters.py           # Anggota 2: desain FIR/IIR dan analisis respons/pole-zero
│   ├── adaptive_core.py            # Anggota 2: LMS, NLMS, RLS, FxLMS dengan Numba
│   ├── novel_anc.py                # Anggota 2: Subband FxLMS dan Robust VSS-Leaky FxLMS
│   ├── metrics.py                  # Anggota 3: attenuation, ΔSNR, PSD band, T90, STOI, LSD
│   └── visualizer.py               # Anggota 3: 7+ plot publikasi 300 DPI + filter bank
├── experiments/
│   ├── download_datasets.py        # Anggota 1: akuisisi hemat kuota DEMAND, ESC-50, LibriSpeech, MIT RIR
│   ├── build_scenarios.py          # Anggota 1: generator paket skenario Kontrak 2 (.npz)
│   ├── mock_engine.py              # Anggota 3: engine dummy Kontrak 3 untuk Hari 1
│   └── run_benchmark.py            # Anggota 3: batch 6 skenario x 8 metode + failure mode
├── app/
│   └── streamlit_app.py            # Anggota 3: ANC Interactive Sandbox (4 tab)
├── notebooks/
│   └── 01_anc_terpadu.ipynb              # Data, ADC, akustik, algoritma ANC, dan interpretasi
├── tests/
│   ├── test_contracts.py           # Validasi skema Kontrak 2 (.npz) & Kontrak 3 (hasil algoritma)
│   ├── test_anggota1.py            # Unit test modul audio_loader, adc_simulator, acoustic_paths
│   ├── test_algorithms.py          # Skenario sintetis dan kriteria penerimaan Anggota 2
│   ├── test_adaptive_core.py       # Regresi guard, RLS, lintasan sekunder, dan data nyata
│   ├── test_static_filters.py      # Desain dan analisis filter statis
│   ├── test_novel_anc.py            # Kontrak algoritma inovasi
│   └── test_anggota3.py            # Mock engine, metrik, visualizer, dan benchmark
├── results/
│   ├── benchmark_summary.csv       # Tabel metrik semua skenario x metode
│   ├── failure_mode_phase.csv      # Sweep galat fasa S4 (Pilar 3A)
│   ├── failure_mode_adc.csv        # Sweep bit-depth & aliasing S5 (Pilar 3B)
│   ├── figures/                    # Grafik PNG 300 DPI untuk laporan
│   ├── audio/                      # WAV before/after (di-ignore Git)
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

## Verifikasi dan Notebook Anggota 2 — Najwan Farhan Kusuma

Identitas: **25031554045, kelas 2025B**. Notebook
[`notebooks/01_anc_terpadu.ipynb`](notebooks/01_anc_terpadu.ipynb)
menggabungkan audit data, ADC, dan lintasan akustik Anggota 1 dengan metode,
respons filter, eksperimen sintetis, skenario data nyata, dan interpretasi Anggota 2.
Jalankan **Restart Kernel and Run All** untuk mengeksekusi seluruh bagian berurutan. Implementasi algoritma tetap berada di `src/`.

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
Redaman pada S3 dihitung terhadap `e - s` untuk memisahkan ucapan
bersih dari residual bising; rasio daya `d/e` saja bukan ukuran kualitas ucapan.
Data primer dan skenario extended yang belum tersedia tidak diklaim sudah diuji.

---

## 5. Evaluasi, Visualisasi & Streamlit — Muhammad Irfan Pratama (`2501554135`)

Modul Anggota 3 dapat diuji mandiri memakai `experiments/mock_engine.py` sebelum
modul Anggota 1–2 siap, lalu langsung memakai skenario `.npz` dan algoritma asli.

### Perintah utama

```bash
# 1. Seluruh test (Kontrak + Anggota 1-3)
python -m pytest -q

# 2. Benchmark 6 skenario core x 8 metode + failure-mode phase/ADC
python experiments/run_benchmark.py

# 3. Ikutkan skenario extended dan data primer yang sudah terekam
python experiments/run_benchmark.py --include-extended --include-primary

# 4. Jalankan ANC Interactive Sandbox
streamlit run app/streamlit_app.py
```

### Keluaran benchmark (`results/`)

| File | Isi |
| :--- | :--- |
| `benchmark_summary.csv` | Satu baris per skenario x metode: attenuation, ΔSNR, redaman per pita PSD, T90, STOI, LSD, final MSE, runtime, status divergen. |
| `failure_mode_phase.csv` | Sweep galat fasa `h_s_hat` pada S4 untuk sudut `0°–120°`. |
| `failure_mode_adc.csv` | Sweep kuantisasi `16–4 bit` dan downsampling `8/4 kHz` dengan/tanpa anti-aliasing. |
| `figures/*.png` | Learning curve, PSD, spektrogram, waveform, heatmap, phase-failure, dan ADC-degradation 300 DPI. |
| `audio/*.wav` | Sampel before/after per skenario dan metode (di-ignore Git). |

### Metrik yang dipakai

`hitung_redaman` memakai rasio daya `(d-s)` terhadap `(e-s)`; `hitung_delta_snr`
melaporkan `SNR_out - SNR_in`; `hitung_redaman_psd_pita` memakai Welch PSD pada
pita `20–500`, `500–2000`, dan `2000–8000 Hz`; `hitung_waktu_konvergensi_ms` melaporkan
T90 dari MSE yang dihaluskan dan bertahan di bawah ambang selama 100 ms; `hitung_kualitas_suara` melaporkan STOI dan LSD STFT.
Nama Inggris lama (`calc_noise_attenuation`, `calc_delta_snr`, `calc_bandwise_psd_attenuation`,
`calc_convergence_time_ms`, `calc_speech_quality`) tetap tersedia sebagai alias kompatibilitas.
Metrik memotong sinyal pada sampel non-finite pertama sehingga run yang divergen
tidak crash dan tetap dapat dilaporkan bersama status `diverged=True`.

### Catatan hasil benchmark data sekunder

Pada lintasan sekunder nyata, LMS/NLMS fullband tanpa *filtered-x* dapat divergen
(guard aktif, `diverged=True`) dan dilaporkan apa adanya sebagai baseline pembanding.
FxLMS, Subband-FxLMS, dan Robust VSS-Leaky-FxLMS tetap stabil dan memberi redaman
dominan di pita rendah, konsisten dengan sifat ANC broadband. Sweep fasa menunjukkan
FxLMS mulai kehilangan redaman di sekitar `105°` dan divergen pada `120°`, sedangkan
Robust VSS tetap stabil meski redamannya menurun.

### Koreksi evaluasi dan batas interpretasi

Benchmark default mengekspor WAV melalui `tulis_audio_hasil`, terpisah dari flag
`simpan_audio`. Tes regresi memeriksa ekspor dan pembacaan kembali WAV.

Sweep ADC memakai S5 (fallback ke skenario fasa jika S5 tidak dipilih). Kuantisasi
atau downsampling hanya mengubah referensi yang diterima pengendali; target akustik
`d` dan ucapan bersih `s` tetap asli, sama seperti tab stress aplikasi. Kolom
`scenario` dan `adc_model` pada CSV mencatat model tersebut. Downsampling direkonstruksi
ke 16 kHz sebelum ANC: ini simulasi degradasi referensi, bukan pengendali yang berjalan
langsung pada 4/8 kHz. Angka sweep ADC lama tidak sebanding langsung karena sebelumnya
runner membangun ulang target dari referensi yang sudah terdegradasi dan memakai S4.

T90 sekarang dilaporkan pada akhir interval pertama yang mempertahankan ambang
penurunan 90% selama 100 ms, termasuk waktu jendela smoothing 2 ms. Data dipotong
pada sampel non-finite pertama tanpa menyambung potongan waktu. `inf` berarti syarat
tidak tercapai atau metrik tidak berlaku. Metrik ini tetap bergantung pada level
awal/akhir klip; bukan ukuran pemulihan lokal setelah transisi atau impuls.

Pada enam skenario core dengan parameter default, FxLMS memberi redaman keseluruhan
tertinggi; hasil ini tidak membuktikan keunggulan universal metode tertentu.
Subband memakai 224 bobot adaptif, filter bank 129 tap, dan normalisasi langkah;
FxLMS memakai 64 bobot tanpa normalisasi langkah. Filter statis memproses `d`
secara langsung sebagai baseline pemrosesan audio, bukan pengendali melalui
lintasan sekunder. Perbandingan dengan anggaran bobot setara, penyetelan parameter
pada data terpisah, dan metrik pemulihan lokal masih diperlukan untuk klaim
keunggulan arsitektur. Runtime runner mencakup overhead pemanggilan pertama,
termasuk pemuatan/kompilasi Numba; jangan gunakan satu run sebagai uji kecepatan adil.

---

## 6. Checklist Kepatuhan Pedoman UAS PSD
- [ ] **Penamaan File SIDIA:** Gunakan format baku `kelompok_10_Fathan_<jenis>_<kelas>` (misal `kelompok_10_Fathan_laporan_<kelas>.pdf`, `kelompok_10_Fathan_slide_<kelas>.pdf`, `kelompok_10_Fathan_video_<kelas>.mp4`).
- [ ] **Laporan Akhir (PDF):** Memuat struktur `(a) Pendahuluan`, `(b) Metode`, `(c) Hasil dan Diskusi`, `(d) Kesimpulan`, `(e) Referensi`, serta penjelasan **alur program** dan **listing code** lengkap yang sesuai dengan repositori GitHub.
- [ ] **Tautan Wajib:** Cantumkan tautan **GitHub** dan **YouTube** pada Laporan Akhir PDF **dan** Formulir Pendataan Proyek PSD.
- [ ] **Video Edukasi Beranimasi:** Durasi **5–10 menit**, memuat animasi/visualisasi grafis materi PSD (spektrum/audio *before–after*) serta **demo cara kerja kode** dari repositori GitHub.
- [ ] **Target *Code Freeze*:** **9 Desember 2026** (fokus penuh finalisasi laporan, video, slide, dan latihan Q&A 10–13 Desember 2026).
- [ ] **Batas Pengumpulan Final:** **Minggu, 13 Desember 2026 pukul 23.59 WIB** (SIDIA Pertemuan 16, GitHub, YouTube, dan Form Pendataan).
