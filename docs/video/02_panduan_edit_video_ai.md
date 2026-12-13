# Panduan Edit Video Pasca-Take untuk AI Agent (Anchor-Based Cue Sheet)

Dokumen ini menjadi spesifikasi teknis pasca-produksi untuk mengedit rekaman mentah tim Kelompok 10 menjadi video edukasi final yang memenuhi ketentuan UAS Pengolahan Sinyal Digital (durasi 5 sampai 10 menit, memuat animasi visualisasi konsep PSD, perbandingan audio *before vs after*, serta demo kode dan aplikasi).

---

## 1. Metodologi: Anchor-Based Cue Sheet (Tanpa Timestamp Statis)

Karena durasi bicara setelah *take* bergantung pada tempo masing-masing pembicara, potongan ulang, dan jeda napas, panduan ini **tidak memakai angka detik kaku** (seperti `01:12-01:35`). Sebagai gantinya, AI editor bekerja memakai metode **Anchor-Based Cue Matching** dalam 4 tahap:

1. **Kumpulkan Aset Mentah di `raw_footage/`:**
   Letakkan rekaman kamera anggota (`cam_01_fathan.mp4`, `cam_02_najwan.mp4`, `cam_03_irfan.mp4`) dan rekaman layar tanpa suara (`sc_01_repo_kode.mp4` sampai `sc_06_tab4_zplane.mp4`) dalam satu folder kerja.
2. **Ekstraksi Transkrip & Deteksi Transien Audio:**
   Jalankan *speech-to-text* dengan *word-level timestamps* (misalnya `faster-whisper` atau `whisper` ke JSON/SRT) pada seluruh klip kamera. Pada transisi `CUE-01` ke `CUE-02`, deteksi puncak transien singkat (jentikan jari Fathan) sebagai titik potong akurat di mana bising latar langsung dimatikan.
3. **Penguncian Cue Otomatis (`IN Trigger` sampai `OUT Trigger`):**
   AI editor mencocokkan frasa `IN Trigger` dan `OUT Trigger` pada tabel Master Cue Sheet di bawah terhadap JSON transkrip untuk mendapatkan `t_start` dan `t_end` nyata di timeline.
   - Jika pembicara mengulang kalimat (*retake*), ambil kemunculan frasa terakhir yang utuh dan bersih.
   - Buang jeda hening lebih dari 0,8 detik di awal/akhir kalimat, kecuali pada blok `[JEDA AUDIO 5 DETIK]` di `CUE-17` dan `CUE-18` (pada jeda tersebut, tahan *frame* atau putar klip layar/waveform selama tepat 5,0 detik agar audio demo `.wav` terdengar penuh).
4. **Render Animasi & Komposisi Final:**
   Render animasi vektor/grafik (via Manim, `matplotlib.animation`, atau HyperFrames) sesuai palet aplikasi Streamlit, sinkronkan dengan audio `.wav` asli dari `results/audio/` dan rekaman layar, lalu ekspor ke file final `kelompok_10_Fathan_video_<kelas>.mp4` (1920x1080, 30 fps, H.264, AAC 48 kHz).

---

## 2. Panduan Visual, Tipografi, & Audio Global

Seluruh elemen animasi dan *overlay* wajib mengikuti tema aplikasi `ANC Interactive Sandbox` (berbasis `DESIGN-spotify.md`):

| Peran Elemen | Kode Hex | Aturan Pemakaian |
| :--- | :--- | :--- |
| Latar Belakang Kanvas | `#121212` | Background utama seluruh scene animasi fullscreen |
| Panel / Kartu Metrik | `#181818` dan `#252525` | Kotak label rumus, badge angka, kartu perbandingan, bingkai PiP |
| Sinyal Bersih / Stabil / Pemenang | `#1ed760` | Gelombang `After ANC`, pole di dalam lingkaran satuan, skor naik |
| Bising / Divergen / Batas Kritis | `#f3727f` | Gelombang bising awal, kurva LMS/NLMS meledak, garis batas 90 derajat |
| Anti-Noise / Peringatan / Delay | `#ffa42b` | Gelombang anti-noise terbalik, peringatan kuantisasi 4-bit / clipping |
| Informasi / Subband / Spektrum | `#539df5` | Pita frekuensi Subband, grafik referensi, label lintasan RIR |
| Teks Utama & Sekunder | `#ffffff` / `#b3b3b3` | Judul dan angka memakai `#ffffff`; keterangan kecil memakai `#b3b3b3` |

### Aturan Pencampuran Audio (Wajib Ketat)
- **Normalisasi Dialog:** Ratakan seluruh suara pembicara ke `-14 LUFS` (puncak maksimum `-1.5 dBTP`) dan rapikan *room noise* ringan tanpa merusak kejernihan vokal.
- **Musik Latar (BGM):** Gunakan BGM instrumental lo-fi/ambient tenang pada `-30 dB` (turun ke `-36 dB` saat ada dialog).
- **Aturan BGM Mute (0%):** Pada `CUE-01` (hook bising), `CUE-17`, dan `CUE-18` (uji dengar *before vs after*), **matikan BGM 100%** mulai 0,5 detik sebelum audio diputar hingga 0,5 detik sesudahnya.
- **Integritas Audio Demo:** Ambil audio demo langsung dari berkas `.wav` di `results/audio/`, dilarang memproses ulang dengan filter/EQ/kompresor yang mengubah karakter asli hasil ANC.

---

## 3. Master Cue Sheet (`CUE-01` sampai `CUE-22`)

Daftar ini cocok 1-ke-1 dengan penanda `[CUE-XX]` pada `docs/video/01_skrip_take_video.md`.

### Segmen 1: Hook & Pembukaan (Fathan)

| Cue ID | IN Trigger (Harfiah di Skrip) | OUT Trigger (Harfiah di Skrip) | Layout & Komposisi | Spesifikasi Animasi, Visual, & Audio | Aset Repo / Generator |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `CUE-01` | `Bayangkan kamu lagi ikut rapat online penting` | `Bikin cepat lelah dan susah fokus, kan?` | `FULLSCREEN_CAM` + overlay spektrum merah di tepi bawah | **BGM MUTE.** Tumpuk bising `S1_stationary_office__before.wav` + `P2_primary_jalanan__before.wav` di bawah suara Fathan pada level sekitar `-12 dB` relatif terhadap vokal agar terasa mengganggu tetapi ucapan tetap jelas. Saat Fathan menjentikkan jari di akhir kalimat, tambah efek suara *snap/click* tipis dan potong bising mendadak ke hening total. | `results/audio/S1_stationary_office__before.wav`, `results/audio/P2_primary_jalanan__before.wav` |
| `CUE-02` | `Sekarang bandingkan kalau bising itu mendadak hilang` | `melawan bising dengan suara baru.` | `SPLIT_SCREEN` (kiri kamera Fathan, kanan animasi visual) | BGM mulai masuk pelan (`-30 dB`). Di panel kanan, munculkan teks besar `SUARA vs SUARA` dengan animasi dua gelombang berlawanan arah yang saling meredam hingga garis datar `#1ed760`. | Animasi Manim / HyperFrames |
| `CUE-03` | `Halo, kami Kelompok 10 dari S1 Sains Data FMIPA UNESA.` | `Bagaimana cara kerjanya?` | `FULLSCREEN_CAM` + `LOWER_THIRD`, lalu `FULLSCREEN_ANIM` | Tampilkan *lower-third* identitas bertiga (Fathan Faqrurozi, Najwan Farhan Kusuma, Muhammad Irfan Pratama, S1 Sains Data FMIPA UNESA). Saat kalimat batasan simulasi disebut, tampilkan kartu perbandingan jujur: `Simulasi Offline 16 kHz (Python)` versus `ANC Udara Real-Time (< 0,1 ms vs OS Buffer 10-50 ms)`. | Kartu teks `#181818` dengan aksen `#ffa42b` |

### Segmen 2: Konsep Dasar ANC, Filter Statis, & Fisika Akustik (Fathan)

| Cue ID | IN Trigger (Harfiah di Skrip) | OUT Trigger (Harfiah di Skrip) | Layout & Komposisi | Spesifikasi Animasi, Visual, & Audio | Aset Repo / Generator |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `CUE-04` | `Bunyi merambat sebagai gelombang dengan puncak dan lembah.` | `180 derajat ini disebut interferensi destruktif.` | `FULLSCREEN_ANIM` + `PIP_CAM_BOTTOM_RIGHT` | Animasi gelombang sinus bising (`#f3727f`, puncak `+1`) bergeser sejajar dengan gelombang anti-noise (`#ffa42b`, lembah `-1`). Ketika keduanya dijumlahkan di panel bawah, terbentuk garis nol datar (`#1ed760`) dengan label `Beda Fasa 180° = Interferensi Destruktif`. | Animasi Manim / `matplotlib.animation` |
| `CUE-05` | `Kenapa tidak pakai filter statis seperti FIR atau IIR saja?` | `tidak bisa memilah bising dari suara bicara.` | `FULLSCREEN_ANIM` + `PIP_CAM_BOTTOM_RIGHT` | Tampilkan grafik spektrum frekuensi: pita bising di `< 1 kHz` bertumpuk dengan pita ucapan manusia `85 Hz - 4 kHz`. Munculkan kartu hasil riil skenario klakson + ucapan (`S3_impulsive_horn_speech`): `Static-FIR-Bandstop: -5,20 dB` (berwarna `#f3727f`, tanda silang merah pada ikon mikrofon ucapan). | Data `results/benchmark_summary.csv` (baris `S3_impulsive_horn_speech`), `src/static_filters.py` |
| `CUE-06` | `Agar realistis, kami memodelkan fisika ruangan lewat konvolusi` | `sebelum bertemu di telinga pendengar.` | `FULLSCREEN_ANIM` + `PIP_CAM_BOTTOM_RIGHT` | Animasi diagram blok *Feedforward ANC*: titik `Ref Mic x[n]` melewati blok konvolusi `Primary Path h_p[n] (128 tap)` menuju `Error Mic d[n]`, sementara cabang bawah melewati filter adaptif `W(z)` dan `Secondary Path h_s[n] (64 tap)` menghasilkan `y'[n]`, lalu dikurangkan di simpul `e[n] = d[n] - y'[n]`. | `src/acoustic_paths.py`, `config.py` |
| `CUE-07` | `Semua audio kami seragamkan menjadi mono WAV 16 kilohertz berdurasi 10 detik.` | `bekerja lintas bahasa.` | `SPLIT_SCREEN` (kiri kamera, kanan infografis dataset) | Tampilkan *pill* spesifikasi `Mono WAV | 16 kHz | 10 Detik | Peak 0,9` serta pohon komposisi `17 Skenario`: DEMAND, ESC-50, LibriSpeech, MIT RIR, plus badge hijau `#1ed760` untuk `3 Skenario Primer Lokal (Bahasa Indonesia)`. | `data/scenarios/scenarios_summary.json` |

### Segmen 3: Cara Kerja Algoritma & Inovasi Pilar 1 (Najwan)

| Cue ID | IN Trigger (Harfiah di Skrip) | OUT Trigger (Harfiah di Skrip) | Layout & Komposisi | Spesifikasi Animasi, Visual, & Audio | Aset Repo / Generator |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `CUE-08` | `Saya Najwan akan membahas otaknya` | `lebih lambat dari FxLMS.` | `FULLSCREEN_CAM` + `LOWER_THIRD`, lalu `FULLSCREEN_ANIM` | Tampilkan *lower-third* `Najwan Farhan Kusuma - Core DSP & Adaptive ANC`. Lalu animasikan dua visual: (1) Lingkaran satuan Bidang Z dengan semua tanda `x` (pole) terkumpul di titik `(0, 0)` berwarna `#1ed760`; (2) Bar chart komparasi di `S1_stationary_office`: `LMS (-7,76 dB, Divergen)`, `NLMS (-22,34 dB, Divergen)`, dan perbandingan waktu `RLS (0,63 dtk)` vs `FxLMS (0,05 dtk)`. | `src/adaptive_core.py`, `results/benchmark_summary.csv` |
| `CUE-09` | `Solusinya adalah Filtered-x LMS atau FxLMS.` | `hanya dalam 0,05 detik.` | `FULLSCREEN_ANIM` + `PIP_CAM_BOTTOM_RIGHT` | Sorot jalur cabang bawah pada diagram blok ANC: sinyal `x[n]` masuk ke blok estimasi `h_s_hat[n]` menghasilkan `x'[n]` sebelum masuk ke kotak pembaruan bobot `w[n+1]`. Munculkan kartu hasil `#1ed760`: `FxLMS Kantor Stasioner: 16,74 dB | 0,05 dtk`. | `src/adaptive_core.py`, `results/figures/S1_stationary_office__psd_comparison.png` |
| `CUE-10` | `Sayangnya, FxLMS satu pita kewalahan di ruangan bergema panjang.` | `mengungguli FxLMS biasa di 8,57 desibel.` | `FULLSCREEN_ANIM` + `PIP_CAM_BOTTOM_RIGHT` | Animasi pemecahan spektrum oleh *3-Band FIR Linear-Phase Filter Bank* menjadi 3 jalur paralel: `Low (0-500 Hz)` biru `#539df5`, `Mid (500-2000 Hz)` oranye `#ffa42b`, dan `High (> 2000 Hz)` hijau `#1ed760`. Tampilkan grafik kurva belajar dan kartu hasil `S1_reverb_long_office`: `Subband-FxLMS: 12,30 dB` vs `FxLMS: 8,57 dB`. | `src/novel_anc.py`, `results/figures/S1_reverb_long_office__learning_curves.png` |
| `CUE-11` | `Modifikasi kedua untuk kondisi ekstrem` | `tanpa merusak suara vokal.` | `FULLSCREEN_ANIM` + `PIP_CAM_BOTTOM_RIGHT` | Animasikan gelombang tenang yang tiba-tiba dihantam lonjakan tajam (ikon klakson + gelombang ucapan). Tampilkan kurva fungsi `tanh` memotong puncak ekstrem (*soft-clipping*) dengan 3 label komponen: `VSS Brake`, `tanh Clipping`, dan `Leaky γ`. | `src/novel_anc.py` |

### Segmen 4: Stress Test & Batas Kegagalan ANC (Fathan)

| Cue ID | IN Trigger (Harfiah di Skrip) | OUT Trigger (Harfiah di Skrip) | Layout & Komposisi | Spesifikasi Animasi, Visual, & Audio | Aset Repo / Generator |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `CUE-12` | `Bagian paling krusial adalah menguji kapan ANC gagal total.` | `menjadi interferensi konstruktif.` | `FULLSCREEN_ANIM` + `PIP_CAM_BOTTOM_RIGHT` | Animasi vektor fasa berputar dari `0°` ke `90°` (zona hijau `#1ed760`, saling melemahkan) lalu melewati garis merah `90°` menuju `120°` (zona merah `#f3727f`, gelombang bergabung menjadi dua kali lebih tinggi). | Animasi Manim / `matplotlib.animation` |
| `CUE-13` | `Di skenario S4, kami menggeser galat fasa dari 0 sampai 120 derajat.` | `tetap terkendali tanpa divergen di minus 0,25 desibel.` | `FULLSCREEN_ANIM` + `PIP_CAM_BOTTOM_RIGHT` | Tampilkan grafik sapuan fasa S4 beranimasi titik demi titik: `0° (15,43 dB)` -> `90° (11,01 dB)` -> `105° (3,33 dB)` -> `120°`: garis `FxLMS (-17,69 dB)` dan `Subband (-21,02 dB)` jatuh ke zona merah bertanda `DIVERGEN`, sementara garis `Robust-VSS-Leaky-FxLMS (-0,25 dB)` bertahan stabil di dekat garis nol. | `results/failure_mode_phase.csv`, `results/figures/phase_failure_curve.png` |
| `CUE-14` | `Kami juga menguji batas perangkat keras ADC di skenario S5.` | `melonjak dari minus 262,2 ke minus 15,1 desibel.` | `FULLSCREEN_ANIM` + `PIP_CAM_BOTTOM_RIGHT` | Split visual 2 panel: kiri animasi tangga kuantisasi yang semakin kasar dari `16-bit (SQNR 83,31 dB)` turun ke `4-bit (SQNR 11,06 dB)` dengan redaman `7,40 dB`; kanan perbandingan spektrum 4 kHz: dengan *Anti-Aliasing* (`-262,2 dB`) versus tanpa *Anti-Aliasing* (`-15,1 dB`, muncul pantulan spektrum merah). | `src/adc_simulator.py`, `results/failure_mode_adc.csv`, `results/figures/adc_degradation.png` |

### Segmen 5: Demo Kode Program, Aplikasi Streamlit, & Uji Dengar (Irfan)

| Cue ID | IN Trigger (Harfiah di Skrip) | OUT Trigger (Harfiah di Skrip) | Layout & Komposisi | Spesifikasi Animasi, Visual, & Audio | Aset Repo / Generator |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `CUE-15` | `Saya Irfan akan mendemokan kode GitHub dan aplikasi Streamlit kami.` | `Semuanya terhubung ke app/streamlit_app.py.` | `SCREENCAST_DEMO` + `LOWER_THIRD` + `PIP_CAM_BOTTOM_RIGHT` | Tampilkan *lower-third* `Muhammad Irfan Pratama - Benchmark & Streamlit Sandbox`. Putar screencast `sc_01_repo_kode.mp4` yang menyorot struktur folder `src/` (`acoustic_paths.py`, `adc_simulator.py`, `static_filters.py`, `adaptive_core.py`, `novel_anc.py`) lalu berpindah ke `app/streamlit_app.py`. | `raw_footage/sc_01_repo_kode.mp4`, `src/*.py`, `app/streamlit_app.py` |
| `CUE-16` | `Di tab pertama, Live ANC Studio` | `Pasang earphone kalian dan dengarkan bedanya.` | `SCREENCAST_DEMO` + `PIP_CAM_BOTTOM_RIGHT` | Putar screencast `sc_02_tab1_live.mp4` saat kursor memilih `S1_stationary_office`, memilih `FxLMS`, dan menekan tombol `Jalankan ANC`. Tambahkan banner kecil di atas layar: `Gunakan Earphone untuk Uji Dengar Before vs After`. | `raw_footage/sc_02_tab1_live.mp4` |
| `CUE-17` | `Ini suara bising kantor sebelum ANC.` | `area energi rendah yang terang langsung meredup.` | `AUDIO_COMPARE_OVERLAY` + `SCREENCAST_DEMO` + `PIP_CAM_BOTTOM_RIGHT` | **BGM MUTE penuh di seluruh Cue ini.** Sinkronkan splice internal berikut:<br>1. Setelah ucapan *"Ini suara bising kantor sebelum ANC."*, tampilkan badge merah `BEFORE (d[n])` + waveform bergerak dan putar 5 detik `results/audio/S1_stationary_office__before.wav`.<br>2. Setelah ucapan *"Dan ini hasilnya setelah diproses FxLMS."*, ubah badge menjadi hijau `#1ed760` `AFTER FxLMS (e[n])` dan putar 5 detik `results/audio/S1_stationary_office__FxLMS__after.wav`.<br>3. Saat Irfan lanjut bicara *"Suara dengung rendahnya..."*, zoom screencast ke grafik `Welch PSD` dan `Spektrogram STFT` (atau overlay `S1_stationary_office__spectrogram.png`). | `results/audio/S1_stationary_office__before.wav`, `results/audio/S1_stationary_office__FxLMS__after.wav`, `results/figures/S1_stationary_office__psd_comparison.png`, `results/figures/S1_stationary_office__spectrogram.png` |
| `CUE-18` | `Sekarang dengarkan rekaman jalanan lokal` | `FIR statis malah turun ke minus 4,20 desibel dengan STOI 0,38.` | `AUDIO_COMPARE_OVERLAY` + `SCREENCAST_DEMO` + `PIP_CAM_BOTTOM_RIGHT` | **BGM MUTE penuh di seluruh Cue ini.** Gunakan screencast `sc_03_tab1_primer.mp4` pada skenario `P2_primary_jalanan`.<br>1. Setelah nama skenario disebut, putar 5 detik `results/audio/P2_primary_jalanan__before.wav` dengan label merah `BEFORE (Jalanan Lokal + Ucapan ID)`.<br>2. Setelah ucapan *"Ini hasilnya setelah FxLMS meredam bising jalanan."*, putar 5 detik `results/audio/P2_primary_jalanan__FxLMS__after.wav` dengan label hijau `AFTER FxLMS`.<br>3. Saat Irfan menyebut angka metrik, munculkan kartu perbandingan besar: `FxLMS: +5,28 dB (STOI 0,52)` vs `Static-FIR: -4,20 dB (STOI 0,38)`. | `raw_footage/sc_03_tab1_primer.mp4`, `results/audio/P2_primary_jalanan__before.wav`, `results/audio/P2_primary_jalanan__FxLMS__after.wav` |
| `CUE-19` | `Di tab kedua, Multi-Method Benchmark` | `lengkap dengan slider delay, 4 bit ADC, dan anti-aliasing.` | `SCREENCAST_DEMO` + `PIP_CAM_BOTTOM_RIGHT` | BGM masuk lagi (`-30 dB`). Putar `sc_04_tab2_benchmark.mp4` (kurva belajar MSE + tabel komparasi 4 metode) pada paruh pertama, lalu transisi cepat ke `sc_05_tab3_failure.mp4` saat Irfan menyebut Tab 3 dan mengklik tombol `Jalankan sweep fasa` serta menggeser slider delay dan 4-bit ADC. | `raw_footage/sc_04_tab2_benchmark.mp4`, `raw_footage/sc_05_tab3_failure.mp4` |
| `CUE-20` | `Di tab keempat, Filter and Z-Plane Inspector` | `serta respons tiga pita filter bank.` | `SCREENCAST_DEMO` + `PIP_CAM_BOTTOM_RIGHT` | Putar screencast `sc_06_tab4_zplane.mp4` yang menampilkan diagram *Pole-Zero* bidang Z dan grafik respons magnitudo *Filter Bank Analisis 3 Pita*. Sorot kotak zoom pada lingkaran satuan `|z| = 1`. | `raw_footage/sc_06_tab4_zplane.mp4` |

### Segmen 6: Ringkasan Temuan & Penutup (Najwan, Irfan, Fathan)

| Cue ID | IN Trigger (Harfiah di Skrip) | OUT Trigger (Harfiah di Skrip) | Layout & Komposisi | Spesifikasi Animasi, Visual, & Audio | Aset Repo / Generator |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `CUE-21` | `Kesimpulan eksperimen kami, tidak ada satu algoritma untuk semua kondisi` | `resolusi ADC dan filter anti-aliasing yang cukup.` | `SPLIT_SCREEN` (kamera bergantian Najwan -> Irfan di kiri, rangkuman kartu di kanan) | Tampilkan *heatmap* atau ringkasan 3 kartu keunggulan: `FxLMS (Bising Konstan)`, `Subband-FxLMS (Gema Panjang)`, `Robust-VSS-Leaky (Impuls & Fasa Ekstrem)`, ditambah syarat perangkat keras `Galat Fasa < 90° & Anti-Aliasing`. | `results/figures/aggregate_attenuation_heatmap.png` |
| `CUE-22` | `Seluruh kode, dataset terkurasi, dan aplikasi Streamlit` | `sampai jumpa di sesi presentasi!` | `FULLSCREEN_CAM` + *End-Card Overlay* | Kamera Fathan di kiri/tengah, munculkan kartu penutup elegan di kanan berisi nama tim (Fathan Faqrurozi, Najwan Farhan Kusuma, Muhammad Irfan Pratama), Kelompok 10 S1 Sains Data FMIPA UNESA, dan penunjuk `Cek Tautan GitHub di Deskripsi`. Naikkan BGM sedikit ke `-22 dB` lalu *fade-out* 2 detik di akhir. | Logo / Identitas Kelompok 10 |

---

## 4. Checklist Rekaman Sebelum Masuk ke AI Editor (`raw_footage/`)

Pastikan seluruh file mentah berikut sudah dikumpulkan di folder `raw_footage/` sebelum memulai proses editing otomatis:

### A. Rekaman Kamera Anggota (1920x1080, 30 fps, Audio Jernih)
- `raw_footage/cam_01_fathan.mp4`: `CUE-01` sampai `CUE-07`, `CUE-12` sampai `CUE-14`, dan `CUE-22`.
- `raw_footage/cam_02_najwan.mp4`: `CUE-08` sampai `CUE-11` dan bagian Najwan pada `CUE-21`.
- `raw_footage/cam_03_irfan.mp4`: `CUE-15` sampai `CUE-20` dan bagian Irfan pada `CUE-21`.

### B. Rekaman Layar Terpisah (1920x1080, 30 fps, Zoom Browser 110%, Tanpa Audio Mic)
1. `raw_footage/sc_01_repo_kode.mp4` (durasi 15 sampai 20 detik): Buka folder `src/` di editor kode, klik sekilas `src/adaptive_core.py`, `src/novel_anc.py`, lalu buka `app/streamlit_app.py`.
2. `raw_footage/sc_02_tab1_live.mp4` (durasi 25 sampai 30 detik): Buka Tab `Live ANC Studio`, pilih preset `S1_stationary_office`, pilih metode `FxLMS`, klik `Jalankan ANC`, arahkan kursor ke *Audio Deck* (`Before` dan `After ANC`), lalu gulir ke grafik `Welch PSD` dan `Spektrogram STFT`.
3. `raw_footage/sc_03_tab1_primer.mp4` (durasi 25 sampai 30 detik): Masih di Tab 1, ubah preset ke `P2_primary_jalanan`, jalankan `FxLMS`, sorot kartu KPI (`5.28 dB` dan `STOI`) serta *Audio Deck*.
4. `raw_footage/sc_04_tab2_benchmark.mp4` (durasi 15 sampai 20 detik): Buka Tab `Multi-Method Benchmark`, bandingkan `FxLMS`, `Subband-FxLMS`, dan `Robust-VSS-Leaky-FxLMS` pada `S1_reverb_long_office` atau `S3_impulsive_horn_speech`, tampilkan tabel dan kurva belajar MSE.
5. `raw_footage/sc_05_tab3_failure.mp4` (durasi 20 sampai 25 detik): Buka Tab `Failure Mode & ADC Stress Lab`, klik `Jalankan sweep fasa` pada skenario S4, tampilkan kurva jatuh melewati 90 derajat, lalu gulir ke `Konsol Stress Interaktif` dan gerakkan slider fasa/bit-depth ke 4-bit.
6. `raw_footage/sc_06_tab4_zplane.mp4` (durasi 15 sampai 20 detik): Buka Tab `Filter & Z-Plane Inspector`, tampilkan `Diagram Pole-Zero Bidang Z` dan `Filter Bank Analisis 3 Pita`.

---

## 5. Prompt Siap Pakai untuk AI Video Editing Agent

Saat seluruh file di `raw_footage/` sudah lengkap, berikan instruksi di bawah ini ke AI agent yang bertugas mengedit video:

```text
Tolong edit dan rakit video UAS PSD Kelompok 10 hingga siap unggah ke `kelompok_10_Fathan_video_<kelas>.mp4` (1920x1080, 30 fps, H.264, AAC 48 kHz, target durasi akhir 7,5 sampai 8,5 menit, wajib di rentang 5 sampai 10 menit).

Gunakan acuan berikut:
1. Naskah dialog: `docs/video/01_skrip_take_video.md`
2. Master Cue Sheet & aturan visual/audio: `docs/video/02_panduan_edit_video_ai.md`
3. Rekaman mentah kamera dan screencast: `raw_footage/`
4. Aset audio asli dan grafik proyek: `results/audio/`, `results/figures/`, dan `results/*.csv`

Langkah kerja wajib:
1. Transkrip semua rekaman kamera (`cam_01_fathan.mp4`, `cam_02_najwan.mp4`, `cam_03_irfan.mp4`) menggunakan speech-to-text word-level timestamp untuk mencocokkan frasa `IN Trigger` dan `OUT Trigger` setiap Cue (`CUE-01` sampai `CUE-22`).
2. Potong pengulangan kalimat yang gagal dan jeda hening berlebih, kecuali pada titik `[JEDA AUDIO 5 DETIK]` di `CUE-17` dan `CUE-18` (sisipkan audio `.wav` asli selama 5 detik penuh dengan BGM dimatikan 100%).
3. Render seluruh animasi konsep PSD (`CUE-02`, `CUE-04` sampai `CUE-14`) memakai palet warna `#121212`, `#181818`, `#1ed760`, `#f3727f`, `#ffa42b`, dan `#539df5` agar seragam dengan tampilan aplikasi Streamlit.
4. Sinkronkan screencast `sc_01` sampai `sc_06` ke `CUE-15` sampai `CUE-20` dengan pembicara sebagai Picture-in-Picture di kanan bawah.
5. Verifikasi hasil akhir: cek tidak ada audio clipping, dialog seimbang di -14 LUFS, durasi akhir 5 sampai 10 menit, dan seluruh angka metrik di layar sama persis dengan tabel pada `02_panduan_edit_video_ai.md`.
```
