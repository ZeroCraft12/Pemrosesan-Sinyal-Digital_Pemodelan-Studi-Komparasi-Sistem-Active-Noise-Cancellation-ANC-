# Konteks Lengkap & Blueprint Induk Proyek UAS Pengolahan Sinyal Digital (PSD)

Dokumen ini adalah *single source of truth* (referensi induk menyeluruh) yang merangkum seluruh konteks akademik, ilmiah, arsitektural, matematis, data, dan rekayasa perangkat lunak untuk proyek UAS mata kuliah Pengolahan Sinyal Digital.

---

## 1. Identitas Proyek & Tim

* **Mata Kuliah:** Pengolahan Sinyal Digital (PSD) — Kategori Topik **8. Teknik analisis dan manipulasi sinyal digital pada studi kasus nyata (Audio)**
* **Program Studi / Institusi:** S1 Sains Data, FMIPA, Universitas Negeri Surabaya (UNESA)
* **Tahun Akademik:** Gasal 2026/2027
* **Judul Proyek:** *Pemodelan & Studi Komparasi Sistem Active Noise Cancellation (ANC) Digital Berbasis Hybrid Subband & Robust VSS-FxLMS pada Bising Lingkungan Nyata*
* **Anggota Kelompok & Peran Teknis:**
  1. **Fathan Faqrurozi (NIM Akhir: 107)** — *Data, Preprocessing, Acoustic Path & ADC Stress Engineer*
  2. **Najwan Farhan Kusuma (NIM Akhir: 045)** — *Core DSP & Adaptive ANC Algorithm Developer*
  3. **Muhammad Irfan Pratama (NIM Akhir: 135)** — *Evaluation Metrics, Visualization, Benchmark & Streamlit Sandbox Developer*
* **Batas Pengumpulan Final:** Minggu, 13 Desember 2026 Pukul 23.59 WIB (SIDIA Pertemuan 16, GitHub, dan YouTube)
* **Target *Code Freeze* Teknis:** 9 Desember 2026

---

## 2. Latar Belakang, Tujuan, Manfaat & Batasan Ruang Lingkup

### 2.1 Latar Belakang Masalah
Kebisingan di lingkungan sehari-hari (dengung AC/kipas, lalu lintas, keramaian kafe, klakson) bersifat dinamis (*non-stationary*), memiliki sebaran energi tidak merata (*colored noise*, kuat di frekuensi rendah $< 1\text{ kHz}$), dan sering tumpang tindih dengan pita frekuensi suara manusia ($85\text{ Hz}\text{--}4\text{ kHz}$).

Filter digital konvensional (FIR maupun IIR statis) memiliki koefisien tetap (*time-invariant*). Apabila digunakan untuk membuang bising yang berpindah frekuensi atau bertumpuk dengan ucapan manusia, filter statis gagal mengikuti perubahan bising dan justru merusak kejernihan vokal. Teknologi **Active Noise Cancellation (ANC)** mengatasi hal ini dengan memanfaatkan prinsip **interferensi destruktif**: membangkitkan gelombang *anti-noise* beramplitudo setara dan berfasa terbalik $180^\circ$ secara adaptif di setiap sampel waktu guna membatalkan bising.

Meskipun demikian, implementasi ANC standar (LMS/FxLMS *fullband*) masih menyisakan tiga persoalan nyata: konvergensi lambat pada *colored noise*, rawan divergen saat muncul bising impulsif (klakson) atau *double-talk* ucapan manusia, serta sangat sensitif terhadap galat estimasi fasa lintasan sekunder ($> 90^\circ$) dan keterbatasan resolusi perangkat keras ADC.

### 2.2 Rumusan Masalah
1. **RM1 (Statis vs Adaptif & Fullband):** Bagaimana perbandingan performa redaman, kecepatan konvergensi, dan beban komputasi antara filter statis (FIR Window, IIR Bilinier) dan filter adaptif *fullband* (LMS, NLMS, RLS, FxLMS) pada bising lingkungan nyata?
2. **RM2 (Efektivitas Modifikasi):** Sejauh mana **Hybrid 3-Band Subband-FxLMS** mempercepat konvergensi pada *colored noise*, serta sejauh mana **Robust VSS & Leaky-FxLMS** menjaga kestabilan dan kejernihan ucapan (STOI) saat terjadi bising impulsif dan *double-talk*?
3. **RM3 (Batas Stabilitas Fasa & Latensi):** Bagaimana dinamika kegagalan sistem ANC saat galat estimasi fasa *Secondary Path* mendekati dan melewati batas kritis $90^\circ$ serta saat terjadi *delay* latensi tambahan?
4. **RM4 (Sensitivitas Akuisisi ADC):** Seberapa besar penurunan *bit-depth* kuantisasi ($16\text{-bit} \to 4\text{-bit}$) dan *downsampling* tanpa *anti-aliasing filter* menurunkan batas redaman maksimum ANC?

### 2.3 Manfaat Proyek
* **Manfaat Rekayasa (Praktis):** Menyediakan kerangka simulasi dan *engineering benchmark* objektif sebelum algoritma ANC ditanamkan ke perangkat keras (TWS, *headphone*, telekonferensi), lengkap dengan peta batas toleransi fasa dan spesifikasi minimum ADC.
* **Manfaat Sains Data:** Membuktikan efektivitas pra-pemrosesan audio adaptif dalam menjaga informasi ucapan (melalui metrik objektif $\Delta\text{SNR}$, LSD, dan STOI — bersifat *language-agnostic*, valid untuk bahasa Inggris maupun Indonesia).
* **Manfaat Akademik & Edukasi:** Menjembatani teori abstrak PSD (konvolusi, *Pole-Zero* Bidang Z, Nyquist/*aliasing*, FIR/IIR) dengan studi kasus nyata melalui aplikasi *ANC Sandbox* interaktif dan video beranimasi.

### 2.4 Batasan Ruang Lingkup (Transparansi Ilmiah)
Proyek ini secara eksplisit diposisikan sebagai **Simulasi dan Analisis Komputasional ANC Offline / Frame-by-Frame Berbasis Sinyal Audio Nyata** menggunakan Python (ekosistem NumPy, SciPy, Librosa). Proyek ini **bukan** prototipe perangkat keras ANC *real-time* di udara lewat speaker laptop, sebab latensi *audio buffer* sistem operasi ($10\text{--}50\text{ ms}$) secara fisik jauh melampaui syarat latensi ANC udara ($< 0.1\text{ ms}$) pada chip DSP khusus. Batasan fisik latensi tersebut justru dibuktikan secara matematis pada eksperimen Pilar 3.

---

## 3. Arsitektur 4 Pilar Novelty

| Pilar | Fokus Kebaruan | Implementasi Konkret |
| :--- | :--- | :--- |
| **Pilar 1: Metodologi** | Peningkatan algoritma dari *fullband* standar | **Hybrid 3-Band Subband-FxLMS** (memakai *FIR Linear-Phase Filter Bank* untuk memecah spektrum *colored noise*) + **Robust VSS & Leaky-FxLMS** (rem adaptasi otomatis berbasis rasio energi + *soft-clipping* $\tanh$ terhadap klakson & *double-talk*). |
| **Pilar 2: Data & Fisika Nyata** | Evaluasi pada kondisi akustik realistis | Kombinasi **data sekunder terkurasi** (~75%: DEMAND 16k, ESC-50, LibriSpeech, MIT RIR) dan **data primer rekaman lokal** (~25%: bising lingkungan sekitar + ucapan bahasa Indonesia, dimasukkan lewat *slot plug-in*), melewati *Room Impulse Response* nyata. |
| **Pilar 3: Pemetaan *Failure Mode*** | Pembuktian sistematis titik kegagalan ANC | *Stress test* galat fasa $\hat{S}(z)$ dari $0^\circ$ hingga $120^\circ$ (transisi interferensi destruktif $\to$ konstruktif di ambang $90^\circ$) serta degradasi ADC ($16\text{-bit} \to 4\text{-bit}$ dan *downsampling* dengan/tanpa *anti-aliasing*). |
| **Pilar 4: Benchmark & Sandbox** | Standar evaluasi Sains Data & demo interaktif | Evaluasi 6 metrik (Attenuation dB, $\Delta\text{SNR}$, PSD per pita, *Learning Curve* MSE/$T_{90}$, STOI/LSD, dan *runtime* $O(M)$ vs $O(M^2)$) dikemas dalam repositori GitHub *reproducible* dan aplikasi web **Streamlit**. |

---

## 4. Keselarasan Materi Kuliah PSD (CPMK 1–5 & Sub-CPMK 1–14)

Seluruh materi dari folder perkuliahan `Pengolahan Sinyal Digital Materi` menjadi tulang punggung organik sistem:

1. **Konsep Dasar & Operasi Sinyal Diskrit (Sub-CPMK 1–3):** Pemuatan audio via `librosa`, normalisasi, penghilangan *DC offset*, superposisi ($e[n] = d[n] - y'[n]$), invers fasa, pergeseran waktu (*delay*), serta perhitungan energi/daya sinyal.
2. **Konvolusi & Respons Impuls Sistem LSI (Sub-CPMK 4):** Pemodelan rambatan akustik *Primary Path* $d[n] = (x * h_p)[n]$ dan *Secondary Path* $y'[n] = (y * h_s)[n]$ memakai RIR nyata, serta keluaran filter FIR adaptif $y[n] = \mathbf{w}^T[n]\mathbf{x}[n]$.
3. **ADC/DAC, Nyquist, Kuantisasi & Aliasing (Sub-CPMK 5):** Simulasi *uniform quantizer* ($16\to 4\text{ bit}$), pengukuran SQNR ($\approx 6.02B + 1.76\text{ dB}$), dan pembuktian *spectral folding* saat *downsampling* tanpa *Anti-Aliasing Filter*.
4. **Bilangan Kompleks & Transformasi Z (Sub-CPMK 6–7):** Fungsi alih $P(z), S(z), \hat{S}(z), W(z)$; diagram *Pole-Zero* pada lingkaran satuan $|z|=1$ untuk membuktikan mengapa filter adaptif memakai FIR (pole di $z=0$) dibanding IIR; serta syarat stabilitas fasa kompleks $\text{Re}\{S(e^{j\omega})\hat{S}^*(e^{j\omega})\} > 0$.
5. **Transformasi Fourier — DTFT, FFT, STFT & PSD (Sub-CPMK 8–9):** Analisis spektrum magnitudo/fasa, *Welch Power Spectral Density* untuk redaman per pita (Low/Mid/High), dan spektrogram STFT sebelum vs sesudah ANC.
6. **Perancangan Filter Digital FIR (Window) & IIR (Bilinier) (Sub-CPMK 10–14):**
   * *Peran 1 (Baseline):* Komparasi FIR Window (Rectangular, Hanning, Hamming, Blackman) & IIR Bilinier (Butterworth, Chebyshev I, Elliptic) terhadap algoritma adaptif.
   * *Peran 2 (Komponen Pilar 1):* Penggunaan *3-Band FIR Linear-Phase Filter Bank* (berorde genap agar *group delay* seragam lintas pita) pada arsitektur Subband-FxLMS.

---

## 5. Formulasi Matematis Lengkap

### 5.1 Model Akustik Feedforward ANC
Dengan sinyal referensi bising $x[n]$, respons impuls *Primary Path* $h_p[n]$, *Secondary Path* $h_s[n]$, sinyal ucapan bersih opsional $s[n]$, vektor bobot adaptif $\mathbf{w}[n] \in \mathbb{R}^M$, dan vektor buffer $\mathbf{x}[n] = [x[n], x[n-1], \dots, x[n-M+1]]^T$:
$$d[n] = (x * h_p)[n] + s[n]$$
$$y[n] = \mathbf{w}^T[n]\,\mathbf{x}[n], \qquad y'[n] = (y * h_s)[n]$$
$$e[n] = d[n] - y'[n]$$

### 5.2 Keluarga Algoritma Adaptif *Fullband*
1. **LMS:**
   $$\mathbf{w}[n+1] = \mathbf{w}[n] + 2\mu\,e[n]\,\mathbf{x}[n], \quad \text{syarat stabil: } 0 < \mu < \frac{1}{\lambda_{\max}(\mathbf{R}_{xx})}$$
2. **NLMS:**
   $$\mathbf{w}[n+1] = \mathbf{w}[n] + \frac{\tilde{\mu}}{\|\mathbf{x}[n]\|_2^2 + \epsilon}\,e[n]\,\mathbf{x}[n], \quad 0 < \tilde{\mu} < 2$$
3. **RLS (kompleksitas $O(M^2)$, *forgetting factor* $\lambda \in (0.98, 1.0]$, $\mathbf{P}[0] = \delta^{-1}\mathbf{I}$):**
   $$\mathbf{k}[n] = \frac{\mathbf{P}[n-1]\,\mathbf{x}[n]}{\lambda + \mathbf{x}^T[n]\,\mathbf{P}[n-1]\,\mathbf{x}[n]}, \quad \xi[n] = d[n] - \mathbf{w}^T[n-1]\,\mathbf{x}[n]$$
   $$\mathbf{w}[n] = \mathbf{w}[n-1] + \mathbf{k}[n]\,\xi[n], \quad \mathbf{P}[n] = \lambda^{-1}\left(\mathbf{P}[n-1] - \mathbf{k}[n]\,\mathbf{x}^T[n]\,\mathbf{P}[n-1]\right)$$
4. **FxLMS (Standar Industri ANC, kompleksitas $O(M + L_s)$):**
   $$x'[n] = (\hat{h}_s * x)[n], \qquad \mathbf{w}[n+1] = \mathbf{w}[n] + \frac{\tilde{\mu}}{\|\mathbf{x}'[n]\|_2^2 + \epsilon}\,e[n]\,\mathbf{x}'[n]$$

### 5.3 Modifikasi Pilar 1
1. **Hybrid 3-Band Subband-FxLMS:**
   Sinyal dipecah melalui *FIR Linear-Phase Filter Bank* menjadi 3 pita: $k=1$ (*Low*: $0\text{--}500\text{ Hz}$), $k=2$ (*Mid*: $500\text{--}2000\text{ Hz}$), dan $k=3$ (*High*: $>2000\text{ Hz}$). Tiap pita beradaptasi dengan orde $M_k$ dan langkah $\mu_k$ sendiri:
   $$\mathbf{w}_k[n+1] = \gamma_k\,\mathbf{w}_k[n] + \frac{\mu_k}{\|\mathbf{x}'_k[n]\|_2^2 + \epsilon}\,e_k[n]\,\mathbf{x}'_k[n], \qquad y[n] = \sum_{k=1}^{3} \mathbf{w}_k^T[n]\,\mathbf{x}_k[n]$$
2. **Robust Variable Step-Size (VSS) & Leaky-FxLMS:**
   Menggunakan pelacakan daya eksponensial ($\beta \in [0.95, 0.99]$), *soft-clipping* $\psi(\cdot)$, dan faktor *leaky* $\gamma \approx 0.9995$:
   $$\hat{\sigma}_e^2[n] = \beta\hat{\sigma}_e^2[n-1] + (1-\beta)e^2[n], \qquad \hat{\sigma}_{x'}^2[n] = \beta\hat{\sigma}_{x'}^2[n-1] + (1-\beta)(x'[n])^2$$
   $$\mu[n] = \frac{\mu_{\max}}{1 + \alpha \cdot \frac{\hat{\sigma}_e^2[n]}{\hat{\sigma}_{x'}^2[n] + \epsilon}}, \qquad \psi(e[n]) = \tau_c \tanh\left(\frac{e[n]}{\tau_c}\right)$$
   $$\mathbf{w}[n+1] = \gamma\,\mathbf{w}[n] + \frac{\mu[n]}{\|\mathbf{x}'[n]\|_2^2 + \epsilon}\,\psi(e[n])\,\mathbf{x}'[n]$$

### 5.4 Syarat Batas Kestabilan Fasa & Kuantisasi (Pilar 3)
* **Batas Fasa $90^\circ$ FxLMS:**
  $$|\angle S(e^{j\omega}) - \angle \hat{S}(e^{j\omega})| < 90^\circ \iff \text{Re}\left\{S(e^{j\omega})\,\hat{S}^*(e^{j\omega})\right\} > 0$$
  Dengan keterlambatan waktu $\Delta\tau$ detik pada frekuensi $f$, galat fasa adalah $\Delta\phi(f) = 360^\circ \cdot f \cdot \Delta\tau$.
* **Kuantisasi ADC:**
  $$\text{SQNR}_{\text{dB}} \approx 6.02B + 1.76\text{ dB}, \qquad f_s \ge 2f_{\max}$$

---

## 6. Spesifikasi Dataset Hybrid & Protokol Eksperimen

### 6.1 Rincian Dataset Terverifikasi (Total Repo $< 7\text{ MB}$)
Seluruh audio diseragamkan menjadi **Mono WAV, $f_s = 16{,}000\text{ Hz}$, durasi 10 detik ($N = 160{,}000$ sampel), ternormalisasi $[-0.9, 0.9]$**.

* **Data Sekunder (~75% — Evaluasi Objektif & *Reproducible*):**
  1. **DEMAND (Zenodo 16k — `zenodo.org/records/1227121`):** 4 lingkungan (`OOFFICE`, `TCAR`, `STRAFFIC`, `PCAFETER`), ambil `ch01.wav`, 2 klip per lingkungan = **8 klip**.
  2. **ESC-50 (`github.com/karolpiczak/esc-50` via raw URL):** 3 kelas impulsif/urban (`car_horn`, `siren`, `door_wood_knock`), 2 klip per kelas = **6 klip** (*resampled* ke 16 kHz).
  3. **LibriSpeech (`huggingface.co/datasets/openslr/librispeech_asr` split `test.clean` via *streaming*):** 2 pembicara pria + 2 pembicara wanita = **4 klip** ucapan bersih.
  4. **MIT RIR (`huggingface.co/datasets/davidscripka/MIT_environmental_impulse_responses`, total 8.38 MB, sudah 16 kHz):** **4 file RIR nyata** (2 pendek untuk ruangan normal, 2 panjang untuk ruangan bergema).
* **Data Primer (~25% — Plug-in Menyusul di `data/primary/`):**
  * 3 klip rekaman bising lokal sekitar kampus/kos (kipas/AC, jalan raya, ruang ramai) + 2 klip ucapan bersih **berbahasa Indonesia** dari anggota tim (membuktikan sifat *language-agnostic* sistem ANC).

### 6.2 Matriks 6 Skenario Eksperimen
| Kode | Skenario | Metode yang Diuji | Fokus Temuan |
| :--- | :--- | :--- | :--- |
| **S1** | Bising Stasioner Riil (Kantor/AC & Kabin Mobil) | Seluruh 8 metode | Perbandingan dasar filter statis vs adaptif *fullband* vs Subband/VSS. |
| **S2** | Transisi Bising Non-Stasioner (Kantor $\to$ Jalan Raya di $t=5\text{ dtk}$) | NLMS, RLS, FxLMS, Subband, VSS | Kecepatan adaptasi ulang (*re-convergence* $T_{90}$) pasca-transisi. |
| **S3** | Impulsif (Klakson) + *Double-Talk* Ucapan (Inggris & Indonesia) | Static, FxLMS, Subband, **Robust VSS-FxLMS** | Ketahanan terhadap divergensi + pelestarian ucapan (**STOI** & **LSD**). |
| **S4** | *Stress Test* Galat Fasa ($0^\circ\text{--}120^\circ$) & Delay Latensi | LMS (tanpa $\hat{S}$), FxLMS, Subband | Pembuktian empiris ambang $90^\circ$ & peta zona interferensi konstruktif. |
| **S5** | *Stress Test* Degradasi ADC (16→4 bit & *Downsampling* Aliasing) | FxLMS, Subband-FxLMS | Kurva SQNR vs batas *noise floor* redaman & dampak hilangnya *anti-aliasing*. |
| **S6** | Benchmark *Trade-Off* Komputasi ($M \in \{32, 64, 128\}$) | Seluruh 8 metode | Kurva *Pareto* antara redaman (dB) vs *runtime* per sampel ($\mu\text{s}$). |

### 6.3 6 Metrik Evaluasi Utama
1. **Noise Attenuation ($\text{NR}_{\text{dB}}$):** Pengurangan daya bising total (dB).
2. **Peningkatan SNR ($\Delta\text{SNR}$):** $\text{SNR}_{\text{out}} - \text{SNR}_{\text{in}}$ pada skenario *Speech + Noise*.
3. **Band-wise Welch PSD Attenuation:** Redaman terpisah pada pita Low ($20\text{--}500\text{ Hz}$), Mid ($500\text{--}2000\text{ Hz}$), dan High ($2000\text{--}8000\text{ Hz}$).
4. **Learning Curve (MSE) & $T_{90}$:** Kecepatan konvergensi menuju $90\%$ kondisi *steady-state* (ms).
5. **Kualitas Persepsi Ucapan:** **STOI** ($0\text{--}1$ via `pystoi`) dan **LSD** (*Log-Spectral Distance*, dB).
6. **Profil Komputasi:** *Runtime* per sampel ($\mu\text{s/sample}$) serta status kestabilan (`diverged: bool`).

---

## 7. Arsitektur Perangkat Lunak & Aplikasi Streamlit

### 7.1 Tech Stack
* **Inti DSP & Komputasi:** Python 3.10+, `numpy`, `scipy`, `librosa`, `soundfile`, `pandas`, `pystoi` (opsional `numba` untuk percepatan loop adaptif).
* **Visualisasi & UI:** `matplotlib`, `plotly`, `streamlit`.
* **Produksi Video (Tahap Non-Teknis):** `manim` / `matplotlib.animation`.

### 7.2 Modul Utama & Fitur Aplikasi `app/streamlit_app.py`
* **Tab 1 — Live ANC Studio:** Pilih skenario preset (S1–S5 / Data Primer) atau unggah file `.wav` baru; pilih algoritma & atur $M, \mu, \gamma$; dengarkan langsung 3 audio (*Before*, *Anti-Noise*, *After*) + 4 grafik inti.
* **Tab 2 — Multi-Method Benchmark:** Bandingkan beberapa algoritma sekaligus dalam satu grafik *Learning Curve* MSE, PSD Welch, dan tabel metrik yang bisa diekspor ke CSV.
* **Tab 3 — Failure Mode & ADC Stress Lab:** Slider galat fasa $0^\circ\text{--}120^\circ$, slider delay, pemilih bit-depth $16\to 4\text{ bit}$, dan saklar *Anti-Aliasing* untuk mendemonstrasikan divergensi secara langsung di hadapan dosen.
* **Tab 4 — Filter & Z-Plane Inspector:** Eksplorasi materi kelas (FIR Window vs IIR Bilinier, *group delay*, diagram *Pole-Zero* lingkaran satuan, dan respons *3-Band Filter Bank*).

---

## 8. Luaran Wajib UAS & Kesiapan Penilaian (100 Poin)

| Luaran | Format & Ketentuan | Kaitan Rubrik (Total 100 Poin) |
| :--- | :--- | :--- |
| **1. Repositori GitHub + App Streamlit** | Kode modular *reproducible*, `requirements.txt`, `README.md`, data terkurasi $< 10\text{ MB}$ | Keberhasilan Program Komputasi (**20 Poin**) & Ketepatan Metode PSD (**20 Poin**) |
| **2. Laporan Akhir (PDF)** | `kelompok_[No]_[Ketua]_laporan_[Kelas].pdf` (Pendahuluan, Metode, Hasil & Diskusi, Kesimpulan, 18–22 Referensi) | Penulisan Laporan (**20 Poin**) & Ketepatan Analisis PSD |
| **3. Video Edukasi Beranimasi** | Durasi 5–10 menit (YouTube + `kelompok_[No]_[Ketua]_video_[Kelas].mp4`), memuat animasi & audio *before-after* | Presentasi & Kualitas Visualisasi/Animasi (**20 Poin**) |
| **4. Slide & Demo Ujian UAS** | `kelompok_[No]_[Ketua]_slide_[Kelas].pdf`, 15 menit presentasi + demo + **30 menit tanya jawab individu** | Tanya Jawab Individu (**20 Poin**) — seluruh 3 anggota wajib menguasai rumus & hasil |