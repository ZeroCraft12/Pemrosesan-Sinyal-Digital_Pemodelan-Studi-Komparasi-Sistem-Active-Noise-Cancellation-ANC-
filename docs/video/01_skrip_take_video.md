# Skrip Take Video Proyek UAS PSD (Kelompok 10)

**Judul Video:** Melawan Bising dengan Suara: Simulasi Active Noise Cancellation Digital (Hybrid Subband & Robust VSS-FxLMS)
**Tim Pembicara:**
- **Fathan Faqrurozi** (Anggota 1 / Ketua: Data, Lintasan Akustik & ADC Stress)
- **Najwan Farhan Kusuma** (Anggota 2: Algoritma DSP & ANC Adaptif)
- **Muhammad Irfan Pratama** (Anggota 3: Benchmark, Visualisasi & Demo Sandbox)

**Target Durasi Video Jadi:** 7,5 sampai 8,5 menit (sesuai ketentuan UAS 5 sampai 10 menit).
**Total Kata Dialog Bersih:** 978 kata + 20 detik jeda dengar audio *before vs after* dan jeda transisi.

---

## Cara Membaca Skrip Saat Take Video

1. **Teks biasa** adalah dialog yang harus diucapkan di depan kamera.
2. **`[CUE-XX]`** adalah penanda kode untuk AI editing agent. **Jangan dibaca saat rekaman.**
3. **`(Arahan: ...)`** adalah panduan ekspresi, gestur, atau catatan teknis saat rekaman. **Jangan dibaca.**
4. **`[JEDA AUDIO 5 DETIK]`** artinya pembicara diam sekitar 5 detik sambil tetap melihat ke kamera atau layar, memberi ruang agar AI editor memasukkan audio demo *before vs after* secara jernih.
5. Boleh improvisasi kata sambung agar terdengar natural seperti mengobrol santai, **tetapi usahakan frasa awal dan frasa akhir setiap blok Cue diucapkan utuh** karena frasa tersebut menjadi jangkar sinkronisasi AI editor.

---

## Segmen 1: Hook & Pembukaan (Fathan)

### [CUE-01]
*(Arahan: Rekam di ruangan biasa dengan tempo agak cepat dan ekspresif. AI editor akan menumpuk audio bising kantor dan jalanan yang cukup keras di latar suara Fathan.)*

Bayangkan kamu lagi ikut rapat online penting, tetapi suara dengung AC dan bising jalanan terus masuk ke telinga. Bikin cepat lelah dan susah fokus, kan?

*(Arahan: Angkat tangan kanan ke samping wajah, jentikkan jari sekali dengan jelas, lalu diam 1 detik sebelum masuk ke kalimat berikutnya.)*

### [CUE-02]
*(Arahan: Nada bicara langsung berubah tenang, rileks, dan tersenyum karena bising di video sudah menghilang.)*

Sekarang bandingkan kalau bising itu mendadak hilang, dan yang tersisa cuma suara jernih. Teknologi peredam bising aktif justru melawan bising dengan suara baru.

### [CUE-03]
*(Arahan: Perkenalan tim yang hangat dan tegas. AI editor akan memunculkan kartu identitas dan diagram batasan simulasi.)*

Halo, kami Kelompok 10 dari S1 Sains Data FMIPA UNESA. Saya Fathan, bersama Najwan dan Irfan. Di proyek UAS Pengolahan Sinyal Digital ini, kami memodelkan Active Noise Cancellation atau ANC digital pada rekaman nyata. Kami tegaskan, proyek ini adalah simulasi offline per sampel pada audio 16 kilohertz, bukan ANC udara real-time lewat speaker laptop, karena latensi sistem operasi 10 sampai 50 milidetik melampaui syarat ANC udara di bawah 0,1 milidetik. Bagaimana cara kerjanya?

---

## Segmen 2: Konsep Dasar ANC, Filter Statis, & Fisika Akustik (Fathan)

### [CUE-04]
*(Arahan: Bicara dengan tempo sedang agar audiens umum mudah membayangkan gelombang. Gerakkan kedua tangan bertemu di tengah saat menyebut puncak dan lembah.)*

Bunyi merambat sebagai gelombang dengan puncak dan lembah. Saat gelombang bising bernilai plus satu bertemu gelombang anti-noise bernilai minus satu di waktu yang sama, keduanya saling meniadakan menjadi nol. Dalam fisika sinyal, membalik fasa 180 derajat ini disebut interferensi destruktif.

### [CUE-05]
*(Arahan: Nada bertanya ringan lalu menjelaskan masalahnya secara lugas.)*

Kenapa tidak pakai filter statis seperti FIR atau IIR saja? Karena bising nyata terus berubah, menumpuk di bawah 1 kilohertz, dan bertumpuk dengan suara manusia di 85 hertz sampai 4 kilohertz. Saat kami uji pada klakson plus ucapan, filter bandstop FIR statis malah memberi redaman minus 5,20 desibel dan merusak kejernihan ucapan. Filter statis tidak bisa memilah bising dari suara bicara.

### [CUE-06]
*(Arahan: AI editor akan menampilkan animasi jalur sinyal h_p dan h_s.)*

Agar realistis, kami memodelkan fisika ruangan lewat konvolusi respons impuls nyata dari MIT RIR. Gampangnya, setiap ruangan memantulkan suara dengan karakter unik, dan efek pantulan itu kami hitung lewat konvolusi. Bising referensi melewati lintasan primer menuju mikrofon error, sementara gelombang anti-noise dari speaker peredam melewati lintasan sekunder sebelum bertemu di telinga pendengar.

### [CUE-07]
*(Arahan: Penutup segmen Fathan sebelum oper ke Najwan.)*

Semua audio kami seragamkan menjadi mono WAV 16 kilohertz berdurasi 10 detik. Kami menyusun 17 skenario dari DEMAND, ESC-50, LibriSpeech, dan MIT RIR, ditambah tiga skenario rekaman lokal berbahasa Indonesia untuk membuktikan sistem ini bekerja lintas bahasa.

---

## Segmen 3: Cara Kerja Algoritma & Inovasi Pilar 1 (Najwan)

### [CUE-08]
*(Arahan: Najwan masuk dengan pembawaan tenang dan jelas. AI editor akan menampilkan diagram bidang Z dan grafik perbandingan redaman serta runtime.)*

Sekarang, mari kita bahas otaknya, yaitu filter adaptif yang memperbarui bobotnya setiap sampel agar error mengecil. Kami memilih struktur filter FIR adaptif karena semua pole-nya berada tepat di titik nol bidang Z, sehingga sistem selalu stabil dibanding IIR. Namun saat algoritma dasar LMS dan NLMS dijalankan langsung pada lintasan akustik nyata, keduanya divergen dengan redaman minus 7,76 dan minus 22,34 desibel di ruang kantor. Algoritma RLS memang stabil di 5,85 desibel, tetapi butuh waktu 0,63 detik atau sepuluh kali lebih lambat dari FxLMS.

### [CUE-09]
*(Arahan: Tekankan kata Filtered-x LMS agar mudah ditangkap penonton.)*

Solusinya adalah Filtered-x LMS atau FxLMS. Sebelum memperbarui bobot, FxLMS menyaring sinyal referensi memakai estimasi lintasan sekunder agar fasanya sinkron dengan ruangan. Di bising kantor, FxLMS meredam hingga 16,74 desibel hanya dalam 0,05 detik.

### [CUE-10]
*(Arahan: AI editor akan memunculkan animasi 3 pita frekuensi: Low, Mid, High.)*

Sayangnya, FxLMS satu pita kewalahan di ruangan bergema panjang. Maka kami membuat modifikasi pertama: Hybrid 3-Band Subband-FxLMS. Filter bank FIR linear-phase memecah sinyal ke pita rendah 0 sampai 500 hertz, menengah 500 sampai 2000 hertz, dan tinggi di atas 2000 hertz, masing-masing beradaptasi sendiri. Di kantor bergema panjang, Subband-FxLMS meredam 12,30 desibel, mengungguli FxLMS biasa di 8,57 desibel.

### [CUE-11]
*(Arahan: Tutup segmen algoritma dengan penekanan pada perlindungan ucapan.)*

Modifikasi kedua untuk kondisi ekstrem seperti klakson mendadak atau double-talk ucapan adalah Robust VSS dan Leaky-FxLMS. Saat error melonjak, VSS otomatis mengerem adaptasi, fungsi tanh memotong lonjakan lewat soft-clipping, dan faktor leaky menjaga bobot tetap aman tanpa merusak suara vokal.

---

## Segmen 4: Stress Test & Batas Kegagalan ANC (Fathan)

### [CUE-12]
*(Arahan: Fathan kembali tampil, nada antusias seperti mengungkap fakta teknis penting.)*

Bagian paling krusial adalah menguji kapan ANC gagal total. Secara teori, FxLMS hanya tahan galat fasa lintasan sekunder di bawah 90 derajat. Begitu melewati 90 derajat, anti-noise berbalik menguatkan bising menjadi interferensi konstruktif.

### [CUE-13]
*(Arahan: Baca angka secara perlahan dan tegas; AI editor akan menyinkronkan animasi kurva jatuh melewati garis merah 90 derajat.)*

Di skenario S4, kami menggeser galat fasa dari 0 sampai 120 derajat. Dari 15,43 desibel di nol derajat, redaman FxLMS turun ke 11,01 desibel di 90 derajat, anjlok ke 3,33 desibel di 105 derajat, lalu meledak ke minus 17,69 desibel di 120 derajat bersama Subband di minus 21,02 desibel. Hebatnya, Robust-VSS-Leaky-FxLMS tetap terkendali tanpa divergen di minus 0,25 desibel.

### [CUE-14]
*(Arahan: Masuk ke penjelasan ADC dengan tempo rapi.)*

   Kami juga menguji batas perangkat keras ADC di skenario S5. Ibarat foto yang resolusinya diturunkan sampai pecah, suara yang direkam dari 16 bit ke 4 bit mengalami penurunan SQNR dari 83,31 ke 11,06 desibel, atau turun sekitar 6 desibel per bit, sehingga redaman FxLMS tergerus ke 7,40 desibel. Saat laju cuplik diturunkan ke 4 kilohertz tanpa filter anti-aliasing, energi aliasing alias lipatan frekuensi palsu melonjak dari minus 262,2 ke minus 15,1 desibel.

---

## Segmen 5: Demo Kode Program, Aplikasi Streamlit, & Uji Dengar (Irfan)

### [CUE-15]
*(Arahan: Irfan tampil sebagai pemandu demo. AI editor akan menampilkan rekaman layar struktur kode dan Streamlit.)*

Selanjutnya, saya akan mendemokan kode GitHub dan aplikasi Streamlit kami. Di folder src, tiap modul terpisah rapi: acoustic_paths untuk konvolusi, adc_simulator untuk kuantisasi, static_filters untuk pembanding FIR dan IIR, serta adaptive_core dan novel_anc yang dipercepat dengan Numba. Semuanya terhubung ke app/streamlit_app.py.

### [CUE-16]
*(Arahan: Ajak penonton memakai earphone dengan nada ramah.)*

Di tab pertama, Live ANC Studio, kita bisa memilih 17 skenario atau unggah file WAV sendiri. Mari kita uji skenario kantor S1_stationary_office memakai FxLMS. Pasang earphone kalian dan dengarkan bedanya.

### [CUE-17]
*(Arahan: Ucapkan kalimat pengantar audio dengan singkat, lalu DIAM penuh selama jeda agar suara WAV masuk murni.)*

Ini suara bising kantor sebelum ANC.

`[JEDA AUDIO 5 DETIK: Putar S1_stationary_office__before.wav]`

Dan ini hasilnya setelah diproses FxLMS.

`[JEDA AUDIO 5 DETIK: Putar S1_stationary_office__FxLMS__after.wav]`

*(Arahan: Lanjutkan bicara setelah audio berhenti.)*

Suara dengung rendahnya langsung turun jauh. Di grafik Welch PSD dan spektrogram STFT, area energi rendah yang terang langsung meredup.

### [CUE-18]
*(Arahan: Sama seperti sebelumnya, beri jeda diam yang bersih saat klip audio lokal diputar.)*

Sekarang dengarkan rekaman jalanan lokal yang bercampur ucapan bahasa Indonesia di skenario P2_primary_jalanan.

`[JEDA AUDIO 5 DETIK: Putar P2_primary_jalanan__before.wav]`

Ini hasilnya setelah FxLMS meredam bising jalanan.

`[JEDA AUDIO 5 DETIK: Putar P2_primary_jalanan__FxLMS__after.wav]`

*(Arahan: Lanjutkan bicara sambil menunjuk ke arah metrik pada screencast.)*

FxLMS meredam 5,28 desibel dan menaikkan skor kejelasan ucapan STOI ke 0,52, sedangkan FIR statis malah turun ke minus 4,20 desibel dengan STOI 0,38.

### [CUE-19]
*(Arahan: Tempo agak cepat mengikuti perpindahan tab di layar.)*

Di tab kedua, Multi-Method Benchmark, kita bisa mengadu empat algoritma sekaligus lewat kurva MSE dan tabel metrik. Lalu di tab ketiga, Failure Mode and ADC Stress Lab, klik Jalankan sweep fasa untuk melihat redaman jatuh melewati 90 derajat, lengkap dengan slider delay, 4 bit ADC, dan anti-aliasing.

### [CUE-20]
*(Arahan: Penutup bagian demo pada Tab 4.)*

Di tab keempat, Filter and Z-Plane Inspector, kita bisa melihat langsung posisi pole-zero di lingkaran satuan bidang Z serta respons tiga pita filter bank.

---

## Segmen 6: Ringkasan Temuan & Penutup (Najwan, Irfan, Fathan)

### [CUE-21]
*(Arahan: Najwan lalu Irfan menyampaikan poin penutup secara bergantian dengan cepat dan lugas.)*

**(Najwan):** Kesimpulan eksperimen kami, tidak ada satu algoritma untuk semua kondisi: FxLMS kuat di bising stabil, Subband unggul di gema panjang, dan Robust-VSS menyelamatkan sistem dari impuls keras.

**(Irfan):** Keberhasilan ANC juga menuntut akurasi fasa di bawah 90 derajat serta resolusi ADC dan filter anti-aliasing yang cukup.

### [CUE-22]
*(Arahan: Fathan menutup video dengan senyum; akhiri dengan lambaian singkat.)*

**(Fathan):** Seluruh kode, dataset terkurasi, dan aplikasi Streamlit tersedia di repositori GitHub Kelompok 10 pada tautan deskripsi. Terima kasih sudah menonton, sampai jumpa di sesi presentasi!

---

## Catatan Produksi Saat Take Video

1. **Rekam Video Pembicara & Layar Secara Terpisah:**
   - Setiap anggota merekam klip kamera masing-masing dengan suara jernih (gunakan mic clip-on, earphone mic, atau HP kedua dekat dada agar vokal bersih dari gema kamar).
   - **Irfan** merekam layar aplikasi Streamlit dan editor kode secara terpisah tanpa suara (screencast murni 1080p), lalu AI editor menyinkronkan klip layar ke ucapan Irfan pada `CUE-15` sampai `CUE-20`.
2. **Beri Napas 2 Detik di Awal/Akhir Take dan Jeda Audio:**
   - Saat masuk ke tanda `[JEDA AUDIO 5 DETIK]`, diam total sekitar 2 sampai 5 detik (jika jeda rekaman terasa singkat, AI editor otomatis memanjangkannya menjadi 5 detik penuh untuk memutar klip audio demo), lalu baru lanjutkan kalimat berikutnya. Cara ini memudahkan pemotongan bersih di tahap editing.
3. **Framing Kamera yang Ramah Animasi:**
   - Ambil posisi kamera horizontal (16:9) sejajar mata dengan ruang kosong di sisi kanan/kiri atau bawah badan agar wajah tidak tertutup grafik, animasi gelombang, dan kotak *Picture-in-Picture*.
4. **Pencahayaan & Latar Sederhana:**
   - Hadapkan wajah ke sumber cahaya (jendela atau lampu belajar), hindari membelakangi cahaya langsung. Gunakan pakaian rapi yang kontras dengan dinding belakang.
