# Panduan Perekaman Data Primer Lokal (`data/primary/`)

Folder ini berfungsi sebagai *slot plug-in* untuk data rekaman lokal (~25% porsi evaluasi dunia nyata dan pembuktian sifat *language-agnostic* pada ucapan bahasa Indonesia). Ketika file `.wav` sudah diletakkan di sini, `src/audio_loader.py` dan `experiments/build_scenarios.py` akan mendeteksinya secara otomatis.

## 1. Spesifikasi Teknis Rekaman
* **Format File:** WAV (PCM) tanpa kompresi (*lossy* seperti MP3/AAC tidak disarankan).
  * Android: gunakan aplikasi seperti **RecForge II** atau **Easy Voice Recorder** (mode WAV).
  * Laptop/Desktop: gunakan **Audacity**.
* **Pengaturan Mikrofon:** Wajib **mematikan fitur Noise Suppression / Voice Isolation / Echo Cancellation** bawaan perangkat agar karakter bising asli tidak terdistorsi.
* **Durasi Rekaman:** **15–20 detik** per klip (skrip Anggota 1 akan otomatis menstandarkan menjadi 16 kHz mono, menghilangkan DC offset, menormalisasi puncak ke `0.9`, dan memotong segmen tengah terbaik berdurasi 10 detik).
* **Perangkat Perekam:** **Rekam dengan 1 HP tunggal (1 saluran audio tunggal)** untuk setiap file. Jangan merekam dengan 2 HP bersamaan agar terbebas dari masalah *clock drift*; simulasi lintasan akustik *Primary Path* dan *Secondary Path* dibangkitkan secara konsisten melalui `src/acoustic_paths.py`.

## 2. Daftar 5 Nama File Wajib
Simpan rekaman ke dalam folder `data/primary/` dengan nama file persis seperti di bawah ini:

1. `noise_ac_kipas_lokal.wav` — Dekatkan HP ~50 cm dari kipas angin atau AC ruang kelas/kos.
2. `noise_jalanan_lokal.wav` — Rekam suasana pinggir jalan raya sekitar kampus/kos (suara motor/mobil lewat).
3. `noise_ruang_ramai_lokal.wav` — Rekam suasana kantin/koridor ramai.
4. `speech_id_pria.wav` — Salah satu anggota pria membaca 2–3 kalimat bahasa Indonesia di kamar paling hening (jarak mulut ke mikrofon ~15–20 cm).
5. `speech_id_wanita_atau_anggota2.wav` — Anggota kedua membaca kalimat bahasa Indonesia di ruangan hening (memberikan variasi warna suara/pitch).
