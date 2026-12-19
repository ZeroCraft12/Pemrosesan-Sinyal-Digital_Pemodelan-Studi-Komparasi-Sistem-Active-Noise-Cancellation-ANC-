# Dataset Card (`data/`)

Folder ini menampung audio sekunder terkurasi, rekaman primer lokal, paket skenario Kontrak 2 (`.npz`), dan tautan pemulihan arsip mentah. Seluruh sinyal kerja distandarkan pada 16 kHz mono dengan durasi 10.0 detik (160,000 sampel).

## Ringkasan Isi & Status Git

| Path | Status Git | Jumlah Berkas | Ukuran | Keterangan |
| :--- | :---: | :---: | :---: | :--- |
| `secondary_curated/` | Tracked | 23 (22 WAV + `manifest.json`) | 4.74 MiB (WAV: 4.71 MiB) | Subset inti terkurasi DEMAND, ESC-50, LibriSpeech, MIT RIR |
| `primary/` | Tracked | 7 (5 WAV + 2 docs) | 45.74 MiB | Rekaman lokal berbahasa Indonesia dan panduan perekaman |
| `scenarios/` | Tracked | 10 (9 `.npz` + `scenarios_summary.json`) | 21.34 MiB | Paket skenario inti `S1-S5` (6 berkas) dan `P1-P3` (3 berkas) |
| `scenarios_extended/` | Gitignored | 8 (`.npz`) | 14.70 MiB | Paket extended (6 `S1` + 2 `S3`) |
| `../data_raw/` | Gitignored | 610 | 1,021.65 MiB | Cache unduhan mentah (830.70 MiB) + `primary_archive/` (190.95 MiB) |

## Dataset Sekunder Terkurasi (`secondary_curated/`)

Metadata penuh (`source_url`, `sha256`, `original_sr`, `duration_sec`, dan `tier`) tercatat di `secondary_curated/manifest.json`. Manifest mode `extended` ini memuat 40 entri total: 22 entri inti yang disimpan di `data/secondary_curated/` dan 18 entri extended yang disimpan lokal di `data_raw/extended_curated/`.

| Subfolder | Jumlah WAV | Ukuran | Komposisi Inti (`tier = "core"`) |
| :--- | :---: | :---: | :--- |
| `secondary_curated/noise/` | 14 | 3.36 MiB | 8 DEMAND (`OOFFICE`, `TCAR`, `STRAFFIC`, `PCAFETER` x 2 segmen) + 6 ESC-50 impulsif (`car_horn`, `siren`, `door_wood_knock` x 2) |
| `secondary_curated/speech/` | 4 | 1.22 MiB | LibriSpeech `test.clean`: 2 pembicara pria (`spk6930`, `spk1320`) + 2 wanita (`spk260`, `spk2094`) |
| `secondary_curated/rir/` | 4 | 0.14 MiB | MIT RIR: 2 pendek (`h023_Bedroom_9txts`, `h011_Car_29txts`) + 2 panjang (`h042_Hallway_ElementarySchool_4txts`, `h251_Hallway_MITCampus_1txts`) |

Entri extended tambahan (disimpan di `data_raw/extended_curated/`, 4.00 MiB) mencakup 6 DEMAND (`TMETRO`, `OMEETING`, `TBUS` x 2), 6 ESC-50, 4 LibriSpeech, dan 2 MIT RIR sedang (`h115_MovieTheater_1txts`, `h268_BasementOfSuburbanHome_1txts`).

## Rekaman Primer Lokal (`primary/`)

Spesifikasi perekaman (WAV PCM tanpa kompresi, 16 kHz mono, durasi 15-20 detik lalu dipotong ke 10 detik tengah, 1 ponsel tunggal, tanpa noise suppression/AEC bawaan) terdokumentasi di [`primary/README_RECORDING.md`](primary/README_RECORDING.md).

| Berkas | Ukuran | Peran |
| :--- | :---: | :--- |
| `noise_ac_kipas_lokal.wav` | 7.04 MiB (7.38 MB) | Bising AC/kipas lokal (`P1_primary_local`) |
| `noise_jalanan_lokal.wav` | 8.54 MiB (8.95 MB) | Bising pinggir jalan (`P2_primary_jalanan`) |
| `noise_ruang_ramai_lokal.wav` | 25.58 MiB (26.82 MB) | Bising kantin/koridor ramai (`P3_primary_koridor`) |
| `speech_id_pria.wav` | 1.86 MiB (1.95 MB) | Ucapan bahasa Indonesia pria (`P1`, `P3`) |
| `speech_id_wanita_atau_anggota2.wav` | 2.72 MiB (2.86 MB) | Ucapan bahasa Indonesia anggota kedua (`P2`) |

Catatan repositori: `noise_ruang_ramai_lokal.wav` (25.58 MiB) adalah satu-satunya berkas terlacak berukuran di atas 10 MiB, masih di bawah batas peringatan GitHub 50 MiB.

## Paket Skenario (`scenarios/` & `scenarios_extended/`)

Ringkasan ukuran, RMS, puncak amplitudo, energi RIR, dan sumber tiap skenario tersimpan di `scenarios/scenarios_summary.json`.

* `scenarios/` (9 berkas `.npz`, 21.34 MiB): `S1_stationary_office`, `S1_stationary_car`, `S2_transition_office_to_traffic`, `S3_impulsive_horn_speech`, `S4_phase_error_base`, `S5_adc_stress_base` (6 skenario sekunder = 10.80 MiB), serta `P1_primary_local`, `P2_primary_jalanan`, `P3_primary_koridor` (3 skenario primer = 10.53 MiB).
* `scenarios_extended/` (8 berkas `.npz`, 14.70 MiB, gitignored): `S1_stationary_cafeteria`, `S1_stationary_traffic`, `S1_stationary_metro`, `S1_stationary_meeting`, `S1_stationary_bus`, `S1_reverb_long_office`, `S3_impulsive_siren_speech_female`, dan `S3_impulsive_knock_speech_male`. Pada `S1_reverb_long_office`, RIR reverberasi panjang menghasilkan `max_abs_x = 0.9` dan `max_abs_d = 0.3157` (satu-satunya skenario dengan `max_abs_d < 0.9`).

## Skema Kontrak 2 (`.npz`)

Divalidasi oleh `tests/test_contracts.py` dan konstanta `SCENARIO_REQUIRED_KEYS` di `config.py`:

| Kunci | Tipe / Bentuk | Batasan |
| :--- | :--- | :--- |
| `x` | `float64`, `(160000,)` | Sinyal referensi bising (`max(|x|) <= 0.9001`) |
| `s` | `float64`, `(160000,)` | Sinyal ucapan bersih (nol pada skenario non-ucapan) |
| `h_p` | `float64`, `(128,)` | Primary path ternormalisasi energi L2 (`sum(h_p^2) = 1`) |
| `h_s` | `float64`, `(64,)` | Secondary path ternormalisasi energi L2 (`sum(h_s^2) = 1`) |
| `h_s_hat` | `float64`, `(64,)` | Estimasi secondary path (`h_s` atau dengan galat fasa) |
| `d` | `float64`, `(160000,)` | Sinyal target `(x * h_p)[n] + s[n]` (`atol = 1e-10`, `max(|d|) <= 1.0`) |
| `fs` | `int64` | `16000` |
| `meta` | `str` (JSON) | Metadata berisi `scenario`, `source_type`, `sources` |

## Pemulihan Arsip & Reproduksi

Rincian `data_raw/` lokal (610 berkas, 1,021.65 MiB): `demand/` (14 berkas, 811.06 MiB), `esc50/` (13 berkas, 5.14 MiB), `extended_curated/` (18 berkas, 4.00 MiB), `librispeech/` (9 berkas, 2.40 MiB), `mit_rir/` (545 berkas, 8.11 MiB), serta `primary_archive/` (11 berkas, 190.95 MiB).

1. Unduh arsip siap pakai melalui [Google Drive `data_raw/` Kelompok 10](https://drive.google.com/drive/folders/1SNF4-sMIj_Z1V7TTQYXt8c88asdmuIj1?usp=sharing) (tercantum pada [`LINK_DATA_RAW.txt`](LINK_DATA_RAW.txt)), lalu ekstrak ke root proyek.
2. Atau bangkitkan ulang dari sumber publik dengan CLI:

```powershell
.\.venv\Scripts\python.exe experiments\download_datasets.py --mode extended
.\.venv\Scripts\python.exe experiments\build_scenarios.py --extended
```

Catatan pembaruan `LINK_DATA_RAW.txt`: berkas teks tersebut masih mencantumkan klaim ukuran repositori `< 20 MB` serta jumlah `data/scenarios/` sebanyak `6 file .npz (~10,81 MB)`. Kondisi aktual repositori terlacak saat ini adalah 182.40 MB (termasuk `results/figures/`, `results/audio/`, dan `data/primary/`), sedangkan `data/scenarios/` berisi 9 berkas `.npz` (6 `S1-S5` = 10.80 MiB ditambah 3 `P1-P3` = 10.53 MiB, total 21.34 MiB bersama `scenarios_summary.json`).
