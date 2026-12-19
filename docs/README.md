# Indeks Dokumentasi (`docs/`)

Folder ini menyimpan laporan akhir, slide presentasi, logbook progres, referensi perencanaan proyek, serta aset pendukung video edukasi Kelompok 10 (S1 Sains Data, FMIPA Universitas Negeri Surabaya).

## Laporan Utama (`docs/reports/`)

| Berkas | Format / Halaman | Ukuran | Keterangan |
| :--- | :--- | :---: | :--- |
| [`reports/Laporan Akhir.pdf`](reports/Laporan%20Akhir.pdf) | PDF, 38 hlm | 2.91 MiB | Laporan akhir proyek UAS PSD |
| [`reports/implementasi.pdf`](reports/implementasi.pdf) | PDF, 9 hlm | 0.42 MiB | Ringkasan implementasi sistem dan kode |
| [`reports/Link_Video_Edukasi_ANC_Kelompok_10.pdf`](reports/Link_Video_Edukasi_ANC_Kelompok_10.pdf) | PDF, 1 hlm | 0.04 MiB | Lembar tautan video YouTube dan repositori GitHub |

## Presentasi (`docs/presentation/`)

| Berkas | Format / Halaman | Ukuran | Keterangan |
| :--- | :--- | :---: | :--- |
| [`presentation/Presentasi_ANC_Kelompok_10.pdf`](presentation/Presentasi_ANC_Kelompok_10.pdf) | PDF, 18 hlm | 0.71 MiB | Slide presentasi proyek |
| [`presentation/psd presentation.html`](presentation/psd%20presentation.html) | HTML | 0.04 MiB | Versi slide HTML interaktif (mengacu `DESIGN-spotify.md`) |

## Logbook Progres & Generator

| Berkas | Format / Halaman | Keterangan |
| :--- | :--- | :--- |
| [`Laporan_Logbook_Progress_PSD_ANC.pdf`](Laporan_Logbook_Progress_PSD_ANC.pdf) | PDF, 8 hlm (0.42 MiB) | Logbook progres proyek yang telah diekspor |
| [`Laporan_Logbook_Progress_PSD_ANC.docx`](Laporan_Logbook_Progress_PSD_ANC.docx) | DOCX (0.93 MiB) | Sumber Word dari logbook progres |
| [`generate_logbook.py`](generate_logbook.py) | Skrip Python | Membangun ulang DOCX dan PDF (`--skip-pdf` melewati ekspor PDF via Word COM) |

Menjalankan generator logbook di Windows:

```powershell
.\.venv\Scripts\python.exe docs\generate_logbook.py
# Tanpa ekspor PDF otomatis via Microsoft Word:
.\.venv\Scripts\python.exe docs\generate_logbook.py --skip-pdf
```

## Aset Video (`docs/video/`)

Rekaman mentah dan video final `.mp4` (5 berkas, sekitar 1,346.18 MiB) dikecualikan dari Git melalui `.gitignore`. Video final dipublikasikan di YouTube: [https://youtu.be/-r87E5G-oxg](https://youtu.be/-r87E5G-oxg).

Berkas yang terlacak di repositori:

* [`video/01_skrip_take_video.md`](video/01_skrip_take_video.md): naskah perekaman video.
* [`video/02_panduan_edit_video_ai.md`](video/02_panduan_edit_video_ai.md): panduan penyuntingan video dan acuan token visual (`DESIGN-spotify.md`).
* [`video/kelompok_10_Fathan_video_FINAL.srt`](video/kelompok_10_Fathan_video_FINAL.srt): takarir (subtitle) video final.
* [`video/thumbnail_youtube.jpg`](video/thumbnail_youtube.jpg): gambar thumbnail YouTube.

## Referensi Proyek (`docs/references/`)

| Berkas | Keterangan |
| :--- | :--- |
| [`references/Mata_Kuliah_SADA_Gasal_26_27-6 (1).pdf`](references/Mata_Kuliah_SADA_Gasal_26_27-6%20%281%29.pdf) | Pedoman tugas UAS Mata Kuliah PSD |
| [`references/Rencana Kerja Teknis 3 Orang & Panduan Dataset Proyek ANC (PSD).pdf`](references/Rencana%20Kerja%20Teknis%203%20Orang%20%26%20Panduan%20Dataset%20Proyek%20ANC%20%28PSD%29.pdf) | Rencana kerja 3 anggota dan panduan dataset |
| [`references/Slide Proposal ANC.pdf`](references/Slide%20Proposal%20ANC.pdf) | Slide proposal awal proyek |
| [`references/konteks_lengkap_blueprint_induk_proyek_anc_psd (1).md`](references/konteks_lengkap_blueprint_induk_proyek_anc_psd%20%281%29.md) | Blueprint induk dan spesifikasi kontrak proyek |

## Aset Dokumentasi (`docs/assets/`)

Berisi 3 gambar pendukung yang disematkan ke dalam logbook oleh `generate_logbook.py`: `diskusi_2des_2026.jpg`, `diskusi_4des_2026.jpg`, dan `ppt_proposal_25nov.png` (total 0.89 MiB).

## Catatan Akurasi NIM

NIM resmi tim yang tercatat pada `README.md` adalah Fathan Faqrurozi `25031554107`, Najwan Farhan Kusuma `25031554045`, dan Muhammad Irfan Pratama `25031554135`. Pada beberapa dokumen arsip lama (`reports/implementasi.pdf`, `reports/Link_Video_Edukasi_ANC_Kelompok_10.pdf`, dan `generate_logbook.py`), tertulis bentuk 10 digit tanpa angka `3` (`2501554...`). Berkas PDF dan skrip generator tersebut dibiarkan tidak berubah untuk menjaga keutuhan artefak pengumpulan.
