# JudolGuard — Phase 0 Selesai: Dataset Gabungan

Tanggal: 23 Desember 2026
Keputusan pemilik: **gabung dua-duanya** (D-011)
Task selesai: ML-01 scaffold, ML-02 load, ML-03 audit, ML-04 cleaning, ML-05 EDA
Rerun: `python -m ml.pipeline.run --stage audit` (upload saja) dan
`python -m ml.pipeline.run --stage combined` (gabungan + cleaning + EDA)

## Dua sumber, satu skema

Skema gabungan: `source, source_id, text, label, platform, teknik, template_id`.
Hanya `text` yang jadi fitur. `source/platform/teknik/template_id` hanya
metadata analisis untuk stratifikasi dan holdout Exp 4, tidak pernah jadi fitur.

| Sumber | Raw | Clean | Label 1 / 0 (clean) | Sifat |
|---|---:|---:|---|---|
| `hf` | 5.028 | 4.628 | 1.869 / 2.759 | Caption asli Facebook/TikTok/X, HF `0xRafie/indonesian-gambling-multimodal-dataset` rev `10483c39…`, gambar tidak dipakai |
| `upload` | 5.000 | 5.000 | 2.000 / 3.000 | Teks template, 42 template, 7 teknik pengaburan |
| **Total** | **10.028** | **9.628** | **3.869 / 5.759** | Overlap teks ternormalisasi antar-sumber: **0** |

Catatan lisensi HF: metadata kartu dataset menulis `cc-by-nc-4.0`, teks
README menulis CC BY 4.0. Keduanya dicatat, pemakaian akademik, atribusi
Ekaputra (2026) wajib tampil di halaman Dataset/About.

## Audit per sumber

**HF (5.028 raw):** kolom `id, text_caption, image_path, platform, label`
(label tersimpan sebagai float, diubah ke int). Platform: Facebook 1.419
(927 judol/492 non), TikTok 1.442 (199/1.243), X 2.167 (1.069/1.098).
Tidak ada teks kosong, id unik semua. Tapi banyak duplikat caption:
teks unik persis 4.818, unik setelah normalisasi (NFKC, casefold,
URL→URL, mention→USER) hanya 4.628. Ada 1 grup label konflik
(4 baris, 3 label 0 dan 1 label 1). Teks jauh lebih panjang dari upload:
rata-rata 40,9 token/teks, kosakata 27.639. Caption label 1 jauh lebih
panjang dari label 0 (median clean 266 vs 125 karakter) — sinyal gaya
yang harus dilaporkan jujur, bukan disembunyikan.

**Upload (5.000 raw):** bersih total, seperti audit sebelumnya. Tidak ada
kosong/duplikat/konflik/URL/mention. Rata-rata 8 token/teks, kosakata 948.
Risikonya bukan kotor, tapi struktur template: 42 template dipakai berulang,
jadi split acak membocorkan pola template ke test.

## Cleaning (ML-04)

Dedup teks ternormalisasi per sumber, sesuai kebijakan docs:

- HF: dibuang **400 baris** — 399 duplikat label sama (simpan yang pertama)
  dan 1 minoritas label konflik (grup konflik diselesaikan mayoritas label 0).
- Upload: dibuang **0 baris**.
- Rekonsiliasi: 10.028 − 400 = **9.628**. Setiap baris yang dibuang tercatat
  di `clean_log.json` dengan alasan dan source_id-nya.
- Hasil: `cleaned_dataset.csv` di folder ini.

## EDA (ML-05)

`dataset_stats.json` + 3 figur (`fig_source_label.png`,
`fig_platform_label.png`, `fig_teknik_label.png`). EDA ini dihitung dari
seluruh data clean dan dilabeli eksploratori; kosakata/IDF model tetap
wajib fit hanya di train/fold CV. Top terms per kelas sengaja ditunda ke
Phase 1 dari data train saja supaya tidak leakage.

## Rencana yang disesuaikan di docs

- Split utama: 80/20 stratified **`label × source`**, seed 42 (menggantikan
  `label × platform`). Test hanya dievaluasi sekali untuk model final.
- Exp 4 jadi empat holdout generalisasi: **4a platform** (subset HF),
  **4b teknik** (subset upload, 7 rotasi), **4c template** (group holdout,
  tanpa kebocoran template), **4d source transfer** (latih HF→uji upload
  dan sebaliknya). Ini yang akan menunjukkan apakah model benar-benar
  belajar promosi judol atau cuma menghafal gaya sumber/template.
- Exp 3 preprocessing: P-min (docs) vs P-full yang ditambah normalisasi
  pengaburan yang bisa direproduksi di browser — NFKC, peta homoglyph,
  peta leet/angka, penggabungan huruf berpemisah. Ini normalisasi bentuk
  tulisan, bukan daftar kata kunci, jadi tetap sesuai RULES §1.
- Metrik selalu dilaporkan per sumber juga, bukan cuma gabungan.
- Disclaimer/klaim: model dilatih dari caption asli + teks template
  pengaburan; hasil hanya berlaku di dua dataset ini dengan protokol ini.

Docs yang diubah: `PRD.md`, `RULES.md`, `TECHSTACK.md`, `DESIGN.md`,
`README.md`, `plan/01-ml-training-plan.md`, `plan/03-decision-log.md`
(D-011 baru, D-008 superseded, risiko R-11/R-12), `tasks/01-ml-pipeline.md`
(ML-01–ML-05 dicentang, ML-07/ML-14 disesuaikan).

## Berikutnya: Phase 1

ML-06 preprocessing module (P-min + P-full), ML-07 split, ML-08 pipeline
TF-IDF + 6 algoritma, ML-09 baseline CV. Catatan: scikit-learn/XGBoost
belum terpasang di mesin ini; Phase 1 bisa jalan di sini setelah install,
atau di Colab sesuai docs.
