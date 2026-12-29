# Laporan Model v4 JudolGuard — Ablasi Dataset Publik (29 Des 2026)

## Ringkasan

Pengguna membatalkan jalur YouTube API resmi, jadi v4 **tanpa YouTube API
dan tanpa scraping**. Model v4 dilatih dari resep v3 (28.702 baris) ditambah
data publik terpilih hasil ablasi: **A label manusia alexandrokalindra
563 baris + C ahmadigardi 10.000 baris**, bobot data baru 2,0, word TF-IDF
uni+bigram + P-full + Linear SVM C=0,5 balanced + kalibrasi Platt dari skor
out-of-fold, threshold 0. Training total **39.265 baris**.
Label otomatis ensemble pretrained tidak pernah dipakai; tidak ada
keyword/LLM/pretrained classifier.

Temuan terpenting: model v3 ternyata sangat lemah pada komentar YouTube
real berlabel manusia (holdout real macro-F1 0,4195,
recall promosi hanya 0,0667). Menambah
563 baris label manusia saja mengangkatnya ke 0,9012. Kombinasi terpilih
mencapai **0,9231** pada holdout real
yang tidak pernah dilatih.

## Sumber data, lisensi, dan caveat

Audit lengkap: `outputs/v4/AUDIT_DATASET_PUBLIK_2026.md`. Ringkasnya:

| Kode | Dataset | Lisensi | Dipakai | Caveat |
|---|---|---|---|---|
| A | Kaggle `alexandrokalindra/dataset-scraping-komentar-judi-online`, subset `manually_annotated_dataset.csv` | CC BY 4.0 (atribusi: alexandrokalindra, Kaggle) | Ya, 563 train + 242 holdout | Label manusia 1 anotator; komentar 2025-05-26 s.d. 2026-03-19 dan **hanya 1 baris bertanggal 2026**, jadi ini sinyal komentar real, bukan bukti data 2026. File `auto_label` ensemble pretrained tidak dibaca. Kolom `author` dibuang. |
| B | Kaggle `kyyyy8/dataset-komentar-judi-online-di-youtube` | Apache-2.0 | Tidak (ablasi saja) | Asal-usul label dan tanggal komentar tidak terdokumentasi; merusak holdout v2 dan FPR SmSA. |
| C | Kaggle `ahmadigardi/dataset-judol-youtube-10000` | CC0 | Ya, 10.000 baris augmentasi | Tampak sintetis/terkurasi (kategori rapi, 4.005 adversarial); bukan bukti komentar real dan tidak ada tanggal komentar. |
| — | Kaggle `nazwanazwa/judol-komentar` | CC0 | Tidak | Komentar bertanggal 2024-10-08, bukan 2026. |
| — | HF KomdigiPNP 16.650 komentar | — | Tidak | Private/gated (401), tidak diakali. |

Persiapan data (`outputs/v4/data_prep_log.json`): dedup teks ternormalisasi,
konflik label dibuang, overlap terhadap data lama/test asli/holdout/contoh
pengguna dibuang. Manual: 967 baris mentah → 805 unik bersih (456 negatif /
349 positif) → split stratified seed 42 menjadi 563 train / 242 holdout
(137 negatif / 105 positif). kyyyy8: 45.592 → 34.061 unik bersih → cap
seimbang 6.000/kelas, terpakai 9.158 (positif unik hanya 3.158).
ahmadigardi: 10.000 unik, semua terpakai. Data turunan yang dipakai
training disimpan di `outputs/v4/manual_train.csv`,
`manual_holdout_real.csv`, `ahmadigardi_used.csv` (dan `kyyyy8_used.csv`
untuk reproduksi ablasi); dataset mentah besar di `data/raw_v4/` tidak
masuk zip, cara unduh ulang ada di audit.

## Protokol evaluasi

Semua kandidat dievaluasi terpisah pada: test asli 1.926 (komparator,
sudah pernah dilihat sejak v1), holdout real label manusia 242 (tidak
pernah dilatih), holdout hard-negative v3 1.600, holdout sintetis v2 1.200,
FPR validasi SmSA 819, dan dua contoh pengguna yang tidak masuk training
(di-assert di kode). Skor komposit pemilihan =
0,25·test + 0,25·holdout real + 0,20·holdout v3 + 0,15·holdout v2 +
0,15·(1−FPR SmSA), dengan guard test tidak turun >0,003 dari v3, contoh
leet terdeteksi, contoh religius non-promosi. Karena holdout real ikut
dipakai memilih kandidat, angkanya adalah sinyal pemilihan, bukan estimasi
buta murni.

## Ablasi (C=0,5, bobot data baru 1,0)

| Kombinasi | Train | Komposit | Test asli | Holdout real | Holdout v3 | Holdout v2 | FPR SmSA |
|---|---:|---:|---:|---:|---:|---:|---:|
| base v3 | 28.702 | 0.8335 | 0.9854 | 0.4195 | 0.9819 | 0.9058 | 0.0000 |
| A_manual | 29.265 | 0.9557 | 0.9837 | 0.9012 | 0.9937 | 0.9050 | 0.0000 |
| B_kyyyy8 | 37.860 | 0.9463 | 0.9827 | 0.9012 | 0.9962 | 0.8457 | 0.0049 |
| C_ahmadigardi | 38.702 | 0.8348 | 0.9854 | 0.4104 | 0.9931 | 0.9152 | 0.0000 |
| A_manual+B_kyyyy8 | 38.423 | 0.9554 | 0.9810 | 0.9405 | 0.9950 | 0.8465 | 0.0061 |
| A_manual+C_ahmadigardi | 39.265 | 0.9584 | 0.9832 | 0.9054 | 0.9931 | 0.9178 | 0.0000 |
| B_kyyyy8+C_ahmadigardi | 47.860 | 0.9494 | 0.9821 | 0.9101 | 0.9944 | 0.8549 | 0.0049 |
| A_manual+B_kyyyy8+C_ahmadigardi | 48.423 | 0.9560 | 0.9826 | 0.9362 | 0.9944 | 0.8541 | 0.0049 |

Pembacaan jujur:

- **A saja** sudah memperbaiki kelemahan terbesar v3 (holdout real
  0,4195 → 0,9012) dengan test asli 0,9837.
- **B (kyyyy8)** membantu holdout real tetapi merusak holdout v2
  (0,9058 → 0,8457) dan menaikkan FPR SmSA; labelnya pun tak
  terdokumentasi. Ditolak.
- **C saja** tidak memperbaiki holdout real (0,4104) — wajar, datanya
  sintetis — tetapi membantu holdout sintetis.
- **A+C** memberi keseimbangan terbaik; A+B+C unggul di holdout real
  mentah (0,9362) tetapi kalah komposit karena holdout v2 dan FPR.

## Tuning ringan dua kombinasi terbaik

| Kombinasi | C | Bobot data baru | Komposit | Test asli | Holdout real |
|---|---:|---:|---:|---:|---:|
| A_manual+C_ahmadigardi | 0.25 | 1.0 | 0,9488 | 0,9789 | 0,8731 |
| A_manual+C_ahmadigardi | 1.0 | 1.0 | 0,9615 | 0,9854 | 0,9148 |
| A_manual+C_ahmadigardi | 0.5 | 0.5 | 0,9453 | 0,9832 | 0,8509 |
| A_manual+C_ahmadigardi | 0.5 | 2.0 | 0,9623 | 0,9837 | 0,9231 |
| A_manual+B_kyyyy8+C_ahmadigardi | 0.25 | 1.0 | 0,9552 | 0,9810 | 0,9318 |
| A_manual+B_kyyyy8+C_ahmadigardi | 1.0 | 1.0 | 0,9514 | 0,9832 | 0,9279 |
| A_manual+B_kyyyy8+C_ahmadigardi | 0.5 | 0.5 | 0,9558 | 0,9826 | 0,9275 |
| A_manual+B_kyyyy8+C_ahmadigardi | 0.5 | 2.0 | 0,9543 | 0,9826 | 0,9405 |

Terpilih **A+C, C=0,5, bobot data baru 2,0** (komposit 0,9623).

## Hasil v3 vs v4

| Evaluasi | v3 | v4 |
|---|---:|---:|
| Test asli macro-F1 (komparator) | 0,9854 | 0,9837 |
| Holdout real label manusia macro-F1 (n=242) | 0,4195 | **0,9231** |
| Holdout hard-negative v3 macro-F1 | 0,9819 | **0,9919** |
| Holdout sintetis v2 macro-F1 | 0,9058 | **0,9161** |
| FPR SmSA (n=819) | 0,0000 | 0,0012 |
| "solat 5 waktu pahala pasti gacor" | 1,9% non-promosi | **4.5% non-promosi** (skor -0.4694) |
| "4YO M4IN D! MKDIR999" | 99,9% promosi | **99.9% promosi** (skor 0.9875) |

Trade-off jujur: test asli turun tipis 0,9854 →
0,9837 (FP 5→4, FN 22→26) dan FPR SmSA naik
0 → 0,0012 (1 dari 819). Sebagai gantinya model jauh
lebih pintar pada komentar real gaya YouTube gaming/sport, yang sebelumnya
hampir tidak terdeteksi promosinya.

Kalibrasi Platt ulang dari OOF: a=6.7237,
b=0.1133; Brier/ECE test asli
0,0131/0,0087,
holdout real 0,0591/0,0489.
Persen tetap probabilitas promosi terkalibrasi, bukan accuracy.
Artefak Detector 462.574 B gz, vocab 30.000.

## Limitasi

- Holdout real hanya 242 baris, 1 anotator, genre gaming/sport, dan hampir
  semuanya komentar 2025 — bukan bukti performa komentar 2026.
- Holdout real ikut dipakai memilih kandidat (selection bias); angka
  0,9231 optimistis sebagai estimasi dunia nyata.
- ahmadigardi sintetis; kontribusinya augmentasi pola, bukan data real.
- Test asli posisi komparator yang sudah berulang kali dilihat.
- Tidak ada dataset promosi judol real 2026 berlisensi jelas yang bisa
  diunduh; KomdigiPNP gated dan YouTube API dibatalkan pengguna.

## Reproduksi

```bash
.venv/bin/python -m ml.pipeline.run --stage v4
```

Membutuhkan `data/raw_v4/` (unduh ulang per
`outputs/v4/AUDIT_DATASET_PUBLIK_2026.md`) dan artefak v3 sebagai basis.
Hasil mentah: `outputs/v4/v4_results.json`.
