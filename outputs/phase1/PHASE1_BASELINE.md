# JudolGuard — Phase 1 Selesai: Baseline Pipeline

Tanggal: 23 Desember 2026
Task selesai: ML-06 preprocessing, ML-07 split, ML-08 feature pipelines, ML-09 baseline CV
Rerun: `.venv/bin/python -m ml.pipeline.run --stage phase1`
Environment: Python 3.12.3, scikit-learn 1.10.0, XGBoost 3.5.0, pandas 3.1.2
(terpasang di `.venv` project; versi terkunci di `ml/requirements.lock`.
XGBoost dipasang tanpa dependensi GPU/NCCL karena training CPU.)

## ML-06 Preprocessing

Dua profil deployable (regex + peta JSON, bisa direproduksi persis di
TypeScript), di `ml/pipeline/preprocess.py`, 9 unit test lolos:

- **P-min**: strip HTML, URL→`url`, mention→`user`, casefold, rapikan spasi.
- **P-full**: P-min ditambah normalisasi NFKC (font unicode), peta homoglyph
  (huruf Cyrillic mirip Latin), penggabungan huruf berpemisah
  (`m.o.d.a.l`/`b_e_a_s_i_s_w_a`/`s t r i k e r` → satu kata), peta leet
  (`m0d4l`→`modal`, `53r1u5`→`serius`; nominal seperti `100rb` dan digit
  ekor brand dipertahankan), stopword removal dengan negasi dipertahankan.
  Stemming sengaja belum ada: hanya boleh lewat `stem_map` hasil ekspor
  (D-006), diputuskan Exp 3. Peta slang masih kosong sampai ada entri
  terverifikasi.

Efek ke token upload per teknik: `pemisah` naik 6,07 → 7,25 token/teks di
P-full (huruf tunggal yang tadinya terbuang token pattern jadi kata utuh);
teknik lain turun ±1 token karena stopword dibuang. Baseline Phase 1 tetap
memakai **P-min** sesuai rencana; P-full diuji di Exp 3.

## ML-07 Split

80/20 stratified `label × source`, seed 42. Indeks tersimpan di
`split_indices.json`. Test set **belum dievaluasi sama sekali**.

| Set | n | Label 0 / 1 | HF | Upload |
|---|---:|---|---|---|
| Train | 7.702 | 4.607 / 3.095 | 3.702 (2.207/1.495) | 4.000 (2.400/1.600) |
| Test | 1.926 | 1.152 / 774 | 926 (552/374) | 1.000 (600/400) |

Overlap teks ternormalisasi train↔test: **0** (sudah dedup di Phase 0).
Overlap template upload: 42/42 template ada di kedua sisi — ini memang
sifat split utama, dan alasan Exp 4c template holdout tetap wajib.

## ML-08 Feature pipelines

TF-IDF T1 (unigram, maks 20k) dan T2 (uni+bigram, maks 30k), `min_df=2`,
sublinear, `lowercase=False`, token pattern `(?u)\b\w\w+\b`, selalu di dalam
sklearn `Pipeline` supaya fit hanya di fold train. Enam algoritma parameter
default (KNN cosine brute-force, sisanya default dengan seed 42).
Smoke test 6 model × T1/T2 lolos.

## ML-09 Baseline CV (P-min + T2, StratifiedKFold 5, train saja)

| Model | CV macro-F1 | ±std | F1 | Precision | Recall | Accuracy | Fit/fold |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Linear SVM** | **0,9802** | 0,0029 | 0,9762 | 0,9846 | 0,9680 | 0,9810 | 0,55 dtk |
| Random Forest | 0,9777 | 0,0027 | 0,9730 | 0,9916 | 0,9551 | 0,9787 | 3,18 dtk |
| Multinomial NB | 0,9727 | 0,0036 | 0,9669 | 0,9859 | 0,9486 | 0,9739 | 0,47 dtk |
| KNN | 0,9653 | 0,0045 | 0,9584 | 0,9607 | 0,9561 | 0,9666 | 0,50 dtk |
| XGBoost | 0,9649 | 0,0018 | 0,9570 | 0,9920 | 0,9244 | 0,9666 | 16,53 dtk |
| Decision Tree | 0,9595 | 0,0049 | 0,9512 | 0,9614 | 0,9412 | 0,9612 | 1,48 dtk |

Macro-F1 per sumber (dari prediksi CV di train, bukan test):

| Model | HF (caption asli) | Upload (template) |
|---|---:|---:|
| Linear SVM | 0,9605 | 0,9984 |
| Random Forest | 0,9583 | 0,9956 |
| Multinomial NB | 0,9500 | 0,9935 |
| XGBoost | 0,9399 | 0,9877 |
| KNN | 0,9333 | 0,9948 |
| Decision Tree | 0,9280 | 0,9885 |

## Cara membaca hasil ini dengan jujur

- Linear SVM memimpin baseline dan juga paling gampang diekspor ke browser.
  Tapi ini **belum** model terpilih: pemilihan resmi setelah tuning Exp 5,
  berdasarkan CV macro-F1.
- Angka gabungan 0,96–0,98 terangkat oleh subset upload yang nyaris
  sempurna (0,988–0,998) karena template yang sama ada di train dan fold
  validasi. Angka yang lebih mencerminkan teks asli adalah subset HF:
  0,928–0,961.
- XGBoost paling lambat (16,5 detik/fold) dan recall-nya paling rendah di
  parameter default; tuning bisa mengubah urutan, itu gunanya Phase 2.
- P-min saja sudah tinggi di upload karena token hasil pengaburan konsisten
  antar-template. Apakah P-full membantu, terutama di HF dan di holdout
  teknik/template, adalah pertanyaan Exp 3/Exp 4 — bukan asumsi.

## Berikutnya: Phase 2

ML-10 Exp 2 (T1 vs T2), ML-11 Exp 3 (P-min vs P-full), ML-12 Exp 5 tuning,
ML-13 training final + evaluasi test **satu kali**, ML-14 Exp 4 holdout
platform/teknik/template/source, ML-15 timing, ML-16 Colab runner.
