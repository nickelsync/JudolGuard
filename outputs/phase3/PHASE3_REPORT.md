# JudolGuard Phase 3 — Model Export & Parity (EX-01–EX-08)

Dihasilkan 2026-12-25T10:29:27+00:00 oleh `ml/pipeline/export.py`
(stage `export`). Model tidak berubah dari Phase 2: **Linear SVM
C=1, class_weight=balanced**, TF-IDF T2 (uni+bigram, min_df=2, sublinear,
max_features 30000, vocab aktual 16784), preprocessing **P-full**.
Retrain deterministik di full train (7.702 baris, seed 42), persis ML-13.
Test set hanya disampel untuk teks golden parity, bukan evaluasi/seleksi ulang.

## Artefak

Semua di `outputs/artifacts/` dengan salinan identik (hash sama) di
`public/artifacts/`. Setiap file `schema_version: 1` sesuai kontrak
TECHSTACK §6.

| File | Raw | Gzip |
|---|---:|---:|
| `model.json` | 859.1 KB | 202.1 KB |
| `nb_model.json` | 1231.1 KB | 251.0 KB |
| `golden_tests.json` | 357.9 KB | 71.5 KB |
| `metrics.json` | 5.7 KB | 1.3 KB |
| `experiments.json` | 30.1 KB | 3.8 KB |
| `dataset_stats.json` | 41.9 KB | 3.0 KB |
| `error_analysis.json` | 4.5 KB | 1.4 KB |

Total artefak Detector (model + metrics + experiments + dataset_stats +
error_analysis): **211.5 KB gz**, jauh di bawah
budget 5 MB — **tidak perlu pruning vocab** (EX-08), jadi metrik dan golden
tidak berubah. `nb_model.json` adalah model pembanding (bukan deployed),
`golden_tests.json` hanya untuk parity test. `test_scores.json` (P2) belum
dibuat.

Isi pokok:

- `model.json` — preprocessing block lengkap (EX-05: steps, url/mention
  token, homoglyph map, leet map, normalization/slang map, stopwords,
  `stem_map: null`), vectorizer (`terms`/`idf` dense sejajar indeks),
  classifier linear (`coef`/`intercept`, threshold 0).
- `nb_model.json` — NB tuned (alpha=0.01,
  fit_prior=false),
  `class_log_prior` + `feature_log_prob` 2×V; skor = log-odds.
- `metrics.json` / `experiments.json` / `dataset_stats.json` /
  `error_analysis.json` — disalin/dirapikan dari output Phase 0–2 tanpa
  mengubah angka.
- `manifest.json` — versi python/sklearn/xgboost/node, revisi dataset HF
  `10483c397731af78bb4cb6ef4444bb3386c7e956`, ringkasan dataset gabungan, model terpilih + aturan
  seleksi, timestamp, SHA-256 + ukuran tiap file (terverifikasi cocok;
  manifest tidak meng-hash dirinya sendiri).

## Verifikasi Python (EX-02, EX-03)

Recompute NumPy murni dari JSON yang diekspor, 50 teks golden:

- SVM: max |decision_function − recompute| = **4.441e-16** (≤ 1e-9 ✓)
- NB: max |log-odds predict_log_proba − recompute| = **3.197e-14** (≤ 1e-9 ✓)
- Vocab + idf SVM dan NB identik: **true**

## Golden tests (EX-06)

384 entri: 362 held-out dari test set, stratified
source×label×platform/teknik (seed 42) — HF 90 label 0 /
90 label 1, upload 91 /
91; platform HF: Facebook, TikTok, X;
teknik upload: angka, emoji, font_unicode, homoglyph, kapital, pemisah, polos — plus 22 edge cases
(empty, emoji-only, URL-only, very long, mixed case, repeated tokens,
homoglyph, leet, pemisah, font unicode, HTML, mention, stopwords-only,
amounts, negation, dll). Tiap entri menyimpan teks mentah, expected cleaned,
tokens, skor, dan label dari pipeline Python.

## Parity Python ↔ TypeScript (EX-01, EX-05)

Implementasi TS murni tanpa dependensi runtime di `src/lib/nlp/preprocess.ts`
dan `src/lib/nlp/predict.ts`; skema zod di `src/lib/artifacts/schema.ts`
(zod hanya untuk validasi artefak saat load, bukan inferensi).

- Golden entries: **384** (362 held-out test + 22 edge cases)
- Label match SVM: **384/384 (100%)**
- Cleaned string identik: **384/384**
- Tokens identik: **384/384**
- Max |score diff| SVM: **1.998e-15** (target ≤ 1e-5)
- Label match NB: **384/384**, max |log-odds diff| **1.563e-13**
- Semua artefak lolos zod schema (`src/lib/artifacts/schema.ts`) dan validator Python.
- Cara jalan: `npm test` (vitest, `tests/parity.test.ts`) membaca `public/artifacts/`.

## EX-04 — N/A

Tree/ensemble/KNN exporter **tidak dibangun** dan memang tidak disyaratkan:
D-005 hanya mewajibkan exporter untuk model yang mungkin di-deploy, dan
model terpilih Linear SVM ter-deploy trivially sebagai vektor koefisien.
Random Forest/XGBoost/Decision Tree/KNN kalah di seleksi Phase 2, jadi
exporter-nya tidak punya konsumen. Ditandai N/A di task file, bukan dicentang
seolah dikerjakan.

## Cara rerun

```bash
.venv/bin/python -m ml.pipeline.run --stage export   # artefak + laporan
npm test                                             # parity + zod (vitest)
.venv/bin/python -m ml.pipeline.run --stage export-report  # segarkan laporan dgn hasil parity
```

Catatan: rerun `export` memperbarui `trained_at`/`generated_at` dan hash
manifest; bobot model deterministik (seed 42) sehingga skor golden tidak
berubah.
