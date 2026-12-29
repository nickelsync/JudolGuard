# JudolGuard — ML Pipeline

Training Python untuk deteksi teks promosi judi online berbahasa Indonesia.
Model dilatih sendiri (TF-IDF + 6 algoritma klasik), diekspor ke JSON, dan
dijalankan di browser. Tidak ada keyword matching, LLM, atau classifier
pretrained (lihat `docs/RULES.md` §1).

Dataset gabungan (D-011): caption asli Hugging Face + teks template
pengaburan upload, clean 9.628 baris. Hanya `text` yang jadi fitur;
`source/platform/teknik/template_id` metadata analisis.

## Rerun lokal

```bash
python3 -m venv .venv
.venv/bin/pip install scikit-learn xgboost pandas numpy matplotlib
# urutan stage (tiap stage bisa resume: output yang sudah ada dilewati)
.venv/bin/python -m ml.pipeline.run --stage combined   # Phase 0 audit+clean+EDA
.venv/bin/python -m ml.pipeline.run --stage phase1     # split + baseline CV
.venv/bin/python -m ml.pipeline.run --stage exp23      # Exp2 TF-IDF + Exp3 preprocessing
.venv/bin/python -m ml.pipeline.run --stage tune       # Exp5 tuning + selection.json
.venv/bin/python -m ml.pipeline.run --stage final      # retrain + test SEKALI
.venv/bin/python -m ml.pipeline.run --stage exp4       # holdout generalisasi
# atau Phase 2 sekaligus:
.venv/bin/python -m ml.pipeline.run --stage all
```

Peringatan: stage `final` mengevaluasi test set satu kali. Jangan jalankan
ulang dengan `JUDOLGUARD_FORCE=1` kecuali mengulang eksperimen dari awal
secara sadar. Split tidak boleh diubah setelah test dievaluasi.

Unit test preprocessing: `.venv/bin/python -m unittest ml.tests.test_preprocess`

## Rerun di Colab

Buka `ml/notebooks/01_run_all.ipynb`, upload/clone repo, sesuaikan
`REPO_DIR`, jalankan sel dari atas. Notebook hanya memasang dependensi dan
memanggil stage pipeline di atas, lalu mengunduh artefak `outputs/`.

## Estimasi runtime (diukur lokal 4 core, 25 Des 2026)

| Tahap | Lokal | Colab free (perkiraan) |
|---|---:|---:|
| exp23 | ±2,5 menit | ±4 menit |
| tune | ±30 menit | ±45–60 menit |
| final | <1 menit | <1 menit |
| exp4 | <1 menit | <1 menit |

Tuning didominasi XGBoost (±18 menit) dan grid Decision Tree (±6 menit).
Detail: `outputs/phase2/runtime_notes.md`.

## Output

- `outputs/phase0/` audit, cleaning, EDA, `cleaned_dataset.csv`
- `outputs/phase1/` `split_indices.json`, `baseline_cv.json`
- `outputs/phase2/` `exp23.json`, `exp5.json`, `selection.json`,
  `metrics.json`, `error_analysis.json`, `exp4.json`, `PHASE2_REPORT.md`

Model terpilih Phase 2: Linear SVM (C=1, class_weight=balanced),
TF-IDF T2 + preprocessing P-full. Phase 3 mengekspornya ke JSON browser.

## Kolektor komentar YouTube resmi (tidak dipakai di v4)

Pengguna membatalkan jalur YouTube API pada 2026-12-29; model v4 dilatih
tanpa API ini dan tanpa scraping (lihat `outputs/v4/LAPORAN_V4.md`).
Kolektor di bawah tersimpan sebagai opsi masa depan saja.

`ml/pipeline/collect_youtube.py` mengumpulkan kandidat komentar publik
dari video terbit sejak 2026-01-01 via YouTube Data API v3 resmi
(`search.list` + `commentThreads.list`). Kata kunci hanya menemukan
kandidat, bukan memberi label; label diisi manusia per
`outputs/v4/PANDUAN_PELABELAN.md`. Nama akun/channel komentator tidak
disimpan.

```bash
python -m ml.pipeline.collect_youtube --dry-run   # rencana + estimasi kuota
export YOUTUBE_API_KEY="..."                      # Windows: set YOUTUBE_API_KEY=...
python -m ml.pipeline.collect_youtube --out data/raw_v4/youtube_kandidat.csv
```

Kuota: `search.list` 100 unit/panggilan, `commentThreads.list` 1 unit/
panggilan; default run (8 kueri × 10 video × 200 komentar) ≈ 960 unit dari
kuota harian default 10.000. Skrip menolak jalan bila estimasi melewati
`--quota-budget` (default 9.000) dan mendedup terhadap file output lama.
API key dibuat di Google Cloud Console dengan YouTube Data API v3 aktif;
jangan menaruh key di kode/CSV/chat.

## Model v4 (ablasi dataset publik)

```bash
.venv/bin/python -m ml.pipeline.run --stage v4
```

Butuh `data/raw_v4/` (unduh ulang per
`outputs/v4/AUDIT_DATASET_PUBLIK_2026.md`; dataset mentah besar tidak masuk
zip) dan artefak v3. Terpilih A label manusia (CC BY 4.0) + C ahmadigardi
(CC0) bobot data baru 2,0. Detail `outputs/v4/LAPORAN_V4.md`.
