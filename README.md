# JudolGuard

JudolGuard adalah aplikasi web untuk proyek mata kuliah Data Mining yang
mengklasifikasikan teks berbahasa Indonesia sebagai **promosi judi online**
(label 1) atau **non-promosi** (label 0). Klasifikatornya **dilatih sendiri**
oleh tim: preprocessing P-full + TF-IDF (unigram+bigram) + enam algoritma
klasik yang dibandingkan (KNN, Decision Tree, Random Forest, XGBoost,
Multinomial Naive Bayes, Linear SVM). Detektor memakai **Linear SVM v4.2**
dengan fitur TF-IDF kata dan karakter, diekspor ke JSON dan dijalankan
sepenuhnya di browser. Teks yang dianalisis tidak dikirim ke server.

Tidak ada keyword/regex classifier, LLM/API, classifier pretrained, atau
fallback heuristik di proyek ini (lihat `docs/RULES.md` §1). Regex hanya
dipakai untuk preprocessing dan tokenisasi. Jika artefak model hilang atau
tidak valid, aplikasi menampilkan error dan menonaktifkan prediksi.

Pada eksperimen awal v1, CV macro-F1 model terpilih adalah 0,9813.
Evaluasi test satu kali (n=1.926) menghasilkan macro-F1 0,9864, CI95
[0,9811, 0,9919], dengan macro-F1 per sumber HF 0,9717 dan upload 1,0000.
Holdout generalisasi jauh lebih rendah pada pola yang belum pernah dilihat
(template baru 0,8254, platform TikTok 0,7285, transfer antar-sumber
0,6847–0,7425) — angka-angka itu ditampilkan apa adanya di aplikasi dan
laporan. Hasil ini bukan bukti hukum dan tidak tervalidasi untuk
WhatsApp/SMS.

## Menjalankan aplikasi

Butuh Node.js 24 (versi yang dipakai saat pengembangan; Node ≥20 umumnya
cukup untuk Vite 8).

```bash
npm ci
npm run dev        # pengembangan, http://localhost:5173
npm test           # unit test + parity Python↔TypeScript (golden tests)
npm run lint
npm run build      # typecheck + build produksi ke dist/
npm run preview    # sajikan hasil build
```

Halaman: Home (dashboard + mini-detector), Detect (single text + batch CSV
≤5 MB/5.000 baris via Web Worker), Preprocessing Lab, Dataset, Experiments,
Models, About. Semua angka di UI dibaca dari `public/artifacts/*.json` dan
divalidasi dengan zod saat dimuat.

## Melatih ulang model (training)

Pipeline Python ada di `ml/`; detail lengkap di `ml/README.md`.

Lokal:

```bash
python3 -m venv .venv
.venv/bin/pip install scikit-learn xgboost pandas numpy matplotlib
.venv/bin/python -m ml.pipeline.run --stage combined   # audit + cleaning + EDA
.venv/bin/python -m ml.pipeline.run --stage phase1     # split + baseline CV
.venv/bin/python -m ml.pipeline.run --stage exp23      # Exp 2 TF-IDF + Exp 3 preprocessing
.venv/bin/python -m ml.pipeline.run --stage tune       # Exp 5 tuning + pemilihan model
.venv/bin/python -m ml.pipeline.run --stage final      # retrain + evaluasi test SEKALI
.venv/bin/python -m ml.pipeline.run --stage exp4       # holdout generalisasi
.venv/bin/python -m ml.pipeline.run --stage export     # ekspor artefak JSON + golden tests
```

Peringatan: stage `final` mengevaluasi test set tepat satu kali per model
final. Jangan jalankan ulang dengan `JUDOLGUARD_FORCE=1` kecuali mengulang
eksperimen dari awal secara sadar; split (80/20 stratified label×source,
seed 42) tidak boleh diubah setelah test dievaluasi.

Presentasi: buka `ml/notebooks/02_presentasi.ipynb` (sudah tereksekusi,
angka dari artefak). Rerun training di Colab: buka
`ml/notebooks/01_run_all.ipynb`, upload/clone repo, sesuaikan
`REPO_DIR`, jalankan sel dari atas. Notebook hanya memasang dependensi dan
memanggil stage pipeline yang sama, lalu mengunduh artefak `outputs/`.

### Regenerasi golden tests (parity)

Golden tests dibangkitkan oleh stage export dari model final yang sama:

```bash
.venv/bin/python -m ml.pipeline.run --stage export
npm test   # tests/parity.test.ts memeriksa 100% label match, diff skor ≤ 1e-5
```

Jangan menyunting `golden_tests.json` dengan tangan. CI
(`.github/workflows/ci.yml`) menjalankan `npm ci`, `npm test` (termasuk
parity), lint, dan build pada setiap push/pull request.

## Alur artefak

```text
data mentah ──► ml/pipeline (audit, cleaning, split, Exp 1–5, final, Exp 4)
            ──► outputs/artifacts/*.json   (model, NB pembanding, metrik,
            │                               eksperimen, statistik dataset,
            │                               error analysis, golden, manifest)
            ──► public/artifacts/*.json    (salinan identik, hash di manifest)
            ──► aplikasi React (validasi zod, inferensi di browser)
```

Tabel laporan dapat dibangkitkan ulang langsung dari artefak agar laporan
dan aplikasi tidak pernah berbeda angka:

```bash
node scripts/report-tables.mjs --out outputs/phase7/REPORT_TABLES.md
```

## Dataset, sitasi, dan lisensi

Dataset gabungan 9.628 baris bersih dari dua sumber:

1. Caption asli Facebook/TikTok/X dari Hugging Face
   `0xRafie/indonesian-gambling-multimodal-dataset` (revisi
   `10483c397731af78bb4cb6ef4444bb3386c7e956`), atribusi Ekaputra (2026).
   Catatan lisensi apa adanya: metadata dataset card menyebut
   **cc-by-nc-4.0**, sedangkan teks README dataset menyebut **CC BY 4.0**;
   keduanya dicantumkan, penggunaan akademik, atribusi wajib.
2. Dataset upload `JudolGuardData`: 5.000 teks template sintetis dengan 7
   teknik pengaburan (polos, kapital, emoji, angka/leet, pemisah huruf,
   homoglyph, font unicode). Ini teks buatan template, bukan caption asli,
   dan klaim hasil selalu menyebutkannya.

Hanya kolom `text` yang menjadi fitur model. `source`, `platform`,
`teknik`, dan `template_id` adalah metadata analisis untuk stratifikasi dan
holdout, bukan fitur.

## Struktur repo

```text
docs/            PRD, RULES, DESIGN, TECHSTACK, plan, tasks per phase
ml/              pipeline training Python, config, notebook Colab, README ML
src/             aplikasi React + TypeScript (routes, components, lib/nlp,
                 lib/artifacts, workers)
tests/           unit test + parity golden tests (vitest)
public/artifacts artefak JSON yang dikonsumsi aplikasi (hasil ekspor)
outputs/         laporan dan keluaran tiap phase (phase0–phase7, artifacts)
scripts/         generator tabel laporan dari artefak
STATUS.md        status phase proyek
```

## Status

Phase 0–5 dan Phase 7 (QA, laporan, demo) selesai. Phase 6 (feedback
Supabase) bersifat opsional dan **dilewati atas pilihan tim**, bukan
kegagalan; stretch LIVE-01/LIVE-02 juga tidak dikerjakan. Laporan akhir:
`outputs/phase7/LAPORAN_AKHIR_JUDOLGUARD.md`; laporan QA:
`outputs/phase7/PHASE7_QA_REPORT.md`; naskah demo 5 menit:
`outputs/phase7/DEMO_SCRIPT_5_MENIT.md`.

## Model v2 (27 Desember 2026)

Detector kini menampilkan **probabilitas promosi terkalibrasi** dalam persen
(Platt scaling dari skor out-of-fold training), dengan margin SVM tetap
ditampilkan kecil. Persen ini bukan accuracy. Model v2 dilatih dengan
augmentasi teks pendek 6.000 baris di sisi training saja (ajakan
typo/leet + brand generik acak, diseimbangkan non-promosi aktivitas biasa).
Test asli macro-F1 0,9848 (v1 0,9864, pembanding), holdout sintetis teks
pendek 0,944 (v1 0,6173). Detail: `outputs/v2/LAPORAN_V2.md`.
Rerun: `.venv/bin/python -m ml.pipeline.run --stage v2`.

## Model v3 (29 Desember 2026)

False positive konteks religius ("solat 5 waktu pahala pasti gacor"
terdeteksi 87,7% di v2) diperbaiki dengan data: augmentasi hard-negative/
hard-positive 12.000 baris (ibadah, keseharian, sekolah, kerja, bisnis
legit, game non-judi, anti-judol) + 3.000 komentar real Indonesia SmSA
(CC BY-SA 4.0) sebagai negatif umum, training-side saja. Contoh persis
penguji tidak masuk training. Hasil: contoh religius 1,9% non-promosi,
contoh leet 99,9% promosi, test asli macro-F1 0,9854, FPR validasi SmSA
0,00%; trade-off holdout sintetis v2 turun ke 0,9058. Detail:
`outputs/v3/LAPORAN_V3.md`. Rerun: `.venv/bin/python -m ml.pipeline.run --stage v3`.

## Model v4 (29 Desember 2026)

Tanpa YouTube API (dibatalkan pengguna) dan tanpa scraping. Ablasi dataset
publik di atas resep v3: A label manusia alexandrokalindra (CC BY 4.0,
563 train + 242 holdout real yang tidak dilatih; label otomatis ensemble
pretrained tidak dipakai), B kyyyy8 (Apache-2.0, asal label tak
terdokumentasi, ditolak karena merusak holdout v2/FPR), C ahmadigardi
(CC0, tampak sintetis, augmentasi). Terpilih A+C bobot data baru 2,0,
training 39.265 baris. Holdout komentar real macro-F1 naik 0,4195 (v3) →
0,9231 (v4); test asli komparator 0,9854 → 0,9837; contoh religius 4,6%
non-promosi, leet 99,9% promosi. Detail: `outputs/v4/LAPORAN_V4.md`,
audit: `outputs/v4/AUDIT_DATASET_PUBLIK_2026.md`.
Rerun: `.venv/bin/python -m ml.pipeline.run --stage v4` (butuh
`data/raw_v4/`, tidak masuk zip; unduh ulang per audit).

## Model v4.1

Linear SVM dilatih ulang dengan contoh pendek penggunaan `gacor` dalam
konteks sehari-hari, termasuk ibadah, makan, dan kicauan burung. Kalimat
`SHOLAT PASTI GACOR` dan `AYO MAKAN BIAR GACOR` dipakai untuk tes regresi
dan dikeluarkan dari data latih. Detektor teks tunggal dan Batch CSV
memakai artefak v4.1 yang sama.

Dengan 166 contoh sintetis tambahan, macro-F1 pada split asli yang
dipakai ulang sebagai pembanding adalah 0,9848 (v4: 0,9837). Macro-F1
pada holdout komentar berlabel manusia adalah 0,9233 (v4: 0,9231).

Latih ulang dan ekspor dengan `python -m ml.pipeline.run --stage v4.1`.
Tahap ini memakai CSV olahan v4 dan split yang sudah tersimpan di repo.

## Model v4.2

Training memakai 4.000 baris tambahan. Dataset berisi 1.200 komentar
YouTube, 800 komentar dan ulasan SmSA, serta 2.000 contoh sintetis.
TF-IDF karakter melengkapi unigram dan bigram kata untuk teks pendek,
emoji dan karakter khusus. Riwayat sumber dan instruksi regenerasi ada
di [catatan data v4.2](outputs/v4_2/README.md).

Latih ulang dengan `python -m ml.pipeline.run --stage v4.2`. Evaluasi
v4.2 dan pembanding v4.1 disimpan di
[`outputs/v4_2/evaluation.json`](outputs/v4_2/evaluation.json).
