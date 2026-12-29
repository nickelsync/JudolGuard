# JudolGuard — Laporan QA Phase 7 (QA-01–QA-11)

Tanggal: 25 Desember 2026. Phase 6 (feedback Supabase) bersifat opsional dan
dilewati atas pilihan pengguna; dicatat sebagai *skipped/optional*, bukan
kegagalan. Stretch LIVE-01/LIVE-02 juga tidak dikerjakan. Pengukuran browser
nyata ada di `outputs/phase7/qa-measurements.json` (skrip
`outputs/phase7/qa-check.mjs`, 13/13 pemeriksaan lolos).

## QA-01 — Requirements traceability (PRD §7)

Semua requirement **P0** terpetakan dan terimplementasi; gap hanya pada
item P1/P2 yang memang opsional (ditandai di bawah).

| ID | Pri | Implementasi | Bukti/test |
|---|---|---|---|
| DET-1 | P0 | `src/routes/Detect.tsx`, `src/components/detector/shared.tsx` (4 contoh hand-written, brand termasking) | `tests/detector.test.tsx`, `tests/features.test.ts` example chips |
| DET-2 | P0 | Verdict chip warna+ikon+teks di `shared.tsx` | detector test kedua verdict |
| DET-3 | P0 | Model score margin + margin bar (RULES §6), bukan probabilitas | detector test; QA-10 |
| DET-4 | P0 | Highlight kontribusi + top-5 n-gram (`src/lib/nlp/explain.ts`) | `tests/nlp.test.ts` explain |
| DET-5 | P0 | Disclaimer persisten Detector/Batch/About | e2e Phase 5; teks di `shared.tsx` |
| DET-6 | P0 | Guards kosong/pendek/panjang di `Detect.tsx` | detector test guards |
| DET-7 | P1 | Trace preprocessing collapsible | `tests/features.test.ts` trace |
| DET-8 | P1 | **Tidak dikerjakan** — feedback Supabase = Phase 6 opsional, dilewati | gap disengaja |
| DET-9 | P1 | Chip info model dari artefak | UI Detect; angka dari `model.json`/`metrics.json` |
| BATCH-1..3 | P0 | `BatchPanel.tsx` + `src/workers/batch.worker.ts`, CSV ≤5 MB/5.000 baris, column picker, tabel sort/filter, ringkasan, export | features test 5.000 baris; QA-07 batch 393 ms |
| BATCH-4..5 | P1 | Web Worker + progress; export aman formula injection (`src/lib/csv.ts`) | features test CSV injection |
| PRE-1..2 | P0 | `src/routes/Preprocessing.tsx` stepper 11 langkah, chips in-vocab/OOV | features test trace identik Detector |
| PRE-3 | P1 | Config TF-IDF aktif dari artefak | halaman Preprocessing |
| DATA-1..4,7 | P0 | `src/routes/Dataset.tsx` dari `dataset_stats.json`, citation+lisensi apa adanya | angka artefak; QA-08 |
| DATA-5 | P1 | **Sebagian**: top terms per label ada; per source/platform/teknik tidak ditampilkan | gap P1 dicatat |
| DATA-6 | P1 | Sampel termasking 24 baris (≤50) | `dataset_stats.json` sample_rows |
| MOD-1..5 | P0 | `src/routes/Models.tsx`: tabel 6 model, grouped bars, confusion selector, params, badge deployed + aturan pemilihan | artefak metrics; screenshot Phase 5 |
| MOD-6 | P1 | PR-AUC ditampilkan; kurva PR tidak (skor test tidak diekspor, `test_scores.json` P2 belum dibuat) | gap P1 dicatat |
| MOD-7 | P1 | Error analysis FP/FN termasking | `error_analysis.json` |
| EXP-1..5 | P0 | `src/routes/Experiments.tsx` dari `experiments.json`, Exp 4 jujur | artefak; QA-08 tabel |
| EXP-6..7 | P1 | Drawer protokol/RQ; export CSV per eksperimen | UI Experiments |
| DASH-1..2 | P0 | `src/routes/Home.tsx` stat cards artefak + mini-detector | screenshot Phase 4/5 |
| DASH-3 | P1 | Tanggal artefak dari manifest | Home/About |
| ABOUT-1..2 | P0 | `src/routes/About.tsx`, limitasi + frasa wajib, placeholder tim eksplisit | e2e Phase 5 frasa wajib |
| SYS-1 | P0 | zod + schema_version, error eksplisit (`src/lib/artifacts/`) | `tests/artifacts.test.ts`, `tests/useArtifact.test.tsx` |
| SYS-2 | P0 | Inferensi nol network | detector test fetch-spy; e2e request log kosong |
| SYS-3 | P0 | Responsif 360px | QA-05 overflow 0 |
| SYS-4 | P1 | Keyboard, fokus terlihat, kontras AA, reduced motion | QA-06 |
| SYS-5 | P0 | Tidak ada metrik hard-coded di UI produksi | QA-02 (satu temuan diperbaiki) |
| FR-FB | P1 | **Tidak dikerjakan** — Phase 6 opsional dilewati | gap disengaja |
| LIVE-01/02 | P2 | **Tidak dikerjakan** — stretch | gap disengaja |

## QA-02 — Forbidden-pattern audit

Audit A dari `docs/agents/qa-reviewer.md` dijalankan dengan grep atas
`src/`, `tests/`, `index.html`:

- Kata judi dalam logika: **nol**. Kemunculan `deposit/bonus` hanya pada
  teks contoh hand-written (`src/components/detector/shared.tsx:15,19`) dan
  komentar `explain.ts:39`; tidak ada daftar kata yang memengaruhi verdict.
- `fetch(` hanya di artifact loader (`src/lib/artifacts/loader.ts:113`)
  untuk memuat JSON lokal; jalur prediksi (`src/lib/nlp/`, worker) tanpa
  network. Nol `axios`/`XMLHttpRequest`.
- Nol referensi `gemini/deepseek/openai/anthropic/generativelanguage/api key`.
- Nol fallback heuristik; artefak hilang/invalid → error + prediksi nonaktif
  (teruji). Nol `dangerouslySetInnerHTML`, nol impor `__fixtures__`.
- Regex yang ada semuanya preprocessing/tokenisasi sah (HTML, URL, mention,
  pemisah, leet, token `[\p{L}\p{N}_]{2,}`), pemetaan span explain, deteksi
  header kolom CSV, dan sanitasi export — tidak satu pun memutuskan label.
- **Temuan (minor, diperbaiki):** satu metrik hard-coded di UI,
  `src/routes/Experiments.tsx` menulis "stay at 1.0000" untuk holdout
  teknik. Kini rentang macro-F1 teknik dihitung dari baris artefak.
  Komentar contoh format `9628` di `src/lib/utils.ts:6` adalah dokumentasi
  formatter, bukan metrik UI.

Hasil: **nol blocker**.

## QA-03 — Parity in CI

`npm test` mencakup `tests/parity.test.ts` (golden 384 kasus: label match
100%, cleaned/token identik, diff skor ≤1e-5; hasil terakhir diff maksimum
2,0e-15). Ditambahkan `.github/workflows/ci.yml`: `npm ci` → `npm test` →
`npm run lint` → `npm run build` pada push/pull request. Regenerasi golden
didokumentasikan di `README.md`: jalankan stage `export` pipeline, jangan
sunting `golden_tests.json` dengan tangan, lalu `npm test`.

## QA-04 — Leakage dan disiplin test set

Bukti dari kode:

- Split sebelum fit apa pun: `ml/pipeline/phase1.py:56-61`
  (`train_test_split` stratified label×source, seed 42), dengan assert
  tumpang tindih teks ternormalisasi train↔test = 0.
- TF-IDF selalu di dalam `Pipeline`: `phase1.py:126-129`,
  `phase2.py:95-98`. Baseline CV `phase1.py:148-149`
  (`cross_validate`/`cross_val_predict` hanya pada train).
- Exp 2/3 manual per fold: pipeline baru di-fit hanya pada fold train
  (`phase2.py:134` `pipe.fit(x.iloc[tr], y[tr])`).
- Tuning: `GridSearchCV`/`RandomizedSearchCV` atas pipeline yang sama,
  `search.fit(x, y)` hanya pada train (`phase2.py:343-350`).
- Final: retrain di full train (`phase2.py:516`), satu kali
  `pred = pipe.predict(x_test)` per model (`phase2.py:519`); stage menolak
  jalan ulang tanpa force agar test tidak dievaluasi berulang.
- Holdout Exp 4: TF-IDF fit sisi train tiap skenario (`phase2.py:601-605`),
  tidak dipakai untuk pemilihan model.
- Golden hanya parity: `ml/pipeline/export.py:7,248,285` — teks test
  disampel untuk golden, skor dihitung untuk perbandingan Python↔TS, tidak
  ada evaluasi/seleksi ulang.
- Ranking CV vs test **sama persis**: linear_svm > random_forest >
  multinomial_nb > xgboost > decision_tree > knn (artefak `metrics.json`).
- Cek manual metrik dari confusion matrix SVM (TN/FP/FN/TP 1148/4/21/753):
  precision 753/757 = 0,9947, recall 753/774 = 0,9729, accuracy 1901/1926 =
  0,9870 — cocok dengan artefak.

Catatan jujur: preprocessing adalah fungsi murni tanpa state ter-fit
(konfigurasi JSON bersama), jadi menerapkannya sebelum split tidak membocorkan
statistik; yang ter-fit (vocab/IDF/bobot) selalu di dalam fold/train.

## QA-05 — Cross-device

Browser yang benar-benar tersedia di mesin ini hanya **Chromium headless
shell** (playwright `chromium_headless_shell-1259`); tidak ada binary
Firefox/WebKit/Edge/Safari dan tidak ada ponsel fisik, jadi ketiganya
**tidak diklaim teruji**. Pada Chromium produksi (vite preview): 7 rute ×
viewport 360/768/1440 px, **nol overflow horizontal**, console bersih pada
e2e Phase 5. Bug layout nyata: tidak ditemukan pada pemeriksaan ini.
Sisa risiko: rendering Safari/Firefox dan perangkat fisik belum terverifikasi.

## QA-06 — Accessibility

Diukur nyata (`qa-check.mjs`):

- Keyboard-only: Tab mencapai textarea Detector (19 tab dari awal halaman),
  outline fokus terlihat (`solid 2px`), ketik + Ctrl+Enter menghasilkan
  verdict tanpa mouse.
- Kontras token (rasio WCAG terhitung): text/surface 17,44; muted/surface
  7,39; faint/surface 5,05; danger/bg 5,23; success/bg 8,63; warning/bg
  9,16; primary-fg/primary 18,96 — semua ≥4,5:1 untuk teks.
- Reduced motion: dengan `prefers-reduced-motion: reduce`, durasi
  transition/animation terukur 1e-05s (efektif mati).
- Label screen reader: RadarGauge `role="img"` ber-aria-label
  ("Model score 0.58, promotion side"); chart Models mengekspos aria-label
  ringkasan. Verdict selalu warna+ikon+teks.

Temuan yang diperbaiki pada phase ini: tidak ada temuan a11y baru; penyesuaian
`--text-faint` sudah dilakukan Phase 4 demi kontras ≥4,5:1.

## QA-07 — Performance

Budget `docs/TECHSTACK.md` §10 vs pengukuran nyata (Chromium headless lokal,
build produksi):

| Metrik | Budget | Terukur |
|---|---|---|
| Artefak Detector gzip (model+metrics) | < 5 MB | **207.718 byte** |
| `model.json` gzip | target < 3 MB | **206.420 byte** (879.679 mentah) |
| First contentful paint | < 2 s broadband | **264 ms** (preview lokal; networkidle 1.085 ms) |
| Prediksi tunggal | < 200 ms | median **44 ms**, p95 **63 ms** (30 run klik→verdict termasuk render; model sudah termuat) |
| Batch 5.000 baris | responsif, < 30 s | **393 ms** via Web Worker |

Catatan: FCP dan latensi diukur lokal headless, bukan broadband/perangkat
nyata; angka batch UI mencakup overhead otomasi. Semua jauh di bawah budget.

## QA-08 — Report tables generator

`scripts/report-tables.mjs` mencetak tabel Markdown Exp 1–5, metrik enam
model, per-sumber, holdout, dan ukuran artefak langsung dari
`public/artifacts/*.json`. Dijalankan menghasilkan
`outputs/phase7/REPORT_TABLES.md`; tabel yang sama tertanam di laporan akhir
sehingga angka laporan = angka artefak = angka aplikasi.

## QA-09 — Demo script

`outputs/phase7/DEMO_SCRIPT_5_MENIT.md`: alur problem→data→pipeline→
comparison→deteksi langsung 3 teks→limitasi, timing per bagian, jawaban Q&A
(kenapa bukan keyword, kenapa SVM, dilatih sendiri, WhatsApp, test tinggi vs
holdout rendah), dan rencana cadangan screenshot. Ketiga teks demo
diverifikasi melalui UI dengan model terdeploy: promosi +0,579
(PROMOTION DETECTED), non-promosi −1,170, ambigu anti-judol −0,803
(NON-PROMOTION); cadangan teks berita −0,179.

## QA-10 — Final claims review

Grep klaim berlebihan atas UI/README/docs. Perubahan yang dilakukan:

1. `Detect.tsx`: judul "Real-time text classification" →
   "Text classification in your browser" (menghindari klaim real-time).
2. `Home.tsx`: "Inference is 100% client-side" →
   "Inference runs entirely client-side".
3. `Models.tsx`: "The best CV score wins" →
   "On this dataset, under this protocol, the highest CV score wins".
4. `Experiments.tsx`: "Best CV macro-F1" →
   "Highest CV macro-F1 in this experiment"; angka teknik hard-coded
   diganti rentang dari artefak (lihat QA-02).
5. `About.tsx`: angka parity hard-coded "384 golden cases … 100%" →
   pernyataan tanpa angka yang menunjuk parity test.

Yang dipertahankan setelah ditinjau: skor selalu "model score"/margin, tidak
pernah probabilitas/certainty; disclaimer "not legal evidence",
"Facebook/TikTok/X only", "not validated for WhatsApp/SMS" hadir; metrik
test selalu disertai konteks per sumber/holdout di Models, Experiments,
About, README, dan laporan akhir. Tidak ditemukan klaim "akurat 98%" tanpa
scope, "mendeteksi semua", atau sejenisnya di UI produksi.

## QA-11 — README dan rerun guide

`README.md` root dibuat: ringkasan dan hasil ter-scope, cara menjalankan
aplikasi, training ulang lokal per stage + Colab, regenerasi golden/CI, alur
artefak, sitasi dan lisensi dataset apa adanya (cc-by-nc-4.0 metadata vs
CC BY 4.0 README), struktur repo, dan status phase termasuk Phase 6 yang
dilewati.

## Laporan akhir dan PDF

`outputs/phase7/LAPORAN_AKHIR_JUDOLGUARD.md` selesai (latar, dataset,
preprocessing, TF-IDF, enam algoritma, Exp 1–5, pemilihan model, test,
holdout+limitasi, arsitektur+parity, cara menjalankan, kesimpulan;
placeholder nama tim/kelas/dosen eksplisit). PDF **tidak** dibuat karena
pandoc/LaTeX dan pustaka PDF Python tidak tersedia di mesin ini; laporan
Markdown adalah deliverable-nya dan dapat dikonversi kemudian tanpa
mengubah angka.

## Verifikasi akhir dan sisa risiko

- Verifikasi final 25 Des 2026: `npm test` **40/40 lolos** (parity
  384/384 termasuk di dalamnya), `npm run lint` bersih, `tsc --noEmit`
  bersih, `npm run build` lolos. Satu flake timing ditemukan dan
  diperbaiki: test zero-network Detector kini menunggu artefak metrics
  termuat sebelum membersihkan fetch spy, sehingga spy hanya mencakup
  prediksi (`tests/detector.test.tsx`).
- Model/artefak/angka tidak diubah pada Phase 7; perubahan kode hanya teks
  klaim UI dan satu angka yang kini dibaca dari artefak.
- Sisa risiko jujur: Firefox/Safari/Edge dan ponsel fisik belum teruji;
  DATA-5 dan kurva PR (MOD-6) sebagian; DET-8/FR-FB dan LIVE stretch tidak
  dikerjakan (opsional); generalisasi di luar distribusi latih terbatas
  sesuai holdout; lisensi HF memiliki dua pernyataan berbeda yang keduanya
  dicantumkan.
