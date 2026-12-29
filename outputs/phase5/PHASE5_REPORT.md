# JudolGuard — Laporan Phase 5 (Core Features CF-01–CF-11)

Tanggal: 25 Desember 2026. LIVE-01/LIVE-02 (stretch) **tidak** dikerjakan,
sesuai instruksi.

## Ringkasan per halaman

- **CF-01 Detector (`/detect`)** — CrosshairPanel + textarea (maks 5.000
  karakter), 4 contoh hand-written dengan brand termasking ([SITUS]),
  Analyze/Clear, Cmd/Ctrl+Enter, guards kosong/terlalu pendek (<3 token,
  peringatan amber)/terlalu panjang (blokir), StatusBar status model, chip
  info model (algoritma, profil, vocab 16.784, test macro-F1, tanggal
  training — semua dari artefak). Prediksi 100% client-side.
- **CF-02 Verdict** — RadarGauge, chip warna+ikon+teks
  (`PROMOTION DETECTED`/`NON-PROMOTION`), **model score** SVM apa adanya
  dengan margin bar dan penjelasan (bukan probabilitas, RULES §6),
  highlight kontribusi di teks cleaned (merah = mendorong promosi, hijau =
  non-promosi, ada legend), top-5 kontribusi bertanda, disclaimer persisten,
  trace preprocessing opsional, peringatan teks sangat pendek. Copy mengikuti
  RULES §5 ("resembles … in the training data").
- **CF-03 Batch (`/detect?tab=batch`)** — upload CSV maks 5 MB/5.000 baris
  (header wajib), column picker dengan tebakan kolom teks, pemrosesan di
  **Web Worker** per chunk 200 dengan progress bar, tabel hasil
  (filter verdict, sort skor, tampil maks 500 baris), ringkasan hitungan,
  export CSV aman: sel berawalan `= + - @` diberi prefix `'`, quoting
  RFC-4180, BOM UTF-8 + CRLF supaya bersih di Excel. Parser CSV ditulis
  sendiri (`src/lib/csv.ts`, tanpa dependensi baru; PapaParse tidak
  ditambahkan karena parser kecil ini teruji round-trip).
- **CF-04 Preprocessing Lab (`/preprocessing`)** — stepper before/after
  11 langkah P-full, token/n-gram chips hijau in-vocab / abu OOV, kartu
  konfigurasi TF-IDF aktif dari `model.json`. Trace dibangun dengan
  menjalankan `preprocess()` yang sama dengan prefix langkah yang membesar,
  jadi output Lab **identik byte-per-byte** dengan Detector (teruji).
- **CF-05 Dataset Explorer (`/dataset`)** — chart class×source,
  class×platform (HF), class×teknik (upload), histogram panjang teks per
  label, ringkasan kualitas (dedup 400 = 399 duplikat + 1 konflik label,
  audit HF/upload), top terms per label (bar chart, bukan word cloud),
  tabel sampel termasking 24 baris, citation/attribution + catatan lisensi
  apa adanya (cc-by-nc-4.0 metadata / CC BY 4.0 README).
- **CF-06 Model Comparison (`/models`)** — tabel 6 model (CV±std, test
  macro-F1, CI95, precision/recall/accuracy, PR-AUC, test HF-only, waktu
  train/predict), grouped bars CV vs test, confusion matrix dengan selector,
  params + konfigurasi per model, badge Deployed di Linear SVM + aturan
  pemilihan bahasa sederhana, error analysis FP/FN termasking dari artefak.
- **CF-07 Experiment Lab (`/experiments`)** — kartu featured Exp 1 + kartu
  Exp 2–5, detail drawer (dialog, Esc menutup, fokus awal ke tombol tutup)
  berisi RQ, protokol, tabel penuh, export CSV per eksperimen. Exp 4
  ditampilkan jujur apa adanya: TikTok 0,7285, template holdout 0,8254,
  transfer antar-sumber 0,6847–0,7425, teknik 1,0000.
- **CF-08 Dashboard (`/`)** — hero, stat cards dari artefak (9.628 clean,
  class split, 6 algoritma, deployed model, test macro-F1 0,9864 + CI,
  tanggal artefak), **mini-detector inline** yang benar-benar memprediksi,
  empty/error state bila artefak hilang.
- **CF-09 About (`/about`)** — diagram pipeline metode 7 langkah, limitasi,
  citation, placeholder tim eksplisit (4 slot "to be filled in", tanpa nama
  karangan — docs memang tidak memuat nama tim). Memuat frasa persis
  "not legal evidence", "Facebook/TikTok/X only", dan
  "not validated for WhatsApp/SMS" (terverifikasi e2e).
- **CF-10 States** — loading skeleton / empty / error eksplisit + retry di
  setiap view data-driven lewat `ArtifactGate`; artefak hilang/invalid =
  prediksi nonaktif dengan pesan, tanpa fallback. Offline: artefak
  ter-cache di memori setelah load pertama (loader cache Phase 4), jadi
  prediksi tetap jalan offline di tab yang sama; indikator online/offline
  di footer. **Keputusan tercatat: tanpa service worker di v1** — cache
  memori cukup untuk demo dan menghindari risiko artefak basi; SW bisa
  ditambah di Phase 6/7 bila perlu.
- **CF-11 Responsive + a11y** — layout 360/768/1440 tanpa overflow
  horizontal (terverifikasi e2e di semua rute), skip link, focus ring
  2px, label/aria untuk gauge/chart/progressbar/tabel, `aria-live` verdict,
  tap target ≥44px pada kontrol utama, reduced-motion dihormati (sweep
  radar & transisi dimatikan), kontras token Phase 4 dipertahankan.

## Perluasan artefak (dicatat, bukan karangan)

`dataset_stats.json` belum memuat sample rows dan histogram per label.
Keduanya ditambahkan dari `outputs/phase0/cleaned_dataset.csv` yang nyata
lewat `ml/pipeline/export.py:build_dataset_stats` (sampel deterministik
stratified source×label seed 42, 24 baris, URL/mention termasking, potong
160 karakter; histogram bins sama dengan yang sudah ada). Angka lama tidak
berubah (dicek programatis), hash/ukuran di `manifest.json` diperbarui,
salinan `outputs/artifacts/` ≡ `public/artifacts/`. **Model, params, dan
perilaku preprocessing tidak berubah.**

## Verifikasi nyata

- `npm test` — **40/40 lolos** (6 file): parity tetap **384/384** label
  match, cleaned/tokens identik, max score diff 2,0e-15; unit NLP 20;
  artifact layer 6; hook 2; fitur Phase 5 baru 8 (CSV parse/escape
  round-trip, batch core 5.000 baris, trace identik Detector, verdict
  contoh) + komponen Detector 4 (kedua verdict, guards, **fetch spy:
  nol network saat prediksi**, artefak hilang = prediksi nonaktif).
- E2E browser nyata terhadap production build (`vite preview` +
  Chromium headless, skrip `outputs/phase5/e2e-check.mjs`): **40/40
  checks lolos** — verdict promosi & non-promosi, **request log kosong
  selama prediksi**, batch CSV 5.000 baris lewat worker selesai
  **692 ms** end-to-end dengan ringkasan 2.500/2.500, semua halaman
  render, 3 frasa wajib About, drawer Esc, overflow 0 di
  360/768/1440 × 8 rute, console bersih.
- `npx tsc --noEmit` bersih, `npm run lint` bersih, `npm run build`
  lolos dengan **code-splitting per rute** (chunk halaman 5,9–14,6 kB;
  charts 431 kB/gzip 121 kB hanya dimuat halaman data; worker batch
  terpisah). `dist/artifacts/` tersalin lengkap.
- Screenshot di `outputs/phase5/screenshots/`: detector idle / verdict
  promosi / verdict non-promosi / batch (desktop 1280), dataset, models,
  experiments, preprocessing, about, home (desktop), detector + dataset +
  models (mobile 360). Dicek visual: sesuai DESIGN.md (near-black,
  hairline, merah/hijau hanya makna), gauge di bawah textarea di mobile.

## Cara menjalankan

```bash
npm run dev        # pengembangan
npm run build      # production build ke dist/
npm run preview    # sajikan build
npm test           # unit + parity + komponen
node outputs/phase5/e2e-check.mjs   # e2e + screenshot (setelah build)
```

## Kendala / catatan

- Tidak ada kendala yang mengganjal. Playwright-core di repo mengharapkan
  chromium shell revisi 1260 sedangkan yang terpasang 1259; skrip e2e
  menunjuk binary 1259 secara eksplisit (bisa dioverride `CHROMIUM_PATH`).
- Chunk `charts` (Recharts) 431 kB adalah yang terbesar; sudah terpisah
  per rute sehingga Detector tidak memuatnya. Optimasi lanjutan (mis.
  manualChunks) wajar di Phase 7 bila perlu.
- Feedback Supabase (DET-8/FR-FB) dan LIVE-01/02 memang di luar scope
  Phase 5; berikutnya Phase 6 (opsional) atau Phase 7 QA/report/demo.
