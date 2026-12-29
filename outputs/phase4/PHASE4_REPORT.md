# JudolGuard — Laporan Phase 4 (Web Foundation, WF-01–WF-09)

Selesai 2026-12-25. Foundation saja: shell, tokens, komponen, artifact
layer, dan port NLP. Fitur inti (detector interaktif, dashboard data, dst.)
tetap Phase 5. Artefak/model/preprocessing tidak diubah.

## Stack (versi terpasang nyata)

| Bagian | Versi |
|---|---|
| Vite | 8.4.6 |
| React / React DOM | 19.3.1 |
| TypeScript (strict) | 5.9.3 — diturunkan dari 7.1.2 karena `typescript-eslint` 8.77 hanya mendukung < 6.1 |
| Tailwind CSS | 3.4.19 (config sesuai DESIGN §11) |
| react-router-dom | 7.18.8 |
| Recharts | 3.11.3 |
| lucide-react | 1.96.0 |
| zod | 4.6.7 |
| Font | @fontsource/inter 5.3.2 + @fontsource/jetbrains-mono 5.3.1 (self-hosted, build offline, tanpa request pihak ketiga) |
| Test/lint | vitest 5.1.2, @testing-library/react 16.3.3, ESLint 10.17.0, Prettier 3.10.3 |

Catatan shadcn/ui: CLI-nya interaktif dan akan men-scaffold variabel tema
sendiri di atas DESIGN §2, jadi primitifnya ditulis tangan bergaya shadcn
(API `variant`/`size` yang sama) di `src/components/ui/` — `button.tsx`,
`card.tsx`, `skeleton.tsx` — direstyling penuh ke tokens kita.

Satu penyesuaian token: `--text-faint` dinaikkan dari `#6B6B70` ke
`#83838a` karena nilai asli ±3,6:1 di atas `--surface`, di bawah syarat
DESIGN §2 sendiri (≥4,5:1 untuk label). Semua token lain persis §2.
Tidak ada gradient/glass/neon; merah/hijau hanya untuk makna.

## Yang dibangun per task

- **WF-01** Scaffold Vite + React + TS strict + Tailwind, `tokens.css`,
  font self-hosted, `.env.example` (Supabase opsional), ESLint + Prettier.
- **WF-02** App shell: TopNav (shield JudolGuard; Home/Detect/Dataset/
  Experiments/Models/About; Documentation outline + Try detector putih),
  footer dengan citation Ekaputra (2026) + catatan lisensi apa adanya
  (metadata cc-by-nc-4.0 / README CC BY 4.0) + disclaimer, routing 7
  halaman (termasuk `/preprocessing` via footer/menu mobile), placeholder
  rapi per halaman (eyebrow + judul + deskripsi + chip phase + artefak yang
  akan dibaca), error boundary, 404, menu mobile.
- **WF-03** Komponen sistem di `src/components/system/`: Button, Card,
  StatCard (+skeleton), StatusChip, StatusBar, Eyebrow, SegmentedBar,
  RadarGauge (idle/analyzing/promotion/non-promotion, sweep 2,4 dtk,
  hormat `prefers-reduced-motion`), CrosshairPanel, DataTable, EmptyState,
  ErrorState, Skeleton. Route `/dev/components` hanya ada di build dev
  (lazy, ter-exclude dari produksi) dan menampilkan semuanya dengan angka
  artefak nyata (test macro-F1 0,9864, CV 0,9813, split kelas 5.759/3.869,
  tabel 6 model, confusion TN1148/FP4/FN21/TP753).
- **WF-04** Artifact layer `src/lib/artifacts/loader.ts` + `useArtifact.ts`:
  satu-satunya jalur ke `/artifacts/*.json`, validasi zod, cache in-memory,
  error eksplisit bertipe (`missing`/`invalid`/`network`) — prediksi
  nonaktif, tidak ada fallback. Kegagalan di-evict dari cache supaya retry
  bisa berhasil.
- **WF-05/06** NLP di-refactor tanpa mengubah perilaku:
  `tokenize.ts` (`/[\p{L}\p{N}_]{2,}/gu` + n-gram), `tfidf.ts` (sublinear
  TF × IDF ekspor, L2), `classifier.ts` (linear + NB,
  `predict()` → `{label, score, bias, cleaned, tokens, contributions}`),
  `preprocess.ts` tetap digerakkan blok preprocessing `model.json`.
  `predict.ts` menjadi shim kompatibilitas.
- **WF-07** Parity tetap lolos setelah refactor (lihat verifikasi).
- **WF-08** `explain.ts`: top-k kontribusi bertanda, mapping n-gram ke span
  karakter di teks cleaned (batas token, bigram termasuk), legend dua arah.
- **WF-09** Chart wrappers Recharts bertema token di
  `src/components/charts/charts.tsx`: BarChart, GroupedBar, Histogram,
  ConfusionMatrix; tooltip gelap, label sumbu, dan ringkasan teks
  aksesibel (`role="img"` + sr-only) di tiap chart. Render dari artefak di
  `/dev/components` (macro-F1 per model, kelas×source, histogram panjang
  teks, confusion matrix SVM).

Halaman Home sudah membaca `manifest.json` + `metrics.json` lewat artifact
layer (hero + 6 stat card + status bar "MODEL LOADED · LINEAR_SVM · V1");
itu status foundation, dashboard penuhnya Phase 5. Semua angka di layar
berasal dari file artefak.

## Verifikasi (dijalankan nyata)

- `npm test` — **31 test lolos, 4 file**: parity 384/384 label match,
  cleaned/tokens identik, max score diff SVM **2,0e-15** (target ≤1e-5),
  NB 1,6e-13; unit NLP 20 (negasi dipertahankan, URL/mention, emoji-only,
  empty, leet/amount, homoglyph, model kecil hitungan tangan); artifact
  layer 6 (valid lolos + cache, 404 → missing, skema invalid → invalid,
  non-JSON → invalid, network → network, retry setelah gagal); hook 2
  (loading→ready, loading→error).
- `npm run typecheck` — bersih (strict, tanpa `any`).
- `npm run lint` — bersih, 0 error/warning.
- `npm run build` — lolos; JS utama 377,66 kB (gzip 116,82 kB), CSS
  42,10 kB (gzip 18,92 kB); `dist/artifacts/` ikut tersalin. Bundle utama
  masih satu chunk — code-splitting per rute wajar dilakukan di Phase 5
  saat halaman fitur masuk.
- Screenshot nyata (vite dev + Chromium headless) di
  `outputs/phase4/screenshots/`: `home-desktop-1280.png`,
  `home-mobile-360.png`, `home-mobile-390.png`,
  `dev-components-desktop-1280.png`, `dev-components-mobile-360.png`,
  `dev-components-fullpage-1280.png`, `mobile-menu-360.png`.
  `scrollWidth == innerWidth` di semua lebar — **tidak ada overflow
  horizontal di 360px**; console bersih tanpa error. Semua 7 rute + 404
  dicek judulnya; menu mobile terbuka dengan 7 link + 2 tombol.
  Script-nya tersimpan: `outputs/phase4/screenshot.mjs`, `check.mjs`
  (butuh dev server jalan di port 5173).

## Cara menjalankan

```bash
npm install
npm run dev        # http://localhost:5173 — galeri di /dev/components
npm test           # parity + unit
npm run build      # tsc + vite build ke dist/
npm run preview    # sajikan hasil build
```

## Batasan yang disengaja

- Belum ada detector interaktif/dashboard data (Phase 5, CF-01–CF-11).
- Tidak ada network call selain fetch artefak lokal; prediksi nanti murni
  di browser.
- Skor gauge di galeri adalah contoh state komponen, diberi label
  "model score" — bukan probabilitas/confidence (RULES §6).
