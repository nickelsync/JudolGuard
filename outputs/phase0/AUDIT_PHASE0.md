# JudolGuard — Audit Dataset Phase 0

Tanggal audit: 23 Desember 2026
Sumber: `JudolGuardData.rar` → `judolguard_part1.csv` s.d. `judolguard_part5.csv`
Task: ML-01 (scaffold `ml/`), ML-02 (load + verifikasi skema), ML-03 (data audit)
Artefak: `load_summary.json`, `audit_report.json` (folder ini), kode di `ml/pipeline/audit.py`
Cara rerun: dari root project, `python -m ml.pipeline.run --stage audit`

## Verdict

Datasetnya **bersih sebagai tabel**, tapi **tidak sama dengan dataset di docs**.
Ini temuan terpenting Phase 0, dan sesuai aturan ML-02 ("stop and report if
different"), Phase 1 jangan dimulai sebelum keputusan di bagian terakhir diambil.

| Hal | Docs (PRD/plan) | Dataset yang di-upload |
|---|---|---|
| Sumber | Hugging Face `0xRafie/indonesian-gambling-multimodal-dataset` | File lokal, 5 CSV |
| Baris | 5.028 | **5.000** (5 file × 1.000) |
| Kolom | `id, text_caption, image_path, platform, label` | **`text, label, teknik, template_id`** |
| Label 1 / 0 | 2.195 / 2.833 (43,7% / 56,3%) | **2.000 / 3.000 (40% / 60%)** |
| Platform | Facebook / TikTok / X | Tidak ada kolom platform |
| Sifat teks | Caption media sosial asli | Teks template dengan 7 teknik pengaburan |

Kolom `teknik` dan `template_id` menunjukkan dataset ini dirancang khusus:
teks dibuat dari **42 template** (18 template judol `J00–J17`, 24 template
non-judol `N00–N23`), lalu ditulis ulang dengan 7 teknik: `polos`, `kapital`,
`emoji`, `angka` (leet), `pemisah` (huruf dipisah titik/underscore/spasi),
`homoglyph` (huruf mirip dari alfabet lain), dan `font_unicode`.

## Yang bersih (lolos audit)

- 5 file, masing-masing tepat 1.000 baris, skema identik, encoding UTF-8
  (dengan BOM, sudah ditangani saat load), label per file persis 400 / 600.
- Tidak ada nilai kosong di kolom mana pun (0 dari 5.000 di semua kolom).
- Nilai label hanya `{0, 1}`.
- Tidak ada duplikat: 5.000 teks unik, juga unik setelah normalisasi
  (NFKC + casefold + URL/mention) dan setelah bentuk "core" agresif
  (hanya alfanumerik). Antar-file juga tidak ada teks yang sama.
- Tidak ada label konflik: tidak ada teks ternormalisasi yang muncul dengan
  dua label, dan setiap `template_id` konsisten satu label.
- Tidak ada URL dan tidak ada @mention di seluruh dataset.
- `teknik` tidak membocorkan label: proporsi label 1 per teknik berkisar
  38,9%–42,7%, dekat dengan proporsi global 40%. Model tidak bisa curang
  hanya dari tekniknya.

## Distribusi

| Teknik | Total | Label 0 | Label 1 | % label 1 |
|---|---:|---:|---:|---:|
| font_unicode | 743 | 452 | 291 | 39,2% |
| polos | 728 | 445 | 283 | 38,9% |
| pemisah | 725 | 443 | 282 | 38,9% |
| homoglyph | 720 | 434 | 286 | 39,7% |
| kapital | 710 | 421 | 289 | 40,7% |
| emoji | 697 | 417 | 280 | 40,2% |
| angka | 677 | 388 | 289 | 42,7% |

- Panjang teks: rata-rata 50,7 karakter (min 31, maks 99), rata-rata ±8 token
  per teks dengan pola token `\b\w\w+\b`. Teks label 1 sedikit lebih panjang
  (rata-rata 53,9 vs 48,6 karakter).
- Kosakata mentah hanya **948 token unik** — sangat kecil, khas teks template.
  2.160 baris (43,2%) mengandung karakter non-ASCII (emoji, homoglyph, font unicode).
- Baris per template tidak rata: terkecil `N22` hanya 7 baris, terbesar `N18`
  316 baris, lalu `N20` 283 dan `N13` 268. Hampir semua template muncul di
  semua teknik (hanya 2 sel kosong dari 42×7, keduanya milik `N22`).

## Risiko yang harus ditangani di rencana

1. **Leakage template.** Kalau split acak biasa, template yang sama akan ada
   di train dan test, jadi metrik akan terlihat sangat tinggi karena model
   menghafal pola template, bukan belajar membedakan promosi judol secara
   umum. Ini bukan duplikat teks (teksnya semua unik), tapi kemiripan
   struktural. Mitigasi yang jujur: split utama tetap stratified
   `label × teknik` untuk perbandingan 6 algoritma, **ditambah** evaluasi
   robustness terpisah berupa holdout per template dan/atau per teknik
   (latih 6 teknik, uji 1 teknik), dan keterbatasan ini ditulis apa adanya
   di laporan.
2. **Exp 4 versi docs tidak bisa jalan.** Tidak ada `platform`, jadi
   generalisasi antar-platform diganti generalisasi antar-`teknik`
   (dan antar-template). Ini justru lebih relevan untuk dataset ini.
3. **Preprocessing P-min di docs tidak cukup.** Casefold + URL/mention token
   tidak menyentuh homoglyph, font unicode, leet angka, dan huruf berpemisah —
   padahal 4 dari 7 teknik adalah itu. Profil deployable perlu langkah yang
   bisa direproduksi persis di TypeScript: normalisasi Unicode NFKC, peta
   homoglyph, peta leet, dan penggabungan huruf berpemisah. Semua ini
   normalisasi bentuk tulisan, bukan daftar kata kunci, jadi tetap sesuai
   RULES §1. Exp 3 menjadi perbandingan yang sangat berarti di dataset ini.
4. **Klaim harus dibatasi.** Model dilatih dari teks template sintetis,
   bukan caption asli Facebook/TikTok/X. Disclaimer dan halaman About/Dataset
   harus menyebut itu; jangan memakai kalimat docs yang menyebut platform.
   Atribusi dataset Hugging Face juga tidak berlaku untuk file ini — asal
   dataset ini perlu dicatat dari pemiliknya.
5. **Panjang teks** yang berbeda antar-label (53,9 vs 48,6) adalah sinyal
   lemah yang mungkin ikut dipelajari model; cukup dicatat, tidak perlu
   dibuang, karena fitur kita TF-IDF teks, bukan panjang.

## Dampak ke docs kalau dataset ini yang dipakai

- `PRD.md`: sumber data, scope Dataset Explorer (teknik/template, bukan
  platform), disclaimer, atribusi.
- `plan/01-ml-training-plan.md`: kolom, split stratified `label × teknik`,
  Exp 4 = generalisasi teknik/template, profil preprocessing baru.
- `plan/00-roadmap.md` + `tasks/`: ML-02/ML-03 selesai dengan catatan
  perbedaan ini; ML-04 cleaning kemungkinan menghapus 0 baris (tidak ada
  yang kotor), ML-05 EDA memakai statistik audit ini.
- `DESIGN.md`: label statistik dataset menyesuaikan (teknik, bukan platform).

## Keputusan yang dibutuhkan sebelum Phase 1

Dataset ini dari mana, dan mana yang berlaku untuk tugasnya?

- **A. Pakai dataset upload ini, sesuaikan docs.** Cocok kalau dataset ini
  memang dari dosen/kelompok atau memang dirancang untuk project ini.
  Rekomendasi saya ini, karena struktur teknik/template-nya jelas disengaja
  dan justru membuat eksperimen preprocessing jadi menarik.
- **B. Tetap dataset Hugging Face sesuai docs/proposal.** Dataset upload
  ini tidak dipakai, atau hanya jadi set uji tambahan. Cocok kalau proposal
  yang sudah disetujui dosen menyebut dataset HF dan platform.
- **C. Gabung keduanya.** Latih di HF, uji ketahanan pengaburan di dataset
  ini. Paling banyak kerja dan definisi labelnya belum tentu sama.

Status task: ML-01, ML-02, ML-03 selesai (dengan temuan perbedaan di atas).
ML-04 dan ML-05 belum dikerjakan, menunggu keputusan A/B/C.
